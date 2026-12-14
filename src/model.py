"""Model: un backbone preentrenat amb un o dos capçals (classe i caixa).

No escrivim cap xarxa des de zero: agafem un BACKBONE ja entrenat (ImageNet o
DINOv3) i hi posem a sobre capes noves, petites, que són les úniques que
comencen de zero (transfer learning).

    imatge [3, S, S] -> backbone (preentrenat) -> característiques [D]
                                                     ├─> capçal de classe -> logits   [1 o 2]
                                                     └─> capçal de caixa  -> 4 números (opcional)

  * Capçal de classe: benigne / maligne. 2 sortides (softmax) o 1 (sigmoide),
    segons la pèrdua: num_classes = losses.sortides_model(loss).
  * Capçal de caixa (amb_caixa=True): on és el nòdul. 4 números crus que
    losses.caixes_de_sortida() converteix en [x0, y0, x1, y1]. A ThyroidXL cada
    imatge té UN nòdul, per això n'hi ha prou amb una caixa per imatge.

Què retorna el model:
    amb_caixa=False ->  logits                    (classificació sola)
    amb_caixa=True  -> (logits, caixa)            (classificació + detecció, pèrdua conjunta)

Hi ha dues famílies de models, totes dues entrenades amb el NOSTRE bucle (train.py):
  A. build_model():    backbone + capçals, amb la NOSTRA pèrdua (ResNet,
                       EfficientNet, MobileNet, DINOv3...). Tasques
                       `classificacio` i `conjunta`.
  B. build_detector(): detectors complets que calculen la SEVA pèrdua (YOLOX-S,
                       YOLOX-M). Tasca `deteccio`. Són al final del fitxer.
Els models amb entrenador propi (YOLO d'Ultralytics, CO-DETR) van a part.

Ús:
    from model import build_model
    model = build_model("torchvision", "resnet50", num_classes=2, pretrained=True, amb_caixa=True)
    logits, caixa = model(imatges)
"""

import os
import warnings

import torch
import torch.nn as nn
import torchvision

MODEL_NAMES = ("torchvision", "timm", "dinov3", "dinov3_hf")


class ModelDosCapcals(nn.Module):
    """Backbone + capçal de classe (+ capçal de caixa).

    `self.backbone` es diu així a propòsit: optimizers.py el busca amb aquest
    nom per donar-li un lr més petit (backbone_lr_factor) que als capçals nous.
    """

    def __init__(self, backbone, dim, num_classes=2, amb_caixa=False, dropout=0.0):
        super().__init__()
        self.backbone = backbone                 # imatge -> característiques [N, dim]
        self.amb_caixa = amb_caixa
        self.dropout = nn.Dropout(dropout)       # apaga neurones a l'atzar entrenant (regularització); 0 = res
        self.cap_classe = nn.Linear(dim, num_classes)
        # El capçal de caixa té una capa intermèdia: situar el nòdul és una mica
        # més difícil que dir "benigne o maligne" a partir de les mateixes característiques.
        self.cap_caixa = nn.Sequential(nn.Linear(dim, 256), nn.ReLU(), nn.Linear(256, 4)) if amb_caixa else None

    def forward(self, x):
        f = self.dropout(self.backbone(x))
        logits = self.cap_classe(f)
        return (logits, self.cap_caixa(f)) if self.amb_caixa else logits


def _treure_ultima_capa(model):
    """Substitueix l'última capa lineal (la de les 1000 classes d'ImageNet) per
    una que no fa res, i retorna (model, dimensió de les característiques).

    Cada arquitectura de torchvision l'anomena diferent (resnet: `fc`,
    mobilenet/efficientnet: `classifier[...]`, vit: `heads.head`), així que
    recorrem totes les capes i ens quedem amb l'última de tipus nn.Linear.
    """
    nom_ultima = None
    for nom, capa in model.named_modules():
        if isinstance(capa, nn.Linear):
            nom_ultima = nom
    if nom_ultima is None:
        raise ValueError("no trobo cap capa lineal final al backbone")
    nom_pare, _, nom_fill = nom_ultima.rpartition(".")       # "classifier.3" -> pare "classifier", fill "3"
    pare = model.get_submodule(nom_pare) if nom_pare else model
    dim = getattr(pare, nom_fill).in_features
    setattr(pare, nom_fill, nn.Identity())                   # Identity: deixa passar les característiques tal qual
    return model, dim


class _ExtractorDINOv3(nn.Module):
    """Fa que DINOv3 retorni un vector per imatge: el token CLS (el resum de
    tota la imatge que calcula el transformer)."""

    def __init__(self, dino):
        super().__init__()
        self.dino = dino

    def forward(self, x):
        f = self.dino.forward_features(x)
        if isinstance(f, dict):                              # el repo oficial retorna un diccionari
            return f["x_norm_clstoken"] if "x_norm_clstoken" in f else f["x_norm_patchtokens"].mean(dim=1)
        return f[:, 0] if f.ndim == 3 else f                 # [N, tokens, D] -> token CLS


def _backbone_dinov3(backbone, pretrained, dinov3_repo=None, dinov3_weights=None):
    """Carrega DINOv3 del repositori oficial clonat en local (com a src/model.py).

    Cal: el repo https://github.com/facebookresearch/dinov3 clonat i el fitxer
    de pesos descarregat (Meta demana acceptar la llicència per baixar-los).
    Les rutes venen del config (dinov3_repo, dinov3_weights) o de les variables
    d'entorn DINOV3_REPO i DINOV3_WEIGHTS.
    """
    repo = dinov3_repo or os.getenv("DINOV3_REPO")
    pesos = dinov3_weights or os.getenv("DINOV3_WEIGHTS")
    if not repo:
        raise EnvironmentError("DINOv3: cal la ruta del repo clonat (camp dinov3_repo o variable DINOV3_REPO)")
    if pretrained and not pesos:
        raise EnvironmentError("DINOv3: cal la ruta dels pesos (camp dinov3_weights o variable DINOV3_WEIGHTS)")
    dino = torch.hub.load(repo, backbone, source="local", weights=pesos if pretrained else None)
    dim = getattr(dino, "embed_dim", None) or getattr(dino, "num_features", None)
    if dim is None:
        raise ValueError("no s'ha pogut determinar la dimensió de les característiques de DINOv3")
    return _ExtractorDINOv3(dino), dim


class _ExtractorHF(nn.Module):
    """Fa que un model de Hugging Face (transformers) retorni un vector per
    imatge: el token CLS (el resum de tota la imatge)."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        sortida = self.model(pixel_values=x)
        resum = getattr(sortida, "pooler_output", None)
        return resum if resum is not None else sortida.last_hidden_state[:, 0]


def _backbone_dinov3_hf(backbone, pretrained):
    """Carrega DINOv3 en el format de Hugging Face (llibreria transformers).

    backbone: la carpeta on s'ha baixat el model (hf download ... --local-dir)
        o el seu nom a Hugging Face ("facebook/dinov3-vits16-pretrain-lvd1689m").
        Amb el nom, cal haver acceptat la llicència i haver fet `hf auth login`.
    Cal: pip install -U transformers huggingface_hub
    """
    try:
        from transformers import AutoConfig, AutoModel
    except ImportError as e:
        raise ImportError("DINOv3 de Hugging Face necessita: pip install -U transformers huggingface_hub") from e
    if pretrained:
        model = AutoModel.from_pretrained(backbone)
    else:                                                    # mateixa arquitectura, pesos aleatoris
        model = AutoModel.from_config(AutoConfig.from_pretrained(backbone))
    return _ExtractorHF(model), model.config.hidden_size


def build_model(model_name, backbone, num_classes=2, pretrained=True, amb_caixa=False, freeze_backbone=False,
                dropout=0.0, dinov3_repo=None, dinov3_weights=None):
    """Retorna el model llest per entrenar (signatura acordada + opcionals).

    model_name: d'on surt el backbone: "torchvision" | "timm" | "dinov3" | "dinov3_hf".
    backbone:   arquitectura. torchvision: "resnet50", "mobilenet_v3_large",
                "efficientnet_b0"... timm: qualsevol nom de timm.
                dinov3: "dinov3_vits16", "dinov3_vitb16"... (repo oficial de Meta clonat)
                dinov3_hf: carpeta del model baixat de Hugging Face, o el seu nom allà.
    num_classes: sortides del capçal de classe: losses.sortides_model(loss).
    pretrained: True = pesos preentrenats (la primera vegada es descarreguen).
    amb_caixa:  True = afegeix el capçal de caixa i el model retorna (logits, caixa).
    freeze_backbone: True = el backbone no s'entrena, només els capçals. Molt
                més ràpid i útil amb poques dades; sol donar una mica menys de resultat.
    dropout:    probabilitat d'apagar característiques abans dels capçals (0 a 0.5).
    """
    if model_name == "torchvision":
        # weights="DEFAULT" = els millors pesos d'ImageNet disponibles per a aquesta arquitectura
        xarxa = torchvision.models.get_model(backbone, weights="DEFAULT" if pretrained else None)
        if hasattr(xarxa, "aux_logits"):
            # inception_v3 / googlenet tenen una sortida auxiliar que aquí no fem servir
            xarxa.aux_logits = False
            xarxa.AuxLogits = None
        xarxa, dim = _treure_ultima_capa(xarxa)
    elif model_name == "timm":
        import timm  # només si es fa servir: pip install timm
        xarxa = timm.create_model(backbone, pretrained=pretrained, num_classes=0)   # num_classes=0: sense capa final
        dim = xarxa.num_features
    elif model_name == "dinov3":
        xarxa, dim = _backbone_dinov3(backbone, pretrained, dinov3_repo, dinov3_weights)
    elif model_name == "dinov3_hf":
        xarxa, dim = _backbone_dinov3_hf(backbone, pretrained)
    else:
        raise ValueError(f"model_name desconegut: {model_name!r} (opcions: {MODEL_NAMES})")

    if freeze_backbone:
        for p in xarxa.parameters():
            p.requires_grad = False
    return ModelDosCapcals(xarxa, dim, num_classes, amb_caixa, dropout)


# ============================================================================
# DETECTORS QUE CALCULEN LA SEVA PRÒPIA PÈRDUA (tasca: deteccio)
# ============================================================================
# Un detector complet no dona "una caixa per imatge": proposa milers de caixes
# candidates (una per cada punt d'una graella) i aprèn quines són bones. Aquest
# aparellament entre candidates i nòdul real forma part del model, i per això
# la pèrdua la calcula el model mateix. El nostre bucle li passa les imatges i
# les caixes reals, en rep les pèrdues ja separades, i fa el backward.
#
# Perquè train.py i les mètriques el puguin tractar igual que els altres
# models, l'embolcall retorna sempre un diccionari:
#     entrenant:  {"perdues": {total_loss, iou_loss, conf_loss, cls_loss, l1_loss}}
#     avaluant:   {"prob_maligne": [N], "caixa": [N, 4]}   (+ "perdues" si rep l'objectiu)

# (profunditat, amplada) de cada mida, les mateixes que els experiments oficials de YOLOX.
# Paràmetres amb 2 classes: S ~9 M, M ~25 M, L ~54 M.
MIDES_YOLOX = {"yolox_s": (0.33, 0.50), "yolox_m": (0.67, 0.75), "yolox_l": (1.0, 1.0)}


class ModelYOLOX(nn.Module):
    """YOLOX (S o M) amb 2 classes: benigne i maligne.

    Com es resumeix la sortida a UNA predicció per imatge (ThyroidXL té un
    nòdul per imatge), per poder fer servir les mateixes mètriques que la resta:
      * puntuació de cada candidata = confiança que hi ha un objecte x probabilitat de la classe
      * prob_maligne = la puntuació "maligne" més alta entre totes les candidates
        (si en algun lloc de la imatge veu un nòdul maligne amb confiança 0.8,
        la imatge és sospitosa al 80 %)
      * caixa = la de la candidata amb la puntuació més alta (de qualsevol classe)

    Imatges: YOLOX espera píxels de 0 a 255 sense restar mitjana. Per això el
    config ha de tenir `normalization: none` (píxels de 0 a 1) i aquí es
    multipliquen per 255. La mida de la imatge ha de ser múltiple de 32.
    """

    necessita_objectiu = True           # train.py li passa també les caixes reals

    # YOLOX fa servir una funció de PyTorch antiga i n'avisa a cada època. L'avís
    # és inofensiu i només omple la pantalla: el silenciem.
    warnings.filterwarnings("ignore", message=r".*torch\.cuda\.amp\.autocast.*", category=FutureWarning)

    def __init__(self, backbone="yolox_s", num_classes=2, pesos=None):
        super().__init__()
        try:
            from yolox.models import YOLOX, YOLOPAFPN, YOLOXHead
        except ImportError as e:
            raise ImportError("cal instal·lar YOLOX: pip install yolox --no-deps  i després  "
                              "pip install loguru scikit-image tqdm thop ninja tabulate") from e
        if backbone not in MIDES_YOLOX:
            raise ValueError(f"backbone de YOLOX desconegut: {backbone!r} (opcions: {list(MIDES_YOLOX)})")
        profunditat, amplada = MIDES_YOLOX[backbone]
        entrades = [256, 512, 1024]
        self.model = YOLOX(YOLOPAFPN(profunditat, amplada, in_channels=entrades),
                           YOLOXHead(num_classes, amplada, in_channels=entrades))
        # Inicialització que fa YOLOX als seus experiments
        for capa in self.model.modules():
            if isinstance(capa, nn.BatchNorm2d):
                capa.eps, capa.momentum = 1e-3, 0.03
        self.model.head.initialize_biases(1e-2)
        self.carregades = 0
        if pesos:
            self._carregar_pesos(pesos)

    def _carregar_pesos(self, ruta):
        """Carrega els pesos preentrenats amb COCO (80 classes). Es queden totes
        les capes que tenen la mateixa forma; les de classificació del capçal
        (80 sortides) no encaixen amb les nostres 2 classes i comencen de zero."""
        estat = torch.load(ruta, map_location="cpu")
        estat = estat.get("model", estat)
        propi = self.model.state_dict()
        compatibles = {k: v for k, v in estat.items() if k in propi and v.shape == propi[k].shape}
        self.model.load_state_dict(compatibles, strict=False)
        self.carregades = len(compatibles)
        print(f"YOLOX: carregades {len(compatibles)} de {len(propi)} capes preentrenades de {ruta}")

    @property
    def backbone(self):
        """La part preentrenada (optimizers.py la busca amb aquest nom per al backbone_lr_factor)."""
        return self.model.backbone

    def _objectius_yolox(self, objectiu, mida):
        """Les nostres caixes ([x0, y0, x1, y1] en fraccions) al format de YOLOX:
        [N, 1, 5] = (classe, centre x, centre y, amplada, alçada) en píxels."""
        c = objectiu["box"] * mida
        cxcywh = torch.stack([(c[:, 0] + c[:, 2]) / 2, (c[:, 1] + c[:, 3]) / 2, c[:, 2] - c[:, 0], c[:, 3] - c[:, 1]], 1)
        return torch.cat([objectiu["label"].to(c.dtype)[:, None], cxcywh], dim=1)[:, None, :]

    def forward(self, imatges, objectiu=None):
        mida = imatges.shape[-1]
        if mida % 32:
            raise ValueError(f"YOLOX necessita img_size múltiple de 32 (rebo {mida})")
        x = imatges * 255.0
        if self.training:
            return {"perdues": self.model(x, self._objectius_yolox(objectiu, mida))}

        caracteristiques = self.model.backbone(x)
        sortida = {}
        if objectiu is not None:
            # Pèrdua de validació: el capçal només calcula pèrdues en "mode entrenament".
            # Li canviem NOMÉS aquesta marca; les seves capes segueixen en mode avaluació.
            self.model.head.training = True
            try:
                loss, iou, conf, cls, l1, n = self.model.head(caracteristiques, self._objectius_yolox(objectiu, mida), x)
            finally:
                self.model.head.training = False
            sortida["perdues"] = {"total_loss": loss, "iou_loss": iou, "conf_loss": conf, "cls_loss": cls, "l1_loss": l1}
        pred = self.model.head(caracteristiques)             # [N, candidates, 4 + 1 + classes], caixes en píxels
        puntuacions = pred[..., 4:5] * pred[..., 5:]         # confiança d'objecte x probabilitat de cada classe
        sortida["prob_maligne"] = puntuacions[..., 1].max(dim=1).values
        millor = puntuacions.max(dim=2).values.argmax(dim=1)                   # la candidata més segura de cada imatge
        cx, cy, w, h = pred[torch.arange(len(pred)), millor, :4].unbind(dim=1)
        caixa = torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dim=1) / mida
        sortida["caixa"] = caixa.clamp(0, 1)
        return sortida


def build_detector(model_name, backbone, pretrained=True, pesos=None):
    """Retorna un detector que calcula la seva pròpia pèrdua (tasca: deteccio).

    model_name: "yolox".   backbone: "yolox_s" | "yolox_m" | "yolox_l".
    pesos: fitxer .pth preentrenat (camp `pesos_detector` del config). Es fa
           servir si pretrained és True.
    """
    if model_name == "yolox":
        if pretrained and not pesos:
            raise ValueError("YOLOX amb pretrained: true necessita la ruta dels pesos (camp pesos_detector)")
        return ModelYOLOX(backbone, num_classes=2, pesos=pesos if pretrained else None)
    raise ValueError(f"detector desconegut: {model_name!r} (opcions: {DETECTORS})")


DETECTORS = ("yolox",)


def comptar_parametres(model):
    """(total, entrenables): quants números ha d'ajustar l'entrenament."""
    total = sum(p.numel() for p in model.parameters())
    entrenables = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, entrenables
