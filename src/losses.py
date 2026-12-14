"""Funcions de pèrdua (loss) per classificar nòduls benigne / maligne.

Què és la pèrdua: un número que diu QUANT s'equivoca el model en un lot.
L'entrenament consisteix a moure els pesos perquè aquest número baixi. Per
tant, triar la pèrdua és triar QUÈ volem que el model consideri "un error greu".

El problema concret d'aquest projecte: a ThyroidXL train només un ~26 % de les
imatges són malignes. Amb una pèrdua "normal", el model pot baixar molt la
pèrdua dient gairebé sempre "benigne". Per això hi ha opcions que donen més
importància als malignes o als casos difícils.

Opcions (camp `loss` del config.yaml):

    nom              sortides   què fa
    ---------------  --------   ---------------------------------------------------
    ce               2          Entropia creuada estàndard (la referència)
    weighted_ce      2          CE on un error amb un maligne pesa més (~x3)
    label_smoothing  2          CE amb etiquetes "suavitzades" (0.95 en lloc d'1)
    bce              1          Entropia creuada binària, amb pos_weight per als malignes
    focal            1          Focal loss: rebaixa el pes dels casos fàcils

PRIORITAT CLÍNICA (comentari de la presentació de mig curs): un fals negatiu
(càncer no detectat) és pitjor que un fals positiu (punció innecessària).
Els pesos de classe de més amunt només COMPENSEN que hi ha menys malignes
(deixen les dues classes "empatades"). Per dir-li al model que, a més, un
maligne perdut és més greu, hi ha el paràmetre `factor_maligne`:

    factor_maligne = 1.0   només compensa el desequilibri (com fins ara)
    factor_maligne = 2.0   a més, cada maligne compta el doble

Afecta `weighted_ce` i `bce`. A `focal` el paper equivalent el fa
`focal_alpha` (0.75 = els malignes pesen 3 vegades més que els benignes).

Què es pot esperar i què no: pujar el pes dels malignes desplaça les
probabilitats cap amunt (més sensibilitat amb llindar 0.5, més falsos
positius), però gairebé no canvia l'ORDRE dels casos (l'AUC). Una bona part
de l'efecte és el mateix que baixar el llindar de decisió, que és gratis i no
obliga a reentrenar (metrics.triar_llindar). Per això la palanca principal és
el llindar, i `factor_maligne` és un hiperparàmetre més per provar (1 a 3):
valors grans fan l'entrenament inestable i les probabilitats poc fiables.

"sortides" = quants números ha de donar la capa final del model (num_classes):
amb 2 sortides es fa servir softmax; amb 1, sigmoide. `sortides_model(nom)`
ho diu, perquè la fase 2 construeixi el model amb la mida correcta.

Ús (des del bucle d'entrenament, sigui quin sigui):

    from losses import get_criterion, sortides_model, probabilitat_maligne
    model = build_model(..., num_classes=sortides_model("focal"))
    criterion = get_criterion("focal", etiquetes_train=df_train["label"])
    loss = criterion(logits, etiquetes)          # etiquetes: tensor de 0/1 (long), SEMPRE igual
    p = probabilitat_maligne(logits)             # per a les mètriques (AUC...)

CLASSIFICACIÓ + DETECCIÓ (comentari de la supervisora): si el model també
prediu la caixa del nòdul, la pèrdua ha de sumar les dues tasques:

    pèrdua total = pèrdua de classe + pes_caixa * pèrdua de caixa (L1 + GIoU)

    from losses import get_criterion_conjunt, normalitzar_caixes
    criterion = get_criterion_conjunt("weighted_ce", etiquetes_train=df_train["label"], pes_caixa=1.0)
    logits, caixa = model(imatges)                                # dos capçals: classe i caixa (4 números)
    loss = criterion((logits, caixa), (etiquetes, normalitzar_caixes(caixes, img_size)))
    loss.backward()                                               # un sol backward
    criterion.ultimes                                             # cada part per separat, per als registres

L'explicació i les funcions són al final del fitxer.
"""

import numpy as np
import torch
import torch.nn as nn
from torchvision.ops import sigmoid_focal_loss

# Quantes sortides necessita el model per a cada pèrdua
SORTIDES = {"ce": 2, "weighted_ce": 2, "label_smoothing": 2, "bce": 1, "focal": 1}


def sortides_model(nom):
    """num_classes que ha de tenir el model per fer servir aquesta pèrdua."""
    if nom not in SORTIDES:
        raise ValueError(f"loss desconeguda: {nom!r}. Opcions: {list(SORTIDES)}")
    return SORTIDES[nom]


def pesos_classes(etiquetes, factor_maligne=1.0):
    """Pes de cada classe, inversament proporcional a quantes imatges en té.

    pes_c = total / (2 * n_c). Amb 74 % benignes i 26 % malignes surt
    aproximadament [0.68, 1.92]: un maligne compta ~3 vegades més que un benigne.

    factor_maligne: multiplica, a més, el pes dels malignes (cost extra dels
        falsos negatius). Amb 2.0 surt [0.68, 3.85]: un maligne compta ~6
        vegades més. 1.0 = només compensar el desequilibri.
    """
    if factor_maligne <= 0:
        raise ValueError(f"factor_maligne ha de ser > 0 (rebo {factor_maligne})")
    etiquetes = np.asarray(etiquetes).astype(int)
    recompte = np.bincount(etiquetes, minlength=2)
    pesos = torch.tensor(len(etiquetes) / (2 * recompte), dtype=torch.float32)
    pesos[1] *= factor_maligne
    return pesos


class PerduaBinaria(nn.Module):
    """Embolcall per a les pèrdues d'1 sortida (bce i focal).

    Fa que s'utilitzin EXACTAMENT igual que les de 2 sortides:
    criterion(logits, etiquetes) amb etiquetes 0/1 de tipus long. Per dins
    converteix el que cal: logits [N, 1] -> [N] i etiquetes -> float.
    """

    def __init__(self, tipus, pos_weight=None, gamma=2.0, alpha=-1):
        super().__init__()
        self.tipus = tipus
        self.gamma, self.alpha = gamma, alpha
        # register_buffer: el tensor viatja amb el model a la GPU (.to(device)) sense ser un pes entrenable
        self.register_buffer("pos_weight", pos_weight)

    def forward(self, logits, etiquetes):
        if logits.ndim != 2 or logits.shape[1] != 1:
            raise ValueError(f"'{self.tipus}' necessita un model amb 1 sortida (num_classes=1); "
                             f"rebo logits de forma {tuple(logits.shape)}")
        logits = logits[:, 0]
        y = etiquetes.float()
        if self.tipus == "bce":
            return nn.functional.binary_cross_entropy_with_logits(logits, y, pos_weight=self.pos_weight)
        # focal: implementació oficial de torchvision (la de l'article de RetinaNet)
        return sigmoid_focal_loss(logits, y, alpha=self.alpha, gamma=self.gamma, reduction="mean")


class AmbSortidaAuxiliar(nn.Module):
    """Fa que la pèrdua funcioni també amb models que, ENTRENANT, retornen dues
    sortides: la principal i una d'auxiliar (inception_v3, googlenet).

    La sortida auxiliar és una "mini-classificadora" a mig model que ajuda a
    entrenar les capes del mig. La pèrdua total és la recomanada pels autors:
        pèrdua(principal) + 0.4 * pèrdua(auxiliar)
    Amb la resta de models (un sol tensor) no canvia res.
    """

    def __init__(self, perdua, pes_auxiliar=0.4):
        super().__init__()
        self.perdua = perdua
        self.pes_auxiliar = pes_auxiliar

    def forward(self, logits, etiquetes):
        if not isinstance(logits, tuple):            # cas normal: un sol tensor
            return self.perdua(logits, etiquetes)
        principal, auxiliar = logits[0], logits[1]   # InceptionOutputs és una tupla amb nom
        total = self.perdua(principal, etiquetes)
        if auxiliar is not None:
            if auxiliar.shape[1] != principal.shape[1]:
                raise ValueError(f"la sortida auxiliar té {auxiliar.shape[1]} classes i la principal "
                                 f"{principal.shape[1]}: al model també cal substituir AuxLogits.fc")
            total = total + self.pes_auxiliar * self.perdua(auxiliar, etiquetes)
        return total


def get_criterion(nom="ce", etiquetes_train=None, label_smoothing=0.05, focal_gamma=2.0, focal_alpha=-1,
                  factor_maligne=1.0):
    """Retorna la funció de pèrdua (camp `loss` del config.yaml), preparada
    també per a models amb sortida auxiliar (inception_v3).

    factor_maligne (camp `factor_maligne` del config.yaml): cost extra dels
    falsos negatius a `weighted_ce` i `bce`; vegeu l'explicació de dalt de tot."""
    return AmbSortidaAuxiliar(_crear_perdua(nom, etiquetes_train, label_smoothing, focal_gamma, focal_alpha,
                                            factor_maligne))


def _crear_perdua(nom, etiquetes_train, label_smoothing, focal_gamma, focal_alpha, factor_maligne=1.0):
    """Retorna la funció de pèrdua a partir del nom (camp `loss` del config.yaml).

    etiquetes_train: les etiquetes de train (p. ex. df_train["label"]). Només
        cal per a `weighted_ce` i `bce`, que calculen els pesos a partir d'aquí.
    label_smoothing: quant es suavitzen les etiquetes (0.05 -> 0.975 / 0.025).
    focal_gamma: com més gran, més es rebaixen els casos fàcils (0 = BCE normal).
    focal_alpha: pes de la classe maligna a la focal (-1 = sense pes; 0.75 = més pes als malignes).
    factor_maligne: multiplica el pes dels malignes a weighted_ce i bce (1.0 = només equilibrar).
    """
    if factor_maligne != 1.0 and nom not in ("weighted_ce", "bce"):
        # avisem en lloc de callar: si no, algú podria creure que ho està aplicant
        raise ValueError(f"factor_maligne només s'aplica a weighted_ce i bce (rebo loss={nom!r}); "
                         f"amb focal fes servir focal_alpha")
    sortides_model(nom)                                  # valida el nom
    if nom == "ce":
        return nn.CrossEntropyLoss()
    if nom == "label_smoothing":
        return nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    if nom == "focal":
        return PerduaBinaria("focal", gamma=focal_gamma, alpha=focal_alpha)

    # weighted_ce i bce necessiten saber la proporció de cada classe a train
    if etiquetes_train is None:
        raise ValueError(f"'{nom}' necessita etiquetes_train per calcular els pesos de classe")
    pesos = pesos_classes(etiquetes_train, factor_maligne)
    if nom == "weighted_ce":
        return nn.CrossEntropyLoss(weight=pesos)
    # bce: pos_weight = n_benignes / n_malignes (~2.8): cada maligne compta com 2.8 imatges
    # (multiplicat per factor_maligne, que ja ve dins de pesos[1])
    return PerduaBinaria("bce", pos_weight=(pesos[1] / pesos[0]).reshape(1))


def probabilitat_maligne(logits):
    """Probabilitat de maligne (0 a 1) a partir de la sortida del model.
    Funciona amb 1 sortida (sigmoide) i amb 2 (softmax, columna 1). Si el model
    retorna també una sortida auxiliar (inception_v3 entrenant), fa servir la principal.
    Amb un model conjunt (classe + caixa) accepta la sortida sencera: la tupla
    (logits, caixa) o el diccionari {"logits": ..., "boxes": ...}."""
    if isinstance(logits, dict):
        logits = logits["logits"]
    if isinstance(logits, tuple):
        logits = logits[0]
    if isinstance(logits, tuple):          # (logits amb sortida auxiliar, caixa)
        logits = logits[0]
    if logits.shape[1] == 1:
        return torch.sigmoid(logits[:, 0])
    return torch.softmax(logits, dim=1)[:, 1]


# ============================================================================
# CLASSIFICACIÓ + DETECCIÓ: una sola pèrdua que suma les dues tasques
# ============================================================================
# Comentari de la supervisora: la pèrdua només tenia en compte la classificació
# (benigne / maligne). Si el model també ha de dir ON és el nòdul (la caixa o
# "bounding box"), la pèrdua també ho ha de mesurar.
#
# Per què es poden SUMAR: la backpropagation parteix d'UN sol número. Si aquest
# número és
#
#       pèrdua total = pèrdua de classe + pes_caixa * pèrdua de caixa
#
# el gradient de la suma és la suma dels gradients: cada pes del model es mou
# en la direcció que millora les dues tasques alhora. El backbone (compartit)
# rep senyal de totes dues; cada capçal (classe, caixa) només de la seva.
#
# Quin model hi encaixa: un backbone amb DOS capçals,
#       capçal de classe -> logits            [N, 1 o 2]   (com fins ara)
#       capçal de caixa  -> 4 números crus    [N, 4]
# A ThyroidXL cada imatge té exactament UN nòdul, així que n'hi ha prou amb
# predir una caixa per imatge (no cal un detector complet amb moltes caixes).
#
# Com es llegeixen els 4 números del capçal de caixa (caixes_de_sortida):
#       sigmoide -> (centre x, centre y, amplada, alçada), tots entre 0 i 1,
#       en fraccions de la imatge. És la manera de l'article DETR: garanteix
#       que la caixa sempre és vàlida (amplada i alçada positives).
#
# La pèrdua de caixa té dues parts, que es complementen:
#   * L1: la diferència, coordenada a coordenada, entre la caixa predita i la
#     real. Senzilla i sempre dona gradient, però no "veu" la caixa com un
#     tot: el mateix error en píxels és greu en un nòdul petit i lleu en un
#     de gran.
#   * GIoU (IoU generalitzada): mesura quant se solapen les dues caixes
#     (IoU = àrea comuna / àrea total), que és justament el que després
#     avaluen les mètriques (IoU >= 0.5 = "nòdul trobat"). La versió
#     "generalitzada" dona gradient també quan les caixes no es toquen.
#     pèrdua = 1 - GIoU: 0 si coincideixen, fins a 2 si són lluny.
#
# Si en lloc d'aquest model es fa servir un detector complet (Faster R-CNN de
# torchvision), el detector ja calcula les seves pèrdues i les retorna en un
# diccionari: vegeu sumar_perdues_detector() al final.

from torchvision.ops import generalized_box_iou_loss  # noqa: E402

TIPUS_CAIXA = ("l1", "giou", "l1+giou")


def caixes_de_sortida(sortida_caixa, retallar=False):
    """Converteix els 4 números crus del capçal de caixa en caixes
    [x0, y0, x1, y1] en fraccions de la imatge (0 a 1).

    retallar=True: talla la caixa a la vora de la imatge. Per a DIBUIXAR o
    AVALUAR; per a la pèrdua no es retalla (tallar anul·la el gradient).
    Per passar a píxels: multiplicar per la mida de la imatge.
    """
    cx, cy, w, h = torch.sigmoid(sortida_caixa).unbind(dim=-1)
    caixes = torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dim=-1)
    return caixes.clamp(0, 1) if retallar else caixes


def normalitzar_caixes(caixes, ample, alt=None):
    """Passa caixes [x0, y0, x1, y1] en PÍXELS (com les retorna transforms.py)
    a fraccions de la imatge (0 a 1), que és el que espera la pèrdua.
    Amb imatges quadrades de img_size: normalitzar_caixes(caixes, img_size)."""
    alt = ample if alt is None else alt
    caixes = torch.as_tensor(caixes, dtype=torch.float32).reshape(-1, 4)
    return caixes / torch.tensor([ample, alt, ample, alt], dtype=torch.float32, device=caixes.device)


def perdua_caixa(sortida_caixa, caixes_reals, tipus="l1+giou", pes_l1=5.0, pes_giou=2.0):
    """Pèrdua de localització: com de lluny és la caixa predita de la real.

    sortida_caixa: [N, 4] crua, tal com surt del capçal de caixa del model.
    caixes_reals:  [N, 4] = [x0, y0, x1, y1] en fraccions de la imatge (0 a 1).
    tipus: "l1" | "giou" | "l1+giou" (per defecte: les dues, com a DETR).
    pes_l1, pes_giou: pes de cada part. 5 i 2 són els de l'article DETR: la L1
        en fraccions és un número petit (~0.05) i cal pujar-la perquè compti.
    Retorna (pèrdua, {"l1": ..., "giou": ...}) per poder-les registrar per separat.
    """
    if tipus not in TIPUS_CAIXA:
        raise ValueError(f"tipus de pèrdua de caixa desconegut: {tipus!r}. Opcions: {TIPUS_CAIXA}")
    if sortida_caixa.ndim != 2 or sortida_caixa.shape[1] != 4:
        raise ValueError(f"el capçal de caixa ha de donar 4 números per imatge; rebo {tuple(sortida_caixa.shape)}")
    reals = caixes_reals.to(sortida_caixa.dtype).reshape(-1, 4)
    if reals.shape[0] != sortida_caixa.shape[0]:
        raise ValueError(f"{sortida_caixa.shape[0]} caixes predites però {reals.shape[0]} de reals: "
                         f"cal exactament una caixa real per imatge")
    if reals.numel() and (reals.max() > 1.5 or reals.min() < -0.5):
        raise ValueError("les caixes reals han d'anar en fraccions de la imatge (0 a 1), no en píxels: "
                         "fes servir normalitzar_caixes(caixes, img_size)")
    predites = caixes_de_sortida(sortida_caixa)
    l1 = nn.functional.l1_loss(predites, reals)                              # mitjana de les 4 coordenades
    giou = generalized_box_iou_loss(predites, reals, reduction="mean")       # 1 - GIoU, mitjana del lot
    total = {"l1": pes_l1 * l1, "giou": pes_giou * giou, "l1+giou": pes_l1 * l1 + pes_giou * giou}[tipus]
    return total, {"l1": l1.item(), "giou": giou.item()}


def _classe_i_caixa(x, clau_classe):
    """Separa (cosa de classe, cosa de caixa) d'una tupla/llista o d'un diccionari."""
    if isinstance(x, dict):
        return x[clau_classe], x["boxes"]
    if isinstance(x, (tuple, list)) and len(x) == 2:
        return x[0], x[1]
    raise ValueError("s'esperava una parella (classe, caixa) o un diccionari amb la clau 'boxes'")


class PerduaConjunta(nn.Module):
    """Pèrdua total = pèrdua de classe + pes_caixa * pèrdua de caixa.

    Es crida igual que les altres, però amb parelles:

        sortides  = model(imatges)             # (logits [N, 1 o 2], caixa crua [N, 4])
        objectius = (etiquetes, caixes_reals)  # etiquetes 0/1; caixes [N, 4] en fraccions 0-1
        loss = criterion(sortides, objectius)
        loss.backward()                        # UN sol backward per a les dues tasques

    També accepta diccionaris: {"logits": ..., "boxes": ...} i {"labels": ..., "boxes": ...}.
    Després de cada crida, `criterion.ultimes` té cada part per separat (per als
    registres): loss_total, loss_classe, loss_caixa, loss_l1, loss_giou.

    pes_caixa: quant compta la localització respecte de la classificació.
        1.0 = punt de partida. Si la sensibilitat de la classificació empitjora
        en afegir la caixa, baixar-lo (0.5, 0.25); si la caixa no s'ajusta,
        pujar-lo. És un hiperparàmetre: es tria mirant validació.
    """

    def __init__(self, perdua_classe, tipus_caixa="l1+giou", pes_caixa=1.0, pes_l1=5.0, pes_giou=2.0):
        super().__init__()
        if tipus_caixa not in TIPUS_CAIXA:
            raise ValueError(f"tipus de pèrdua de caixa desconegut: {tipus_caixa!r}. Opcions: {TIPUS_CAIXA}")
        if pes_caixa < 0:
            raise ValueError(f"pes_caixa ha de ser >= 0 (rebo {pes_caixa})")
        self.perdua_classe = perdua_classe
        self.tipus_caixa, self.pes_caixa = tipus_caixa, pes_caixa
        self.pes_l1, self.pes_giou = pes_l1, pes_giou
        self.ultimes = {}

    def forward(self, sortides, objectius):
        logits, sortida_caixa = _classe_i_caixa(sortides, "logits")
        etiquetes, caixes_reals = _classe_i_caixa(objectius, "labels")
        l_classe = self.perdua_classe(logits, etiquetes)
        l_caixa, parts = perdua_caixa(sortida_caixa, caixes_reals, self.tipus_caixa, self.pes_l1, self.pes_giou)
        total = l_classe + self.pes_caixa * l_caixa
        self.ultimes = {"loss_total": total.item(), "loss_classe": l_classe.item(), "loss_caixa": l_caixa.item(),
                        "loss_l1": parts["l1"], "loss_giou": parts["giou"]}
        return total


def get_criterion_conjunt(nom="weighted_ce", etiquetes_train=None, tipus_caixa="l1+giou", pes_caixa=1.0,
                          pes_l1=5.0, pes_giou=2.0, **opcions_classe):
    """Retorna la pèrdua de classificació + detecció (camps `loss`,
    `loss_caixa` i `pes_caixa` del config.yaml).

    nom, etiquetes_train i **opcions_classe (factor_maligne, focal_gamma...):
        els mateixos de get_criterion(); defineixen la part de classificació.
    tipus_caixa: "l1" | "giou" | "l1+giou".
    pes_caixa: pes de la localització a la suma (vegeu PerduaConjunta).

    El model ha de tenir sortides_model(nom) sortides al capçal de classe i 4
    al capçal de caixa.
    """
    return PerduaConjunta(get_criterion(nom, etiquetes_train, **opcions_classe), tipus_caixa, pes_caixa,
                          pes_l1, pes_giou)


def a_format_deteccio(sortides, mida_imatge):
    """Passa la sortida del model conjunt al format de metrics.evaluate_detections
    (una llista amb un diccionari per imatge: boxes, scores, labels).

    Com que el model dona UNA caixa i una probabilitat de maligne p, es
    presenta com dues caixes iguals: una "maligne" amb confiança p i una
    "benigne" amb confiança 1 - p. Així les mateixes mètriques (mAP,
    localització, AUC per imatge) serveixen per a aquest model i per a un detector.
    mida_imatge: costat de la imatge en píxels (img_size), per passar la caixa a píxels.
    """
    _, sortida_caixa = _classe_i_caixa(sortides, "logits")
    p = probabilitat_maligne(sortides).detach().cpu()
    caixes = (caixes_de_sortida(sortida_caixa, retallar=True) * mida_imatge).detach().cpu()
    return [{"boxes": [c.tolist(), c.tolist()], "scores": [float(pi), float(1 - pi)], "labels": [1, 0]}
            for c, pi in zip(caixes, p)]


class PerduaDelDetector(nn.Module):
    """Marcador per a la tasca `deteccio`: el detector (YOLOX...) calcula la
    seva pròpia pèrdua dins del model, i train.py la recull de la seva sortida.
    Existeix només perquè train_model rebi sempre un `criterion`."""

    def forward(self, *args, **kwargs):
        raise RuntimeError("amb la tasca 'deteccio' la pèrdua la calcula el model, no el criterion")


def sumar_perdues_detector(perdues, pesos=None):
    """Per a detectors COMPLETS de torchvision (Faster R-CNN, RetinaNet).

    Entrenant, aquests models ja retornen un diccionari amb les seves pèrdues:
        loss_classifier  classe de cada caixa (benigne / maligne)
        loss_box_reg     ajust de la caixa
        loss_objectness, loss_rpn_box_reg   la part que proposa on mirar
    El que cal fer és el mateix que a PerduaConjunta: SUMAR-LES i fer un sol backward.

        perdues = model(imatges, objectius)
        loss = sumar_perdues_detector(perdues, pesos={"loss_classifier": 2.0})
        loss.backward()

    pesos: opcional, per donar més importància a alguna part (les que no
        s'esmenten compten 1.0). Per exemple, pujar loss_classifier si importa
        més encertar benigne/maligne que ajustar la caixa.
    """
    pesos = pesos or {}
    desconegudes = set(pesos) - set(perdues)
    if desconegudes:
        raise ValueError(f"pesos per a pèrdues que el detector no retorna: {sorted(desconegudes)}")
    return sum(pesos.get(nom, 1.0) * valor for nom, valor in perdues.items())
