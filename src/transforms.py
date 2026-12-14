"""Preprocessat i augmentació de les imatges d'ecografia.

Defineix què li passa a cada imatge abans d'entrar a la xarxa neuronal:

    imatge original (PNG de mida variable)
        │
        ├─ 1. RESIZE .......... totes a la mateixa mida (p.ex. 224x224)
        ├─ 2. AUGMENTACIÓ ..... canvis aleatoris (només a TRAIN)
        ├─ 3. NORMALITZACIÓ ... escalar els valors dels píxels
        └─ 4. A TENSOR ........ de matriu NumPy a tensor de PyTorch [3, H, W]

Funció principal:

    from transforms import get_transforms
    train_tf, val_tf = get_transforms(img_size=224, augment_level="basic")

i després, al Dataset:

    imatge = llegir_imatge(ruta)              # NumPy [H, W, 3] uint8
    tensor = train_tf(image=imatge)["image"]  # tensor [3, 224, 224] float

DETECCIÓ (imatge + caixes del nòdul): amb amb_caixes=True les caixes es
transformen EXACTAMENT igual que la imatge (escala, volteig, gir, desplaçament,
farcit negre):

    train_tf, val_tf = get_transforms(640, "basic", amb_caixes=True)
    caixes, etiquetes = llegir_caixes_yolo(ruta_txt, ample, alt)   # [[x0, y0, x1, y1]] en píxels, [0 o 1]
    sortida = train_tf(image=imatge, bboxes=caixes, labels=etiquetes)
    sortida["image"], sortida["bboxes"], sortida["labels"]       # imatge, caixes noves, etiquetes
    # Compte: Albumentations retorna les etiquetes com a decimals (1.0); cal
    # passar-les a enter: [int(e) for e in sortida["labels"]]

Per què dues transformacions (train i val)?
  * train_tf: resize + AUGMENTACIÓ + normalització. L'augmentació fa que a
    cada època el model vegi una versió una mica diferent de cada imatge, i
    així aprèn el nòdul i no detalls concrets d'una imatge (menys sobreajust).
  * val_tf: resize + normalització, SENSE augmentació. Per avaluar volem
    les imatges tal com són; si les modifiquéssim a l'atzar, el resultat
    canviaria cada cop que avaluem.

Llibreria: Albumentations: treballa amb matrius NumPy, és ràpida i té moltes transformacions útils per a imatge mèdica.
"""

import cv2
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2

# ============================================================================
# 1. CONSTANTS
# ============================================================================

# Nivells d'augmentació (camp "augment_level" del config.yaml).
# Acceptem també els noms en català i castellà perquè ningú s'equivoqui.
NIVELLS = {
    "none": "none", "cap": "none", "ninguna": "none", "ninguno": "none",
    "basic": "basic", "basica": "basic", "bàsica": "basic", "básica": "basic",
    "ultrasound": "ultrasound", "ecografia": "ultrasound", "ecografía": "ultrasound",
    "especifica": "ultrasound", "específica": "ultrasound",
}

# Normalització. Cada canal es transforma així: (píxel/255 - mitjana) / desviació
#
# * "imagenet": les mitjanes i desviacions de les fotos d'ImageNet. És el
#   que esperen els backbones PREENTRENATS (ResNet, EfficientNet... de
#   torchvision o timm): van aprendre amb imatges normalitzades així, i si els
#   donem les dades a la mateixa escala aprofiten millor el que ja saben.
#   -> OPCIÓ PER DEFECTE, perquè l'equip farà servir un backbone preentrenat.
#
# * "thyroidxl": la mitjana i desviació reals de les ecografies de ThyroidXL
#   (calculades amb calcular_mitjana_std() sobre 500 imatges de train). Les
#   ecografies són grises i més fosques que les fotos d'ImageNet; aquesta
#   opció deixa els píxels centrats en 0 amb desviació 1. Útil per comparar o
#   si s'entrena un model des de zero.
#
# * "none": només passa els píxels de 0-255 a 0-1, sense restar ni dividir.
#   És el que esperen els DETECTORS de torchvision (Faster R-CNN, RetinaNet...):
#   ja normalitzen amb ImageNet per dins, i si ho féssim nosaltres també, la
#   imatge quedaria normalitzada dues vegades.
NORMALITZACIONS = {
    "imagenet": {"mean": (0.485, 0.456, 0.406), "std": (0.229, 0.224, 0.225)},
    "thyroidxl": {"mean": (0.399, 0.399, 0.399), "std": (0.184, 0.184, 0.184)},
    "none": {"mean": (0.0, 0.0, 0.0), "std": (1.0, 1.0, 1.0)},
}


# ============================================================================
# 2. LECTURA D'IMATGES
# ============================================================================
def llegir_imatge(ruta) -> np.ndarray:
    """Llegeix una imatge i la retorna com a matriu NumPy RGB [H, W, 3] uint8.

    Per què no fem directament cv2.imread(ruta)?
    A Windows, cv2.imread NO pot obrir rutes amb accents o caràcters especials
    (i la nostra carpeta de OneDrive té "Formació"): retorna None sense cap
    error. El truc és llegir els bytes amb NumPy (que sí que entén aquestes
    rutes) i després que OpenCV els descodifiqui.

    Les ecografies són en escala de grisos però les deixem en 3 canals
    (R = G = B) perquè els backbones preentrenats esperen 3 canals.
    """
    dades = np.fromfile(str(ruta), dtype=np.uint8)          # bytes del fitxer
    imatge = cv2.imdecode(dades, cv2.IMREAD_COLOR)          # -> BGR [H, W, 3]
    if imatge is None:
        raise FileNotFoundError(f"No s'ha pogut llegir la imatge: {ruta}")
    return cv2.cvtColor(imatge, cv2.COLOR_BGR2RGB)          # OpenCV llegeix BGR; passem a RGB


def llegir_caixes_yolo(ruta_txt, ample: int, alt: int):
    """Llegeix un fitxer d'etiquetes en format YOLO i el passa a píxels.

    Format YOLO (una línia per nòdul), tot en fraccions de la imatge (0 a 1):
        classe  x_centre  y_centre  amplada  alçada
        0       0.512     0.426     0.354    0.374
    Format que retornem ("pascal_voc"), en píxels:
        [x0, y0, x1, y1] = cantonada superior esquerra i inferior dreta.
    Per què passar a píxels: és el que fan servir els detectors de torchvision
    i és més fàcil de dibuixar i de comprovar.

    Retorna (caixes, etiquetes): llista de [x0, y0, x1, y1] i llista de classes
    (0 = benigne, 1 = maligne). A ThyroidXL sempre hi ha exactament un nòdul.
    """
    caixes, etiquetes = [], []
    with open(ruta_txt, encoding="utf-8") as f:
        for linia in f:
            valors = linia.split()
            if not valors:
                continue
            classe, xc, yc, w, h = int(valors[0]), *map(float, valors[1:5])
            # clip a la imatge: per arrodoniments, una caixa pot sortir 1 px de la vora
            x0, y0 = max(0.0, (xc - w / 2) * ample), max(0.0, (yc - h / 2) * alt)
            x1, y1 = min(float(ample), (xc + w / 2) * ample), min(float(alt), (yc + h / 2) * alt)
            caixes.append([x0, y0, x1, y1])
            etiquetes.append(classe)
    return caixes, etiquetes


def caixa_de_mascara(mascara: np.ndarray):
    """Caixa [x0, y0, x1, y1] que envolta els píxels del nòdul d'una màscara
    (o None si la màscara és buida). Serveix per COMPROVAR que les caixes es
    transformen bé: la màscara es transforma píxel a píxel amb la imatge, i la
    caixa que surt d'ella és la "veritat"."""
    files, columnes = np.nonzero(mascara)
    if len(files) == 0:
        return None
    return [float(columnes.min()), float(files.min()), float(columnes.max() + 1), float(files.max() + 1)]


# ============================================================================
# 3. AUGMENTACIÓ ESPECÍFICA D'ECOGRAFIA (funció pròpia)
# ============================================================================
def atenuacio_profunditat(image, **kwargs):
    """Simula que el senyal d'ultrasò s'ATENUA amb la profunditat.

    En una ecografia el so perd força a mesura que entra al cos, i per això la
    part de baix de la imatge (més profunda) sol ser més fosca. Cada ecògraf i
    cada tècnic ho compensen diferent (el control "TGC"). Aquesta funció
    multiplica cada fila per un factor que baixa de forma suau de dalt (1.0)
    a baix (entre 0.6 i 0.95, a l'atzar), imitant aquesta variació.

    És una funció normal (no una lambda) perquè els DataLoader de PyTorch amb
    diversos processos (num_workers > 0) a Windows necessiten poder "copiar"
    les transformacions entre processos, i les lambdes no es poden copiar.
    """
    alt = image.shape[0]
    final = np.random.uniform(0.6, 0.95)                     # força de l'atenuació
    factor = np.linspace(1.0, final, alt, dtype=np.float32)  # un factor per fila
    resultat = image.astype(np.float32) * factor[:, None, None]
    return np.clip(resultat, 0, 255).astype(np.uint8)


# ============================================================================
# 4. LES PECES DE LA PIPELINE
# ============================================================================
def _resize(img_size: int, mode: str) -> tuple:
    """Porta totes les imatges a img_size x img_size.

    Retorna DUES llistes: (escalar, omplir). Les separem perquè l'augmentació
    ha d'anar ENTRE les dues: si féssim l'augmentació després d'omplir amb
    negre, un canvi de brillantor també aclariria el farcit i el negre es
    tornaria gris (ho vam veure a la quadrícula de comprovació). El model
    aprendria que "vora grisa" és una cosa que existeix, i no és real.

    * "letterbox" (per defecte): escala la imatge perquè el costat LLARG faci
      img_size, MANTENINT LA PROPORCIÓ, i omple la resta amb negre.
      Així el nòdul NO es deforma. La forma del nòdul és un criteri
      diagnòstic (TI-RADS: un nòdul "més alt que ample" és sospitós de
      malignitat), i un resize que l'estirés podria canviar-la.
    * "stretch": estira la imatge fins a img_size x img_size sense mantenir
      proporcions. Més senzill, però deforma. El deixem per poder comparar.

    Les ecografies de ThyroidXL fan ~727x532 (proporció 1,37): amb letterbox
    a 224, la imatge útil queda de 224x164 i a dalt i a baix hi ha 30 px
    negres. El negre no molesta: les ecografies ja tenen vores negres.
    """
    if mode == "letterbox":
        escalar = [A.LongestMaxSize(max_size=img_size)]
        omplir = [A.PadIfNeeded(min_height=img_size, min_width=img_size, position="center",
                                border_mode=cv2.BORDER_CONSTANT, fill=0)]
        return escalar, omplir
    if mode == "stretch":
        return [A.Resize(height=img_size, width=img_size)], []
    raise ValueError(f"resize_mode desconegut: {mode} (opcions: letterbox, stretch)")


# L'augmentació es divideix en dos tipus, que s'apliquen en aquest ordre:
#   1. FOTOMÈTRIQUES: canvien els valors dels píxels (brillantor, soroll...).
#   2. GEOMÈTRIQUES: mouen els píxels (volteig, gir, zoom). Omplen amb negre
#      el que queda buit.
# Primer les fotomètriques perquè, si anessin després, aclaririen també el
# negre que posen les geomètriques en girar la imatge.
# p = probabilitat que s'apliqui cada transformació a cada imatge.

def _fotometriques_basiques() -> list:
    # Brillantor i contrast ±20 %: cada tècnic ajusta el guany de l'ecògraf.
    return [A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5)]


def _fotometriques_ecografia() -> list:
    """Efectes propis de l'ecografia. L'objectiu és que el model funcioni
    també amb imatges d'altres ecògrafs i hospitals (pensant en TN3K).

    COMPTE amb la sensibilitat: el desenfocament i la baixada de resolució
    esborren el detall fi, i les microcalcificacions (puntets brillants molt
    petits) són un signe de MALIGNITAT. Per això són suaus i poc freqüents
    (p = 0.2 i 0.15). Si amb el nivell "ultrasound" la sensibilitat a validació
    surt pitjor que amb "basic", són les primeres a treure. Pel mateix motiu,
    una img_size més gran (384) conserva millor aquest detall que 224.
    """
    return [
        # Soroll "speckle": el gra típic de l'ecografia. És MULTIPLICATIU
        # (cada píxel es multiplica per un valor proper a 1), no sumat.
        # Suau (±8 %): amb ±15 % la quadrícula de comprovació mostrava
        # imatges massa granulades, poc realistes.
        A.MultiplicativeNoise(multiplier=(0.92, 1.08), elementwise=True, per_channel=False, p=0.25),
        # Desenfocament suau: sondes o freqüències amb menys resolució.
        A.GaussianBlur(sigma_limit=(0.3, 1.0), p=0.2),
        # Corba de guany (gamma): canvia com es reparteixen els grisos.
        A.RandomGamma(gamma_limit=(80, 120), p=0.3),
        # CLAHE: millora de contrast local que alguns ecògrafs apliquen.
        A.CLAHE(clip_limit=2.0, p=0.15),
        # Menys resolució: imatges guardades més petites o comprimides.
        A.Downscale(scale_range=(0.6, 0.9), p=0.15),
        # Atenuació amb la profunditat (funció pròpia, vegeu més amunt).
        A.Lambda(image=atenuacio_profunditat, p=0.3),
    ]


def _geometriques() -> list:
    return [
        # Volteig horitzontal: el tiroide té dos lòbuls simètrics, una
        # ecografia girada esquerra-dreta continua sent realista.
        # NO fem volteig vertical: a l'ecografia la pell sempre és a dalt.
        A.HorizontalFlip(p=0.5),
        # Petits moviments de la sonda: zoom ±10 %, desplaçament ±5 %, gir ±10°.
        # Res de més: un gir gran no passa mai a la realitat i un zoom gran
        # podria treure el nòdul de la imatge.
        # rotate_method="ellipse" (només afecta les caixes, en detecció): quan es
        # gira una caixa, la caixa nova que l'envolta es fa més gran que el
        # nòdul. Amb "ellipse" es calcula girant l'el·lipse inscrita a la caixa,
        # que s'assembla més a la forma d'un nòdul, i la caixa creix menys.
        A.Affine(scale=(0.9, 1.1), translate_percent=(-0.05, 0.05), rotate=(-10, 10),
                 rotate_method="ellipse", border_mode=cv2.BORDER_CONSTANT, fill=0, p=0.5),
    ]


def _augmentacio(nivell: str) -> list:
    """La llista d'augmentacions de cada nivell:
      * none:       cap.
      * basic:      genèriques (brillantor/contrast + volteig + petits moviments).
      * ultrasound: les bàsiques + les específiques d'ecografia.
    """
    if nivell == "none":
        return []
    if nivell == "basic":
        return _fotometriques_basiques() + _geometriques()
    return _fotometriques_basiques() + _fotometriques_ecografia() + _geometriques()
    # El que NO fem, a propòsit:
    #  * ElasticTransform / deformacions: canviarien la forma i el marge del
    #    nòdul, que són criteris diagnòstics (marge irregular = sospitós).
    #  * CoarseDropout (tapar trossos): podria tapar justament el nòdul.
    #  * Canvis de color (hue/saturació): les ecografies són en grisos.


# ============================================================================
# 5. FUNCIÓ PRINCIPAL
# ============================================================================
def get_transforms(img_size: int = 224, augment_level: str = "basic",
                   resize_mode: str = "letterbox", normalization: str = "imagenet",
                   amb_caixes: bool = False, format_caixes: str = "pascal_voc"):
    """Retorna (train_transform, val_transform).

    img_size:      mida final (quadrada) en píxels. 224 és l'estàndard dels
                   backbones preentrenats; 384 o 512 conserven més detall.
                   Els detectors solen treballar més grans (YOLO: 640).
    augment_level: "none" | "basic" | "ultrasound" (o "cap", "bàsica",
                   "ecografia"...). Només afecta train_transform.
    resize_mode:   "letterbox" (manté proporció, per defecte) | "stretch".
    normalization: "imagenet" (per defecte) | "thyroidxl" | "none" (només 0-1,
                   per als detectors de torchvision, que normalitzen per dins).
    amb_caixes:    True per a DETECCIÓ: les transformacions també reben i
                   retornen les caixes dels nòduls (`bboxes`) i la seva classe
                   (`labels`), i les mouen exactament igual que la imatge.
    format_caixes: com venen les caixes. "pascal_voc" = [x0, y0, x1, y1] en
                   píxels (el de llegir_caixes_yolo i torchvision); "yolo" =
                   [xc, yc, w, h] en fraccions 0-1. Les retorna en el mateix format.

    Ús (classificació):
        train_tf, val_tf = get_transforms(224, "ultrasound")
        tensor = train_tf(image=imatge_numpy)["image"]     # [3, 224, 224]
    Ús (detecció):
        train_tf, val_tf = get_transforms(640, "basic", amb_caixes=True)
        s = train_tf(image=imatge, bboxes=caixes, labels=etiquetes)
    """
    nivell = NIVELLS.get(str(augment_level).lower())
    if nivell is None:
        raise ValueError(f"augment_level desconegut: {augment_level} (opcions: none, basic, ultrasound)")
    if normalization not in NORMALITZACIONS:
        raise ValueError(f"normalization desconeguda: {normalization} (opcions: {list(NORMALITZACIONS)})")

    escalar, omplir = _resize(img_size, resize_mode)
    final = [A.Normalize(**NORMALITZACIONS[normalization]),   # escala els píxels
             ToTensorV2()]                                     # NumPy [H,W,C] -> tensor [C,H,W]

    # Ordre:
    #  1. escalar   -> les augmentacions van més ràpid sobre una imatge petita
    #  2. augmentar -> abans d'omplir, perquè el farcit negre no canviï
    #  3. omplir    -> vores negres fins a img_size x img_size
    #  4. normalitzar i passar a tensor -> sempre al final, perquè les
    #     augmentacions treballen amb píxels 0-255
    caixes = _parametres_caixes(format_caixes) if amb_caixes else None
    train_transform = A.Compose(escalar + _augmentacio(nivell) + omplir + final, bbox_params=caixes)
    val_transform = A.Compose(escalar + omplir + final, bbox_params=caixes)
    return train_transform, val_transform


def get_tta_transforms(img_size: int = 224, resize_mode: str = "letterbox", normalization: str = "imagenet"):
    """Transformacions per a TTA (test-time augmentation), per a CLASSIFICACIÓ.

    Què és: en AVALUAR, en lloc de predir una sola vegada cada imatge, es
    prediu diverses versions i es fa la MITJANA de les probabilitats. Aquí són
    dues: la imatge tal qual i la imatge voltejada horitzontalment.

    Per què ens interessa (prioritat clínica: no deixar escapar malignes): la
    decisió es pren comparant la probabilitat amb un llindar. Un maligne amb
    una probabilitat just per sota del llindar és un fals negatiu "per poc".
    La mitjana de dues prediccions té menys soroll que una de sola, i per tant
    hi ha menys casos que caiguin al costat equivocat del llindar per atzar.
    No fa el model més sensible per si sol: fa les probabilitats més estables.

    Per què només el volteig horitzontal: és l'única augmentació que deixa una
    ecografia igual de realista (els dos lòbuls són simètrics). Les altres
    (brillantor, soroll...) són aleatòries i farien el resultat no repetible.

    Retorna una LLISTA de transformacions (totes deterministes, sense atzar):

        tta = get_tta_transforms(224)
        probs = [probabilitat_maligne(model(tf(image=imatge)["image"][None])) for tf in tta]
        p = torch.stack(probs).mean(dim=0)

    IMPORTANT: si es fa servir TTA a test, s'ha de fer servir TAMBÉ a validació
    en triar el llindar (les probabilitats amb TTA i sense no són les mateixes).
    """
    if normalization not in NORMALITZACIONS:
        raise ValueError(f"normalization desconeguda: {normalization} (opcions: {list(NORMALITZACIONS)})")
    escalar, omplir = _resize(img_size, resize_mode)
    final = [A.Normalize(**NORMALITZACIONS[normalization]), ToTensorV2()]
    return [A.Compose(escalar + omplir + final),                                # 1. la imatge tal qual (= val_transform)
            A.Compose(escalar + [A.HorizontalFlip(p=1.0)] + omplir + final)]    # 2. voltejada (p=1: sempre)


def _parametres_caixes(format_caixes: str):
    """Com ha de tractar Albumentations les caixes (només en detecció).

    * label_fields=["labels"]: a cada caixa li acompanya la seva classe; si una
      caixa s'elimina, també se n'elimina l'etiqueta i no es desaparellen.
    * clip=True: si una caixa surt una mica de la imatge (per un gir o un
      desplaçament), es retalla a la vora en lloc de donar error.
    * min_visibility=0.3: si després de transformar queda visible MENYS del
      30 % de la caixa, s'elimina (un tros petit de nòdul a la vora no és un
      exemple útil). Amb els moviments suaus que fem no hauria de passar mai:
      la comprovació (comprovar_transforms.py) compta quantes se n'eliminen.
    """
    if format_caixes not in ("pascal_voc", "yolo"):
        raise ValueError(f"format_caixes desconegut: {format_caixes} (opcions: pascal_voc, yolo)")
    return A.BboxParams(format=format_caixes, label_fields=["labels"], clip=True, min_visibility=0.3)


# ============================================================================
# 6. UTILITATS
# ============================================================================
def desnormalitzar(tensor, normalization: str = "imagenet") -> np.ndarray:
    """Desfà la normalització per poder MIRAR una imatge transformada.
    Tensor [3, H, W] normalitzat -> NumPy [H, W, 3] uint8 (0-255)."""
    n = NORMALITZACIONS[normalization]
    img = tensor.detach().cpu().numpy().transpose(1, 2, 0)            # [H, W, 3]
    img = img * np.array(n["std"]) + np.array(n["mean"])              # desfà (x - m) / s
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


def calcular_mitjana_std(rutes, n_max: int = 500, seed: int = 42):
    """Calcula la mitjana i la desviació típica dels píxels (escala 0-1) d'un
    conjunt d'imatges. S'ha fet servir per obtenir els valors "thyroidxl" de
    NORMALITZACIONS. Cal calcular-ho NOMÉS amb imatges de TRAIN: si s'hi
    fessin servir les de test, el test ja no seria del tot "nou" per al model.
    """
    rng = np.random.default_rng(seed)
    rutes = list(rutes)
    mostra = rng.choice(len(rutes), size=min(n_max, len(rutes)), replace=False)
    suma = suma2 = n = 0.0
    for i in mostra:
        gris = llegir_imatge(rutes[i])[..., 0].astype(np.float64) / 255.0  # R=G=B: n'hi ha prou amb 1 canal
        suma += gris.sum()
        suma2 += (gris ** 2).sum()
        n += gris.size
    mitjana = suma / n
    std = np.sqrt(suma2 / n - mitjana ** 2)
    return float(mitjana), float(std)


def retallar_nodul(imatge: np.ndarray, caixa, marge: float = 0.25) -> np.ndarray:
    """OPCIONAL - retalla la zona del nòdul (amb un marge al voltant).

    Per què pot interessar: el nòdul ocupa de mitjana només un ~6 % de la
    imatge de ThyroidXL. Si classifiquem la imatge sencera, la xarxa ha de
    trobar sola un objecte petit; si li donem el retall, es pot concentrar en
    el nòdul. Però en un ús real caldria saber on és el nòdul (un detector o
    el metge). DECISIÓ PER PARLAR AMB L'EQUIP.

    caixa: [xmin, ymin, xmax, ymax] en píxels (ThyroidXL la dona a labels_orig).
    marge: fracció de la mida de la caixa que s'afegeix a cada costat (0.25 =
           25 %), per incloure el teixit del voltant (el marge del nòdul també
           és diagnòstic).
    """
    x0, y0, x1, y1 = caixa
    dx, dy = (x1 - x0) * marge, (y1 - y0) * marge
    alt, ample = imatge.shape[:2]
    x0, y0 = max(0, int(x0 - dx)), max(0, int(y0 - dy))
    x1, y1 = min(ample, int(x1 + dx)), min(alt, int(y1 + dy))
    return imatge[y0:y1, x0:x1]
