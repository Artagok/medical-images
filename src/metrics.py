"""Mètriques per a classificació i detecció de nòduls (independents del model).

Dues famílies de mètriques:

1. CLASSIFICACIÓ (una probabilitat de maligne per imatge):
       evaluate_predictions(y_true, y_prob, threshold) -> dict   (signatura acordada)
       triar_llindar(y_true, y_prob, ...)                -> llindar triat a VALIDACIÓ
   AUC, sensibilitat (recall), especificitat, F1, F2, VPP (precisió), VPN,
   matriu de confusió...

   PRIORITAT CLÍNICA (comentari de la presentació de mig curs): un fals negatiu
   (càncer no detectat) és molt pitjor que un fals positiu (punció innecessària).
   Per tant volem MÉS RECALL QUE PRECISIÓ. Com es tradueix aquí:
       * el llindar es tria per garantir una sensibilitat mínima (triar_llindar)
       * els models es comparen amb especificitat_a_sensibilitat(): "amb la
         sensibilitat que exigim, quants falsos positius ens costa?"
       * es reporta F2 (el recall hi compta el doble) a més de F1
       * agregar_per_pacient(): la decisió clínica és per pacient, no per imatge
       * interval_confianca(): quant de soroll té cada número
       * avaluar_tirads(): la referència del radiòleg sobre les mateixes imatges
       * baselines_trivials(): el "terra" que qualsevol model ha de superar

2. DETECCIÓ (caixes + puntuació + classe per imatge):
       evaluate_detections(prediccions, objectius, threshold) -> dict
   * mAP (torchmetrics, estàndard COCO): troba i classifica bé els nòduls?
   * localització: la caixa amb més confiança toca el nòdul real (IoU >= 0.5)?
   * classificació per imatge: es converteix el detector en un classificador
     (probabilitat de maligne de cada imatge) i s'hi aplica evaluate_predictions.
     Així el detector es pot comparar amb el classificador a la MATEIXA taula.

Format d'entrada de la detecció: una llista amb un diccionari per imatge, el
mateix que fan servir els detectors de torchvision:

    prediccions = [{"boxes": [[x0, y0, x1, y1], ...],   # en píxels
                    "scores": [0.91, ...],               # confiança de cada caixa (0-1)
                    "labels": [1, ...]}, ...]            # classe de cada caixa
    objectius   = [{"boxes": [[x0, y0, x1, y1]], "labels": [1]}, ...]

Funciona amb qualsevol detector, només cal posar-ne la sortida en aquest format:
  * torchvision (Faster R-CNN, RetinaNet): ja la dona així. Compte: allà la
    classe 0 és el "fons", per tant benigne = 1 i maligne = 2 -> etiqueta_maligne=2.
  * YOLO (Ultralytics): r.boxes.xyxy, r.boxes.conf, r.boxes.cls de cada resultat.

IMPORTANT per avaluar detectors: posar el llindar de confiança del detector
molt baix (torchvision box_score_thresh=0.001, YOLO conf=0.001). El mAP necessita
totes les caixes, també les poc segures, i la probabilitat per imatge també.
"""

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from torchmetrics.detection import MeanAveragePrecision
from torchvision.ops import box_iou

NOMS_CLASSES = {0: "benigne", 1: "maligne"}


# ============================================================================
# 1. CLASSIFICACIÓ
# ============================================================================
def _divisio(a, b):
    """a / b, o NaN si b és 0 (p. ex. sensibilitat quan no hi ha cap maligne)."""
    return float(a / b) if b else float("nan")


def evaluate_predictions(y_true, y_prob, threshold=0.5):
    """Totes les mètriques de classificació a partir de les probabilitats.

    y_true:    etiquetes reals (0 = benigne, 1 = maligne)
    y_prob:    probabilitat de maligne que dona el model (0 a 1)
    threshold: a partir de quina probabilitat diem "maligne". 0.5 és provisional:
               el bo es tria a VALIDACIÓ amb triar_llindar() i s'aplica a test.

    Les quatre caselles de la matriu de confusió:
        VP (vertader positiu): maligne i el model diu maligne      -> càncer detectat
        FN (fals negatiu):     maligne i el model diu benigne      -> càncer NO detectat (el pitjor)
        FP (fals positiu):     benigne i el model diu maligne      -> punció innecessària
        VN (vertader negatiu): benigne i el model diu benigne
    """
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)
    vn, fp, fn, vp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    sensibilitat = _divisio(vp, vp + fn)          # dels malignes, quants detectem
    especificitat = _divisio(vn, vn + fp)         # dels benignes, quants encertem
    vpp = _divisio(vp, vp + fp)                   # si diu maligne, quantes vegades ho és (precisió)
    return {
        # AUC: no depèn del llindar. Probabilitat que un maligne a l'atzar tingui
        # més puntuació que un benigne a l'atzar (0.5 = atzar, 1 = perfecte)
        "auc": float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) == 2 else float("nan"),
        "sensibilitat": sensibilitat,
        "especificitat": especificitat,
        "vpp": vpp,
        "vpn": _divisio(vn, vn + fn),             # si diu benigne, quantes vegades ho és
        # F1: mitjana harmònica de sensibilitat i VPP (només mira la classe maligna).
        # Tracta igual un fals positiu i un fals negatiu.
        "f1": _divisio(2 * vpp * sensibilitat, vpp + sensibilitat),
        # F2: com l'F1 però la sensibilitat (recall) hi compta el DOBLE que la
        # precisió: F_beta = (1 + beta²)·P·R / (beta²·P + R), amb beta = 2.
        # És la que encaixa amb la nostra prioritat (FN pitjor que FP).
        "f2": _divisio(5 * vpp * sensibilitat, 4 * vpp + sensibilitat),
        "accuracy": _divisio(vp + vn, len(y_true)),
        # accuracy equilibrada: mitjana de sensibilitat i especificitat; no
        # s'enganya amb el desequilibri (dir sempre "benigne" dona 0.5, no 0.74)
        "balanced_accuracy": (sensibilitat + especificitat) / 2,
        "threshold": float(threshold),
        "vp": int(vp), "fn": int(fn), "fp": int(fp), "vn": int(vn),
    }


# La professora va suggerir el nom compute_metrics: és la mateixa funció
compute_metrics = evaluate_predictions


def triar_llindar(y_true, y_prob, criteri="sensibilitat", sensibilitat_minima=0.90):
    """Tria el llindar de decisió amb les dades de VALIDACIÓ (mai amb test).

    criteri="sensibilitat": (PER DEFECTE) el que dona la MÉS ALTA especificitat
                            possible garantint sensibilitat >= sensibilitat_minima.
                            És la nostra prioritat: primer no deixar escapar
                            càncers; després, amb aquesta condició, els mínims
                            falsos positius.
    criteri="youden":       el que maximitza sensibilitat + especificitat - 1.
                            Tracta els dos errors com a IGUAL de greus; el deixem
                            només per comparar.

    Per què cal una sensibilitat MÍNIMA i no "la màxima": dir sempre "maligne"
    dona sensibilitat 1.00 i no serveix de res. L'objectiu té dues parts.

    Compte: la sensibilitat es garanteix a VALIDACIÓ. A test sortirà una mica
    diferent (sovint més baixa): per això cal reportar-la amb interval_confianca().
    """
    fpr, tpr, llindars = roc_curve(np.asarray(y_true).astype(int), np.asarray(y_prob, dtype=float))
    # roc_curve afegeix un primer llindar infinit (ningú és positiu): el traiem
    fpr, tpr, llindars = fpr[1:], tpr[1:], llindars[1:]
    if criteri == "youden":
        return float(llindars[np.argmax(tpr - fpr)])
    if criteri == "sensibilitat":
        valids = np.nonzero(tpr >= sensibilitat_minima)[0]
        # el primer que compleix és el de llindar més alt -> el de menys falsos positius
        return float(llindars[valids[0]])
    raise ValueError(f"criteri desconegut: {criteri!r} (opcions: sensibilitat, youden)")


def especificitat_a_sensibilitat(y_true, y_prob, sensibilitat_minima=0.90):
    """Especificitat que s'obté quan s'exigeix sensibilitat >= sensibilitat_minima.

    Un sol número, que NO depèn de cap llindar fixat abans, per COMPARAR MODELS
    segons la nostra prioritat. Es llegeix: "si exigim detectar el 90 % dels
    malignes, aquest model encerta el X % dels benignes".

    Per què no n'hi ha prou amb l'AUC: l'AUC fa la mitjana de TOTA la corba ROC,
    també de la zona de sensibilitat baixa, on no treballarem mai. Dos models
    amb la mateixa AUC poden ser molt diferents a la zona que ens interessa.

    Ús previst: a VALIDACIÓ, per triar la millor època (checkpoint), per al
    scheduler `plateau` i per comparar experiments. A test es reporten les
    mètriques amb el llindar triat a validació, no aquesta.
    """
    y_true = np.asarray(y_true).astype(int)
    if len(np.unique(y_true)) < 2:
        return float("nan")
    llindar = triar_llindar(y_true, y_prob, "sensibilitat", sensibilitat_minima)
    return evaluate_predictions(y_true, y_prob, llindar)["especificitat"]


def agregar_per_pacient(y_true, y_prob, pacients, com="max"):
    """Passa de prediccions per IMATGE a prediccions per PACIENT.

    Cada pacient té diverses imatges del mateix nòdul. La decisió clínica
    (punxar o no) es pren per pacient, i l'article de ThyroidXL també dona
    sensibilitat i especificitat per pacient.

    com="max":     probabilitat del pacient = la de la imatge MÉS sospitosa.
                   N'hi ha prou que el model vegi malignitat en una imatge.
                   És l'opció conservadora (puja la sensibilitat, baixa
                   l'especificitat) i la coherent amb la nostra prioritat.
    com="mitjana": la mitjana de les seves imatges. Més estable, menys sensible.

    L'etiqueta del pacient és 1 si alguna imatge seva és maligna.
    Retorna (y_true_pacient, y_prob_pacient, ids_pacient), llestos per a
    triar_llindar() i evaluate_predictions(). El llindar per pacient s'ha de
    triar amb les probabilitats per pacient de VALIDACIÓ (no val el d'imatge).
    """
    if com not in ("max", "mitjana"):
        raise ValueError(f"com desconegut: {com!r} (opcions: max, mitjana)")
    y_true, y_prob = np.asarray(y_true).astype(int), np.asarray(y_prob, dtype=float)
    ids, index = np.unique(np.asarray(pacients), return_inverse=True)   # index[i] = posició del pacient de la imatge i
    y_pac, p_pac = np.zeros(len(ids), dtype=int), np.zeros(len(ids))
    for k in range(len(ids)):
        seves = index == k
        y_pac[k] = y_true[seves].max()
        p_pac[k] = y_prob[seves].max() if com == "max" else y_prob[seves].mean()
    return y_pac, p_pac, ids


def interval_confianca(y_true, y_prob, threshold=0.5, pacients=None, n_mostres=1000, confianca=0.95,
                       claus=("auc", "sensibilitat", "especificitat", "vpp", "f2"), seed=42):
    """Interval de confiança de les mètriques per BOOTSTRAP.

    Per què cal: amb ~130 malignes a validació, cada maligne és ~0,7 punts de
    sensibilitat. "Sensibilitat 0,90" pot voler dir de 0,85 a 0,95. Sense
    l'interval no es pot dir si un model és millor que un altre o que la baseline.

    Com funciona: es repeteix n_mostres vegades "triar a l'atzar, AMB
    repetició, tants casos com hi ha i recalcular les mètriques". L'interval
    del 95 % va del percentil 2,5 al 97,5 dels resultats.

    pacients: si es passa (un id per imatge), es remostregen PACIENTS sencers.
              Les imatges d'un mateix pacient s'assemblen molt: tractar-les com
              a independents faria l'interval massa estret (massa optimista).
    El llindar és fix (el triat a validació): no es torna a triar a cada mostra.
    Retorna {mètrica: (inferior, superior)}.
    """
    y_true, y_prob = np.asarray(y_true).astype(int), np.asarray(y_prob, dtype=float)
    rng = np.random.default_rng(seed)
    if pacients is None:
        grups = [np.array([i]) for i in range(len(y_true))]             # cada imatge és el seu propi grup
    else:
        _, index = np.unique(np.asarray(pacients), return_inverse=True)
        grups = [np.nonzero(index == k)[0] for k in range(index.max() + 1)]
    resultats = {c: [] for c in claus}
    for _ in range(n_mostres):
        triats = rng.integers(0, len(grups), len(grups))
        idx = np.concatenate([grups[g] for g in triats])
        m = evaluate_predictions(y_true[idx], y_prob[idx], threshold)
        for c in claus:
            resultats[c].append(m[c])
    cua = (1 - confianca) / 2 * 100
    # nanpercentile: alguna mostra pot quedar sense malignes (mètrica = NaN) i s'ignora
    return {c: (float(np.nanpercentile(v, cua)), float(np.nanpercentile(v, 100 - cua)))
            for c, v in resultats.items()}


# ----------------------------------------------------------------------------
# Baselines: amb què comparem les mètriques del model
# ----------------------------------------------------------------------------
def baselines_trivials(y_true):
    """El "terra": classificadors que no miren la imatge.

    * sempre_benigne: accuracy alta (la proporció de benignes) però
      sensibilitat 0. Demostra per què l'accuracy enganya amb classes desequilibrades.
    * sempre_maligne: sensibilitat 1 (recall perfecte!) però especificitat 0.
      Demostra per què el recall sol no pot ser l'objectiu.
    Tots dos tenen AUC 0,5 i balanced accuracy 0,5.
    """
    y_true = np.asarray(y_true).astype(int)
    return {"sempre_benigne": evaluate_predictions(y_true, np.zeros(len(y_true)), 0.5),
            "sempre_maligne": evaluate_predictions(y_true, np.ones(len(y_true)), 0.5)}


def avaluar_tirads(y_true, tirads, tall=4):
    """La baseline CLÍNICA: què encerta el radiòleg amb la puntuació TI-RADS.

    ThyroidXL porta, a les anotacions de cada nòdul, el TI-RADS (1 a 5) que el
    radiòleg va posar en fer l'ecografia. Regla: TI-RADS >= tall -> "sospitós".
    Es calcula sobre les MATEIXES imatges (o pacients) que el model i amb les
    mateixes mètriques, de manera que es poden posar a la mateixa taula.

    tall=4: sospitós a partir de TI-RADS 4 (molt sensible, poc específic).
    tall=5: només TI-RADS 5 (més específic, deixa escapar més malignes).
    Els nòduls sense TI-RADS anotat (None / NaN) s'exclouen; `n` diu quants en queden.
    L'AUC surt de fer servir el TI-RADS com a puntuació (només té 5 valors).
    """
    tirads = np.array([np.nan if t is None else t for t in tirads], dtype=float)
    valids = ~np.isnan(tirads)
    resultat = evaluate_predictions(np.asarray(y_true)[valids], tirads[valids], threshold=tall)
    resultat["n"] = int(valids.sum())
    return resultat


# ============================================================================
# 2. DETECCIÓ
# ============================================================================
def _a_tensors(d, amb_scores):
    """Converteix un diccionari d'una imatge (llistes, NumPy o tensors) al
    format de torchmetrics: boxes float [N, 4], labels int64 [N], scores float [N]."""
    caixes = torch.as_tensor(np.asarray(d["boxes"], dtype=np.float32)).reshape(-1, 4)
    sortida = {"boxes": caixes,
               "labels": torch.as_tensor(np.asarray(d["labels"]), dtype=torch.int64).reshape(-1)}
    if amb_scores:
        sortida["scores"] = torch.as_tensor(np.asarray(d["scores"], dtype=np.float32)).reshape(-1)
    return sortida


def calcular_map(prediccions, objectius, agnostic=False):
    """mAP amb torchmetrics (la definició oficial de COCO).

    Com funciona, per a cada classe:
      1. Ordena totes les caixes predites de totes les imatges per confiança.
      2. Recorre-les: una caixa és un ENCERT si toca (IoU >= 0.5) un nòdul real
         de la mateixa classe que encara no s'havia trobat; si no, és un error.
      3. Amb això dibuixa la corba precisió-recall i n'agafa l'àrea = AP.
    mAP = mitjana de l'AP de les classes (benigne i maligne).

    map_50:  IoU >= 0.5 per comptar com a encert (el més habitual en mèdica)
    map:     mitjana amb IoU de 0.5 a 0.95 (més exigent amb la precisió de la caixa)
    agnostic=True: ignora la classe (tot és "nòdul"): mesura NOMÉS si troba el nòdul.
    """
    preds = [_a_tensors(p, amb_scores=True) for p in prediccions]
    objs = [_a_tensors(o, amb_scores=False) for o in objectius]
    if agnostic:
        for d in preds + objs:
            d["labels"] = torch.zeros_like(d["labels"])
    metrica = MeanAveragePrecision(box_format="xyxy", iou_type="bbox", class_metrics=not agnostic)
    metrica.update(preds, objs)
    r = metrica.compute()
    resultat = {"map": float(r["map"]), "map_50": float(r["map_50"]), "map_75": float(r["map_75"])}
    if not agnostic:
        # AP@[0.5:0.95] de cada classe (torchmetrics les dona en l'ordre de r["classes"])
        for classe, ap in zip(r["classes"].reshape(-1).tolist(), r["map_per_class"].reshape(-1).tolist()):
            resultat[f"ap_classe_{classe}"] = float(ap)
    return resultat


def localitzacio(prediccions, objectius, iou_llindar=0.5):
    """De cada imatge, agafa la caixa amb MÉS confiança (sigui de la classe que
    sigui) i mira si toca el nòdul real.

    Retorna:
      * localitzacio: % d'imatges on la millor caixa té IoU >= iou_llindar amb el nòdul
      * iou_mitjana:  IoU mitjana d'aquesta millor caixa (0 si no hi ha cap caixa)
      * sense_deteccio: imatges on el detector no ha donat cap caixa
    Fàcil d'explicar: "el model troba el nòdul en el X % de les imatges".
    """
    ious, sense = [], 0
    for p, o in zip(prediccions, objectius):
        p, o = _a_tensors(p, amb_scores=True), _a_tensors(o, amb_scores=False)
        if len(p["boxes"]) == 0:
            sense += 1
            ious.append(0.0)
            continue
        millor = p["boxes"][p["scores"].argmax()].unsqueeze(0)          # [1, 4]
        ious.append(float(box_iou(millor, o["boxes"]).max()))           # contra el nòdul real més proper
    ious = np.array(ious)
    return {"localitzacio": float((ious >= iou_llindar).mean()), "iou_mitjana": float(ious.mean()),
            "sense_deteccio": int(sense)}


def probabilitat_maligne_per_imatge(prediccions, etiqueta_maligne=1):
    """Converteix la sortida del detector en UNA probabilitat de maligne per imatge:
    la confiança més alta entre les caixes de classe "maligne" (0 si no n'hi ha cap).

    Per què el màxim: si el detector veu, encara que sigui en una caixa, un
    nòdul maligne amb confiança 0.8, la imatge és sospitosa al 80 %.
    Per això cal avaluar amb un llindar de confiança del detector molt baix:
    si el detector amaga les caixes poc segures, perdem aquesta informació.
    """
    probs = []
    for p in prediccions:
        p = _a_tensors(p, amb_scores=True)
        malignes = p["scores"][p["labels"] == etiqueta_maligne]
        probs.append(float(malignes.max()) if len(malignes) else 0.0)
    return np.array(probs)


def etiqueta_per_imatge(objectius, etiqueta_maligne=1):
    """1 si la imatge té algun nòdul maligne, 0 si no (la "veritat" per imatge)."""
    return np.array([int(etiqueta_maligne in np.asarray(o["labels"]).reshape(-1).tolist()) for o in objectius])


def evaluate_detections(prediccions, objectius, threshold=0.5, iou_llindar=0.5, etiqueta_maligne=1):
    """Totes les mètriques d'un detector amb classificació, en un sol diccionari.

    threshold:        llindar de la probabilitat de maligne PER IMATGE (com a
                      evaluate_predictions; el bo es tria a validació).
    iou_llindar:      IoU mínima perquè la caixa compti com a nòdul trobat.
    etiqueta_maligne: 1 amb les nostres etiquetes (0/1); 2 amb torchvision (0 = fons).
    Retorna claus amb prefix:
        det_*  mètriques de detecció (mAP, localització)
        img_*  mètriques de classificació per imatge (AUC, sensibilitat...)
    """
    resultat = {f"det_{k}": v for k, v in calcular_map(prediccions, objectius).items()}
    agnostic = calcular_map(prediccions, objectius, agnostic=True)
    resultat["det_map_50_nodul"] = agnostic["map_50"]          # troba el nòdul, sense mirar la classe
    resultat.update({f"det_{k}": v for k, v in localitzacio(prediccions, objectius, iou_llindar).items()})
    y_true = etiqueta_per_imatge(objectius, etiqueta_maligne)
    y_prob = probabilitat_maligne_per_imatge(prediccions, etiqueta_maligne)
    resultat.update({f"img_{k}": v for k, v in evaluate_predictions(y_true, y_prob, threshold).items()})
    return resultat


# ============================================================================
# 3. FIGURES
# ============================================================================
# Totes les funcions retornen la figura de matplotlib i, si se'ls passa `ruta`,
# la desen en PNG. matplotlib s'importa a dins de cada funció perquè importar
# metrics.py (per exemple durant l'entrenament) no obri cap finestra ni
# canviï la configuració gràfica de qui el fa servir.
#
# Colors: els 3 primers de la paleta categòrica de referència (validada per a
# daltonisme), sempre en el mateix ordre: el model 1 sempre és blau, el 2
# taronja, el 3 aiguamarina. La matriu de confusió fa servir un sol blau, de
# clar (pocs casos) a fosc (molts).
COLORS_SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]
BLAUS = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
TINTA, TINTA_SUAU, GRIS_REFERENCIA = "#0b0b0b", "#52514e", "#a3a29c"


def _estil(ax, titol=None):
    """Estil comú: graella i eixos discrets, perquè destaquin les dades."""
    ax.grid(color="#e4e3df", linewidth=0.8)
    ax.set_axisbelow(True)
    for costat in ("top", "right"):
        ax.spines[costat].set_visible(False)
    for costat in ("left", "bottom"):
        ax.spines[costat].set_color(GRIS_REFERENCIA)
    ax.tick_params(colors=TINTA_SUAU, labelsize=9)
    ax.xaxis.label.set_color(TINTA_SUAU)
    ax.yaxis.label.set_color(TINTA_SUAU)
    if titol:
        ax.set_title(titol, loc="left", fontsize=11, color=TINTA)


def _desar(fig, ruta):
    if ruta is not None:
        fig.savefig(ruta, dpi=130, bbox_inches="tight", facecolor="white")
    return fig


def figura_roc(corbes, llindars=None, titol="Corba ROC", ruta=None):
    """Corba ROC d'un o més models a la mateixa figura (per comparar-los).

    corbes:   {nom_model: (y_true, y_prob)}, p. ex.
              {"Classificador": (y, p_cls), "Detector": (y, p_det)}
    llindars: opcional, {nom_model: llindar}: marca a la corba el punt on
              treballa el model amb aquell llindar (sensibilitat / especificitat).

    Com llegir-la: cada punt és un llindar possible. Eix x = falsos positius
    (1 - especificitat), eix y = sensibilitat. Com més a prop de la cantonada
    de dalt a l'esquerra, millor. La diagonal és l'atzar (AUC 0.5).
    """
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    ax.plot([0, 1], [0, 1], color=GRIS_REFERENCIA, linewidth=1, linestyle="--", label="atzar (AUC 0.50)")
    for color, (nom, (y_true, y_prob)) in zip(COLORS_SERIES, corbes.items()):
        y_true, y_prob = np.asarray(y_true).astype(int), np.asarray(y_prob, dtype=float)
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        etiqueta = f"{nom} · AUC {roc_auc_score(y_true, y_prob):.2f}"
        if llindars and nom in llindars:
            # el punt de treball va marcat a la corba i descrit a la llegenda
            # (a la llegenda, i no al costat del punt, perquè dos models amb
            # punts a prop no facin xocar els textos)
            m = evaluate_predictions(y_true, y_prob, llindars[nom])
            ax.plot(1 - m["especificitat"], m["sensibilitat"], "o", markersize=8, color=color,
                    markeredgecolor="white", markeredgewidth=2, zorder=3)
            etiqueta += (f"\n   ● llindar {llindars[nom]:.2f}: sens {m['sensibilitat']:.2f},"
                         f" espec {m['especificitat']:.2f}")
        ax.plot(fpr, tpr, color=color, linewidth=2, label=etiqueta)
    ax.set_xlim(-0.01, 1.01), ax.set_ylim(-0.01, 1.01)
    ax.set_xlabel("1 − especificitat (falsos positius)")
    ax.set_ylabel("sensibilitat (malignes detectats)")
    _estil(ax, titol)
    ax.legend(loc="lower right", fontsize=9, frameon=False, labelcolor=TINTA)
    fig.tight_layout()
    return _desar(fig, ruta)


def figura_llindar(y_true, y_prob, llindar=None, sensibilitat_minima=0.90,
                   titol="Efecte del llindar de decisió", ruta=None):
    """Sensibilitat, especificitat i precisió (VPP) segons el llindar.

    És la figura que explica el compromís recall / precisió: com més BAIX el
    llindar, més casos diem "maligne" -> puja la sensibilitat (menys FN) i
    baixen l'especificitat i la precisió (més FP).
    Marca la sensibilitat mínima exigida (línia horitzontal) i el llindar triat
    (línia vertical); si no es passa `llindar`, es tria aquí amb triar_llindar().
    """
    import matplotlib.pyplot as plt
    y_true, y_prob = np.asarray(y_true).astype(int), np.asarray(y_prob, dtype=float)
    if llindar is None:
        llindar = triar_llindar(y_true, y_prob, "sensibilitat", sensibilitat_minima)
    llindars = np.linspace(0, 1, 101)
    m = [evaluate_predictions(y_true, y_prob, t) for t in llindars]
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    for color, (clau, nom) in zip(COLORS_SERIES, (("sensibilitat", "sensibilitat (recall)"),
                                                   ("especificitat", "especificitat"),
                                                   ("vpp", "precisió (VPP)"))):
        ax.plot(llindars, [x[clau] for x in m], color=color, linewidth=2, label=nom)
    ax.axhline(sensibilitat_minima, color=GRIS_REFERENCIA, linewidth=1, linestyle="--")
    ax.axvline(llindar, color=TINTA_SUAU, linewidth=1, linestyle=":")
    triat = evaluate_predictions(y_true, y_prob, llindar)
    ax.set_xlim(0, 1), ax.set_ylim(0, 1.03)
    ax.set_xlabel("llindar (probabilitat a partir de la qual diem «maligne»)")
    _estil(ax, f"{titol}\nllindar {llindar:.2f} · sensibilitat {triat['sensibilitat']:.2f} · "
               f"especificitat {triat['especificitat']:.2f} · precisió {triat['vpp']:.2f}")
    ax.title.set_fontsize(10.5)
    ax.legend(loc="lower left", fontsize=9, frameon=False, labelcolor=TINTA)
    fig.tight_layout()
    return _desar(fig, ruta)


def figura_matriu_confusio(metriques, titol="Matriu de confusió", ruta=None):
    """Matriu de confusió a partir del diccionari d'evaluate_predictions.

    Files = la veritat; columnes = el que diu el model. A cada casella: el
    nombre d'imatges i el % de la seva FILA (així la casella "maligne -> maligne"
    és directament la sensibilitat, i "benigne -> benigne" l'especificitat).
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    valors = np.array([[metriques["vn"], metriques["fp"]], [metriques["fn"], metriques["vp"]]])
    per_fila = valors / np.maximum(valors.sum(axis=1, keepdims=True), 1)
    noms = [["VN", "FP"], ["FN", "VP"]]
    fig, ax = plt.subplots(figsize=(4.8, 4.3))
    ax.imshow(per_fila, cmap=LinearSegmentedColormap.from_list("blaus", BLAUS), vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            fosc = per_fila[i, j] > 0.55                     # text blanc sobre blau fosc
            ax.text(j, i, f"{noms[i][j]}\n{valors[i, j]}\n{per_fila[i, j]:.0%}", ha="center", va="center",
                    fontsize=11, color="white" if fosc else TINTA)
    ax.set_xticks([0, 1], ["benigne", "maligne"])
    ax.set_yticks([0, 1], ["benigne", "maligne"])
    ax.set_xlabel("predicció del model")
    ax.set_ylabel("diagnòstic real")
    ax.tick_params(colors=TINTA_SUAU, length=0)
    for costat in ax.spines.values():
        costat.set_visible(False)
    ax.set_title(f"{titol}\nllindar {metriques['threshold']:.2f} · sensibilitat {metriques['sensibilitat']:.2f}"
                 f" · especificitat {metriques['especificitat']:.2f}", loc="left", fontsize=10.5, color=TINTA)
    fig.tight_layout()
    return _desar(fig, ruta)


def figura_precisio_recall(prediccions, objectius, titol="Detecció: precisió-recall (IoU ≥ 0.5)", ruta=None):
    """Corba precisió-recall del detector, la que hi ha "darrere" del mAP.

    Una línia per classe (benigne, maligne) i una per a "nòdul" sense classe.
    Eix x = recall: dels nòduls reals, quants troba. Eix y = precisió: de les
    caixes que dona, quantes són correctes. L'àrea sota cada línia és l'AP;
    la mitjana de les classes és el mAP@0.5.
    """
    import matplotlib.pyplot as plt
    preds = [_a_tensors(p, amb_scores=True) for p in prediccions]
    objs = [_a_tensors(o, amb_scores=False) for o in objectius]

    def corbes(preds, objs):
        # extended_summary=True: torchmetrics retorna també la corba sencera.
        # precision té forma [llindars IoU, 101 punts de recall, classes, mides, màx. deteccions]
        m = MeanAveragePrecision(box_format="xyxy", iou_type="bbox", extended_summary=True)
        m.update(preds, objs)
        r = m.compute()
        classes = r["classes"].reshape(-1).tolist()
        return {c: r["precision"][0, :, k, 0, -1].numpy() for k, c in enumerate(classes)}   # IoU 0.5, totes les mides

    per_classe = corbes(preds, objs)
    sense_classe = corbes([{**p, "labels": torch.zeros_like(p["labels"])} for p in preds],
                          [{**o, "labels": torch.zeros_like(o["labels"])} for o in objs])[0]
    recall = np.linspace(0, 1, 101)
    fig, ax = plt.subplots(figsize=(5.8, 4.6))
    series = [(str(NOMS_CLASSES.get(c, c)), p) for c, p in per_classe.items()] + [("nòdul (sense classe)", sense_classe)]
    for color, (nom, precisio) in zip(COLORS_SERIES, series):
        valid = precisio >= 0                                   # -1 = recall que el model no arriba a assolir
        ap = float(np.mean(np.where(valid, precisio, 0)))
        ax.plot(recall[valid], precisio[valid], color=color, linewidth=2, label=f"{nom} (AP {ap:.2f})")
    ax.set_xlim(0, 1.01), ax.set_ylim(0, 1.03)
    ax.set_xlabel("recall (nòduls reals trobats)")
    ax.set_ylabel("precisió (caixes correctes)")
    _estil(ax, titol)
    ax.legend(loc="lower left", fontsize=9, frameon=False, labelcolor=TINTA)
    fig.tight_layout()
    return _desar(fig, ruta)


def figura_corbes_entrenament(history, ruta=None):
    """Corbes d'entrenament: una gràfica per mètrica, amb train i val juntes.

    history: diccionari de llistes, una posició per època, amb claus del tipus
             train_loss / val_loss, train_auc / val_auc... (les que hi hagi).
    Com llegir-les: si train continua millorant però val s'estanca o empitjora,
    el model està memoritzant (sobreajust). L'època marcada és la millor de val.
    """
    import matplotlib.pyplot as plt
    metriques = sorted({k.split("_", 1)[1] for k in history if k.startswith(("train_", "val_"))})
    fig, eixos = plt.subplots(1, len(metriques), figsize=(4.6 * len(metriques), 3.8), squeeze=False)
    for ax, metrica in zip(eixos[0], metriques):
        for color, part in zip(COLORS_SERIES, ("train", "val")):
            valors = history.get(f"{part}_{metrica}")
            if valors is None:
                continue
            epoques = np.arange(1, len(valors) + 1)
            ax.plot(epoques, valors, color=color, linewidth=2, label=part)
            if part == "val":
                # la millor època de val: mínim per a la pèrdua, màxim per a la resta
                millor = int(np.nanargmin(valors) if "loss" in metrica else np.nanargmax(valors))
                ax.plot(epoques[millor], valors[millor], "o", markersize=8, color=color,
                        markeredgecolor="white", markeredgewidth=2, zorder=3)
                ax.annotate(f"millor: època {millor + 1}\n{valors[millor]:.3f}", (epoques[millor], valors[millor]),
                            xytext=(8, 8), textcoords="offset points", fontsize=8.5, color=TINTA_SUAU)
        ax.set_xlabel("època")
        _estil(ax, metrica)
        ax.legend(fontsize=9, frameon=False, labelcolor=TINTA)
    fig.tight_layout()
    return _desar(fig, ruta)
