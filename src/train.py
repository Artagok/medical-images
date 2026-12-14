"""Entrenament: el bucle de train/val, el millor checkpoint i l'early stopping.

Aquest fitxer només té les FUNCIONS de l'entrenament. Llegir el config, crear
el model i llançar-ho tot es fa a main_train.py.

Què passa en una ÈPOCA (una passada sencera per totes les imatges de train):

  TRAIN, per a cada lot d'imatges:
    1. el model fa la predicció (forward)              -> logits (i caixa)
    2. la funció de pèrdua mesura quant s'equivoca     -> loss (classe + caixa)
    3. es calcula cap on moure cada pes (backward)     -> gradients
    4. l'optimitzador mou els pesos una mica (step)
  VAL, sense tocar els pesos:
    5. es prediu tot val i es calculen les mateixes pèrdues i mètriques
  DECISIÓ:
    6. si la mètrica vigilada (`monitor`) és la millor fins ara -> es desa el model (checkpoint)
    7. si fa `patience` èpoques que no millora -> s'atura (early stopping)

Què es desa a l'historial, una posició per època, de TRAIN i de VAL:
    loss            la pèrdua total (la que fa servir el backward)
    loss_classe     la part de classificació
    loss_caixa      la part de detecció (i les seves dues parts: loss_l1, loss_giou)
    loss_conf       només amb detectors (YOLOX): "hi ha un nòdul aquí o no"
    auc, sensibilitat, espec_a_sens, vpp, f2, llindar       classificació
    iou, localitzacio                                        detecció
Tenir les pèrdues per separat permet veure si una de les dues tasques es queda
estancada mentre l'altra millora.

Les mètriques de TRAIN són orientatives: es calculen amb les imatges
augmentades i mentre el model va canviant de lot en lot. Serveixen per
comparar-les amb les de val i detectar sobreajust. Amb els detectors (tasca
`deteccio`) de train només es desen les pèrdues: entrenant, el detector no
dona prediccions.
"""

import time
from pathlib import Path

import numpy as np
import torch
from torchvision.ops import box_iou

from losses import caixes_de_sortida, probabilitat_maligne
from metrics import compute_metrics, triar_llindar
from optimizers import lr_actual, pas_scheduler

CLAUS_PERDUA = ("loss", "loss_classe", "loss_caixa", "loss_conf", "loss_l1", "loss_giou")


def calcular_metriques(y, p, sensibilitat_minima=0.90, caixes_pred=None, caixes_reals=None):
    """Totes les mètriques d'una època, a partir de les prediccions acumulades.

    Classificació: crida compute_metrics (metrics.py), que és on viuen totes
    les mètriques. El llindar no és fix: és el que dona sensibilitat >=
    sensibilitat_minima en aquest mateix conjunt. Per això:
        sensibilitat   ~ sensibilitat_minima (per construcció)
        espec_a_sens   l'especificitat que s'aconsegueix exigint aquesta sensibilitat
    És una mesura per SEGUIR l'entrenament i triar la millor època; el resultat
    final es calcula a avaluar_model.py amb el llindar triat només a validació.

    Detecció (si hi ha caixes): iou = solapament mitjà entre la caixa predita i
    la real; localitzacio = fracció d'imatges amb IoU >= 0.5 ("nòdul trobat").
    """
    y, p = np.asarray(y).astype(int), np.asarray(p, dtype=float)
    resultat = {}
    if len(np.unique(y)) == 2:                           # calen malignes i benignes
        llindar = triar_llindar(y, p, "sensibilitat", sensibilitat_minima)
        m = compute_metrics(y, p, llindar)
        resultat = {"auc": m["auc"], "sensibilitat": m["sensibilitat"], "espec_a_sens": m["especificitat"],
                    "vpp": m["vpp"], "f2": m["f2"], "llindar": llindar}
    else:
        resultat = {k: float("nan") for k in ("auc", "sensibilitat", "espec_a_sens", "vpp", "f2", "llindar")}
    if caixes_pred is not None and len(caixes_pred):
        # box_iou compara totes amb totes; la diagonal és cada predita amb la SEVA real
        ious = box_iou(torch.as_tensor(caixes_pred), torch.as_tensor(caixes_reals)).diagonal().numpy()
        resultat["iou"] = float(ious.mean())
        resultat["localitzacio"] = float((ious >= 0.5).mean())
    return resultat


class _Acumulador:
    """Va sumant, lot a lot, les pèrdues i les prediccions d'una època."""

    def __init__(self):
        self.sumes, self.n = {}, 0
        self.y, self.p, self.index, self.caixes_pred, self.caixes_reals = [], [], [], [], []

    def afegir(self, parts, objectiu, p, caixes_pred=None):
        n = len(objectiu["label"])
        for clau, valor in parts.items():                # mitjana ponderada: l'últim lot pot ser més petit
            self.sumes[clau] = self.sumes.get(clau, 0.0) + valor * n
        self.n += n
        if p is None:                                    # detector entrenant: només dona pèrdues
            return
        self.y.append(objectiu["label"].detach().cpu())
        self.index.append(objectiu["index"].detach().cpu())
        self.p.append(p.detach().float().cpu())
        if caixes_pred is not None:
            self.caixes_pred.append(caixes_pred.detach().float().cpu())
            self.caixes_reals.append(objectiu["box"].detach().float().cpu())

    def prediccions(self):
        ajunta = lambda llista: torch.cat(llista).numpy() if llista else None
        return {"y": ajunta(self.y), "p": ajunta(self.p), "index": ajunta(self.index),
                "caixes_pred": ajunta(self.caixes_pred), "caixes_reals": ajunta(self.caixes_reals)}

    def resum(self, sensibilitat_minima):
        pred = self.prediccions()
        resultat = {clau: suma / self.n for clau, suma in self.sumes.items()}
        if pred["p"] is not None:
            resultat.update(calcular_metriques(pred["y"], pred["p"], sensibilitat_minima,
                                               pred["caixes_pred"], pred["caixes_reals"]))
        return resultat, pred


def _al_device(objectiu, device):
    return {clau: valor.to(device) for clau, valor in objectiu.items()}


def passar_pel_model(model, imatges, objectiu=None):
    """Pas 1: la predicció. Els detectors que calculen la seva pròpia pèrdua
    (YOLOX) necessiten rebre també les caixes reals; la resta, només les imatges."""
    if getattr(model, "necessita_objectiu", False):
        return model(imatges, objectiu)
    return model(imatges)


def calcular_perdua(sortides, objectiu, criterion):
    """Pas 2: la pèrdua d'un lot i les seves parts.

    Tres casos, segons què retorna el model:
      * (logits, caixa): tasca conjunta. La pèrdua és classe + pes_caixa * caixa,
        i `criterion.ultimes` en dona cada part.
      * només logits: tota la pèrdua és de classificació.
      * un diccionari amb "perdues": tasca deteccio. El detector ja ha calculat
        les seves pèrdues i aquí només es recullen. A YOLOX:
            loss_caixa   solapament de la caixa (IoU), ja amb el seu pes (x5)
            loss_classe  benigne / maligne de les caixes encertades
            loss_conf    "aquí hi ha un nòdul / aquí no" de totes les candidates
    Retorna (loss per al backward, {"loss": ..., "loss_classe": ..., ...}).
    """
    if isinstance(sortides, dict):
        d = sortides["perdues"]
        numero = lambda v: float(v.detach()) if torch.is_tensor(v) else float(v)
        return d["total_loss"], {"loss": numero(d["total_loss"]), "loss_classe": numero(d["cls_loss"]),
                                 "loss_caixa": numero(d["iou_loss"]), "loss_conf": numero(d["conf_loss"])}
    if isinstance(sortides, tuple):
        loss = criterion(sortides, (objectiu["label"], objectiu["box"]))
        u = criterion.ultimes
        return loss, {"loss": u["loss_total"], "loss_classe": u["loss_classe"], "loss_caixa": u["loss_caixa"],
                      "loss_l1": u["loss_l1"], "loss_giou": u["loss_giou"]}
    loss = criterion(sortides, objectiu["label"])
    return loss, {"loss": loss.item(), "loss_classe": loss.item()}


def _prediccio(sortides):
    """(probabilitat de maligne [N], caixa [N, 4] en fraccions 0-1) d'un lot.
    Qualsevol de les dues pot ser None: un classificador no dona caixa, i un
    detector entrenant no dona prediccions (només pèrdues)."""
    if isinstance(sortides, dict):
        return sortides.get("prob_maligne"), sortides.get("caixa")
    caixa = caixes_de_sortida(sortides[1], retallar=True) if isinstance(sortides, tuple) else None
    return probabilitat_maligne(sortides), caixa


def entrenar_una_epoca(model, loader, optimizer, criterion, device, sensibilitat_minima=0.90, max_lots=None,
                       log_cada=50):
    """Passos 1-4 per a tots els lots de train.
    Retorna el diccionari de pèrdues i mètriques de l'època (vegeu dalt de tot)."""
    model.train()                       # activa dropout i batchnorm en mode entrenament
    acumulador = _Acumulador()
    for k, (imatges, objectiu) in enumerate(loader):
        if max_lots is not None and k >= max_lots:
            break
        imatges, objectiu = imatges.to(device), _al_device(objectiu, device)

        optimizer.zero_grad()           # esborra els gradients del lot anterior
        sortides = passar_pel_model(model, imatges, objectiu)          # 1. predicció
        loss, parts = calcular_perdua(sortides, objectiu, criterion)   # 2. error
        loss.backward()                 # 3. gradients (UN sol backward per a les dues tasques)
        optimizer.step()                # 4. actualitza els pesos

        acumulador.afegir(parts, objectiu, *_prediccio(sortides))
        if log_cada and k % log_cada == 0:
            detall = " | ".join(f"{clau} {valor:.4f}" for clau, valor in parts.items())
            print(f"    lot {k:4d}/{len(loader)}  {detall}", flush=True)
    return acumulador.resum(sensibilitat_minima)[0]


@torch.no_grad()                        # avaluant no calen gradients: va més ràpid i gasta menys memòria
def avaluar(model, loader, criterion, device, sensibilitat_minima=0.90, max_lots=None, tta=False):
    """Pas 5: prediu tot el loader. Retorna (mètriques, prediccions).

    mètriques:   el mateix diccionari que entrenar_una_epoca.
    prediccions: {"y", "p", "index", "caixes_pred", "caixes_reals"} en NumPy,
                 en l'ordre del loader. `index` és la fila del DataFrame.
    criterion:   None per predir sense calcular la pèrdua (avaluació final).
    tta:         True = es prediu també la imatge voltejada horitzontalment i
                 es fa la mitjana de les dues probabilitats (i de les dues
                 caixes, desfent el volteig). El farcit del letterbox és
                 simètric, així que voltejar el tensor és voltejar la imatge.
    """
    model.eval()                        # desactiva dropout; batchnorm fa servir les mitjanes apreses
    acumulador = _Acumulador()
    for k, (imatges, objectiu) in enumerate(loader):
        if max_lots is not None and k >= max_lots:
            break
        imatges, objectiu = imatges.to(device), _al_device(objectiu, device)
        # la pèrdua només es calcula si es demana (criterion); per predir no cal passar l'objectiu
        sortides = passar_pel_model(model, imatges, objectiu if criterion is not None else None)
        parts = calcular_perdua(sortides, objectiu, criterion)[1] if criterion is not None else {}
        p, caixes = _prediccio(sortides)
        if tta:
            p2, c = _prediccio(passar_pel_model(model, torch.flip(imatges, dims=[3])))   # dims=[3]: eix horitzontal
            p = (p + p2) / 2
            if caixes is not None:
                desfeta = torch.stack([1 - c[:, 2], c[:, 1], 1 - c[:, 0], c[:, 3]], dim=1)   # x -> 1 - x
                caixes = (caixes + desfeta) / 2
        acumulador.afegir(parts, objectiu, p, caixes)
    return acumulador.resum(sensibilitat_minima)


def _ha_millorat(valor, millor, mode, min_delta):
    """True si `valor` millora `millor` almenys en min_delta (en el sentit de `mode`)."""
    if np.isnan(valor):
        return False
    if millor is None:
        return True
    return valor < millor - min_delta if mode == "min" else valor > millor + min_delta


def train_model(model, train_loader, val_loader, optimizer, criterion, device, epochs, save_path,
                scheduler=None, monitor="val_espec_a_sens", patience=7, min_delta=0.0,
                sensibilitat_minima=0.90, max_lots=None, log_cada=50, info_checkpoint=None):
    """Bucle d'entrenament complet (signatura acordada + opcionals).

    save_path: on es desa el MILLOR model (segons `monitor`).
    scheduler: el planificador del lr (optimizers.get_scheduler) o None.
    monitor:   clau de l'historial que decideix el millor model, l'early
               stopping i el scheduler `plateau`: "val_espec_a_sens",
               "val_auc", "val_loss"... Si conté "loss", com més baixa millor.
    patience:  èpoques seguides sense millorar abans d'aturar (early stopping).
    min_delta: millora mínima perquè compti (evita perseguir soroll).
    max_lots:  per a proves ràpides; None = tots els lots.
    info_checkpoint: diccionari que es desa dins del checkpoint (p. ex. el config).
    Retorna `history`: un diccionari de llistes, una posició per època.
    """
    mode = "min" if "loss" in monitor else "max"
    history = {"epoch": [], "lr": [], "seconds": []}
    millor, millor_epoca, epoques_sense_millorar = None, None, 0
    model.to(device)
    criterion.to(device)                # els pesos de classe viatgen amb la pèrdua

    for epoca in range(1, epochs + 1):
        inici = time.time()
        lr = lr_actual(optimizer)
        print(f"\nÈpoca {epoca}/{epochs}  (lr {lr:.2e})")
        train = entrenar_una_epoca(model, train_loader, optimizer, criterion, device, sensibilitat_minima,
                                   max_lots, log_cada)
        val, _ = avaluar(model, val_loader, criterion, device, sensibilitat_minima, max_lots)
        segons = time.time() - inici

        # Historial: les mateixes claus per a train i per a val
        for clau, valor in (("epoch", epoca), ("lr", lr), ("seconds", segons)):
            history[clau].append(valor)
        for part, resultats in (("train", train), ("val", val)):
            for clau, valor in resultats.items():
                history.setdefault(f"{part}_{clau}", []).append(valor)
        if monitor not in history:
            disponibles = sorted(k for k in history if k.startswith("val_"))
            raise ValueError(f"monitor desconegut: {monitor!r}. Opcions: {disponibles}")

        resum = " | ".join(f"{clau} {train[clau]:.4f}/{val[clau]:.4f}" for clau in CLAUS_PERDUA if clau in train)
        extres = " | ".join(f"{clau} {val[clau]:.3f}" for clau in ("auc", "espec_a_sens", "iou") if clau in val)
        print(f"  train/val: {resum}\n  val: {extres} | {segons:.0f} s")

        # 6. Checkpoint: es desa si és el millor fins ara (o si és la 1a època: sempre hi ha d'haver un model)
        valor = history[monitor][-1]
        if _ha_millorat(valor, millor, mode, min_delta) or millor_epoca is None:
            if not np.isnan(valor):
                millor = valor
            millor_epoca, epoques_sense_millorar = epoca, 0
            torch.save({"model": model.state_dict(), "epoch": epoca, "monitor": monitor, "valor": valor,
                        "info": info_checkpoint}, save_path)
            print(f"  -> millor model fins ara ({monitor} = {valor:.4f}), desat a {Path(save_path).name}")
        else:
            epoques_sense_millorar += 1

        # El scheduler avança un cop per època; `plateau` mira la mateixa mètrica que el checkpoint
        pas_scheduler(scheduler, valor)

        # 7. Early stopping
        if epoques_sense_millorar >= patience:
            print(f"  Early stopping: {patience} èpoques sense millorar {monitor} "
                  f"(millor: {millor if millor is not None else float('nan'):.4f} a l'època {millor_epoca})")
            break
    history["millor_epoca"] = millor_epoca
    return history
