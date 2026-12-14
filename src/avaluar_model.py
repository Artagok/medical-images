"""Avaluació final d'un model entrenat: mètriques, prediccions i figures per dataset.

Es crida sola al final de main_train.py, i també es pot executar a part sobre
un experiment ja entrenat (des de l'arrel del repo):

    python src/avaluar_model.py --experiment outputs/experiments/<carpeta>

Què fa:
  1. Prediu VALIDACIÓ i hi tria el llindar de decisió: el que dona sensibilitat
     >= sensibilitat_minima amb els mínims falsos positius. Un llindar per
     imatge i un per pacient.
  2. Per a cada conjunt de `datasets_avaluacio` (val, test...), amb AQUELLS
     llindars i sense tornar-los a triar, calcula i desa:
        resultats_<conjunt>.json    mètriques per imatge i per pacient, amb
                                    intervals de confiança, detecció i baselines
        prediccions_<conjunt>.csv   una fila per imatge: etiqueta, probabilitat,
                                    decisió, caixa predita i real, IoU
  3. Desa llindars.json i les figures (corbes d'entrenament, ROC, llindar,
     matriu de confusió).

Compte en llegir els resultats: a VALIDACIÓ el llindar s'ha triat amb aquelles
mateixes imatges, per tant les seves mètriques són una mica optimistes. El
resultat que compta és el de TEST.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torchvision.ops import box_iou

from configuracio import (CONJUNTS_EXTERNS, RAIZ_REPO, carregar_config, carregar_extern, crear_model, desar_json, es_conjunta, preparar_dades,
                          triar_device, validar_config)
from dataset import get_loader
from metrics import (agregar_per_pacient, baselines_trivials, compute_metrics, evaluate_detections,
                     interval_confianca, triar_llindar)
from train import avaluar

CLAUS_BASELINE = ("accuracy", "sensibilitat", "especificitat", "auc")


def predir(model, df, cfg, val_tf, device, data_dir=None):
    """Prediccions del model per a totes les imatges d'un DataFrame (sense augmentació).
    data_dir: carpeta de les imatges; per defecte la de ThyroidXL (camp data_dir)."""
    loader = get_loader(df, cfg["batch_size"], val_tf, data_dir=data_dir or RAIZ_REPO / cfg["data_dir"],
                        num_workers=cfg["num_workers"], amb_caixes=es_conjunta(cfg), format_complet=True)
    _, pred = avaluar(model, loader, None, device, cfg["sensibilitat_minima"], cfg["max_lots"], tta=cfg["tta"])
    pred["pacients"] = df["patient_id"].to_numpy()[pred["index"]]
    pred["imatges"] = df["image"].to_numpy()[pred["index"]]
    return pred


def _amb_interval(y, p, llindar, pacients, n_mostres):
    """compute_metrics + interval de confiança del 95 % (remostrejant pacients)."""
    m = compute_metrics(y, p, llindar)
    if n_mostres:
        m["ic95"] = interval_confianca(y, p, llindar, pacients=pacients, n_mostres=n_mostres)
    return m


def resultats_dataset(nom, pred, llindars, cfg):
    """Totes les mètriques d'un conjunt, amb els llindars triats a validació."""
    y, p, pacients = pred["y"], pred["p"], pred["pacients"]
    extern = nom in CONJUNTS_EXTERNS
    y_pac, p_pac, ids = agregar_per_pacient(y, p, pacients, cfg["agregacio_pacient"])
    resultat = {
        "dataset": nom,
        # extern = d'un altre hospital (TN3K): avaluació externa, amb el llindar de ThyroidXL
        "extern": extern,
        "n_imatges": int(len(y)), "n_pacients": None if extern else int(len(ids)),
        "malignes_imatges": float(np.mean(y)), "malignes_pacients": None if extern else float(np.mean(y_pac)),
        "sensibilitat_minima": cfg["sensibilitat_minima"],
        "llindar_triat_a": "val",
        "tta": cfg["tta"],
        # Per imatge: cada imatge és un cas
        "per_imatge": _amb_interval(y, p, llindars["imatge"], pacients, cfg["ic_mostres"]),
        # Per pacient: la probabilitat del pacient és la de la seva imatge més sospitosa (o la mitjana)
        # (els conjunts externs no tenen identificador de pacient: només hi ha mètriques per imatge)
        "per_pacient": None if extern else _amb_interval(y_pac, p_pac, llindars["pacient"], None, cfg["ic_mostres"]),
        # El terra que qualsevol model ha de superar
        "baselines": {nom_b: {c: m[c] for c in CLAUS_BASELINE} for nom_b, m in baselines_trivials(y).items()},
    }
    if pred["caixes_pred"] is not None:
        # Detecció: les mateixes mètriques que per a un detector complet (mAP, localització).
        # El model dona UNA caixa i una probabilitat p: es presenta com dues caixes
        # iguals, "maligne" amb confiança p i "benigne" amb confiança 1 - p.
        mida = cfg["img_size"]
        prediccions = [{"boxes": [(c * mida).tolist()] * 2, "scores": [float(pi), float(1 - pi)], "labels": [1, 0]}
                       for c, pi in zip(pred["caixes_pred"], p)]
        objectius = [{"boxes": [(c * mida).tolist()], "labels": [int(yi)]} for c, yi in zip(pred["caixes_reals"], y)]
        d = evaluate_detections(prediccions, objectius, threshold=llindars["imatge"])
        resultat["deteccio"] = {clau[4:]: valor for clau, valor in d.items() if clau.startswith("det_")}
    return resultat


def desar_prediccions(ruta, pred, llindar):
    """Una fila per imatge. Amb aquest fitxer es poden recalcular mètriques,
    provar altres llindars o mirar els errors un per un sense tornar a predir."""
    taula = {"image": pred["imatges"], "patient_id": pred["pacients"], "label": pred["y"],
             "prob_maligne": np.round(pred["p"], 5), "prediccio": (pred["p"] >= llindar).astype(int)}
    if pred["caixes_pred"] is not None:
        for j, costat in enumerate(("x0", "y0", "x1", "y1")):      # caixes en fraccions de la imatge (0 a 1)
            taula[f"pred_{costat}"] = np.round(pred["caixes_pred"][:, j], 4)
            taula[f"real_{costat}"] = np.round(pred["caixes_reals"][:, j], 4)
        ious = box_iou(torch.as_tensor(pred["caixes_pred"]), torch.as_tensor(pred["caixes_reals"])).diagonal()
        taula["iou"] = np.round(ious.numpy(), 4)
    pd.DataFrame(taula).to_csv(ruta, index=False)


def desar_figures(carpeta, prediccions, llindars, resultats):
    """Corbes d'entrenament (si hi ha history.json), ROC, efecte del llindar i matrius de confusió."""
    import matplotlib
    matplotlib.use("Agg")                         # només desar, sense obrir finestres
    import matplotlib.pyplot as plt
    from metrics import figura_corbes_entrenament, figura_llindar, figura_matriu_confusio, figura_roc

    ruta_history = carpeta / "history.json"
    if ruta_history.exists():
        history = json.loads(ruta_history.read_text(encoding="utf-8"))
        nan = float("nan")
        # dues figures: les pèrdues (total, classificació, detecció) i les mètriques
        for nom, claus in (("corbes_perdues", ("loss", "loss_classe", "loss_caixa", "loss_conf", "loss_dfl")),
                           ("corbes_metriques", ("auc", "espec_a_sens", "iou"))):
            tros = {f"{part}_{c}": [nan if v is None else v for v in history[f"{part}_{c}"]]
                    for c in claus for part in ("train", "val") if f"{part}_{c}" in history}
            if tros:
                figura_corbes_entrenament(tros, ruta=carpeta / f"{nom}.png")
    corbes = {nom: (pred["y"], pred["p"]) for nom, pred in prediccions.items()}
    figura_roc(corbes, llindars={nom: llindars["imatge"] for nom in corbes},
               titol="ROC per imatge (llindar triat a validació)", ruta=carpeta / "roc.png")
    val = prediccions["val"]
    figura_llindar(val["y"], val["p"], llindars["imatge"], llindars["sensibilitat_minima"],
                   titol="Validació: efecte del llindar", ruta=carpeta / "llindar_val.png")
    for nom, r in resultats.items():
        figura_matriu_confusio(r["per_imatge"], titol=f"{nom}, per imatge", ruta=carpeta / f"matriu_confusio_{nom}.png")
    plt.close("all")


def avaluar_experiment(carpeta, cfg, model, dfs, val_tf, device):
    """Passos 1-3 de dalt de tot. `dfs` = {"train": df, "val": df, "test": df}.
    A més d'aquests, `datasets_avaluacio` pot incloure conjunts externs (tn3k,
    tn3k_tot); si no s'han preparat, se salten amb un avís.
    Retorna {nom del conjunt: resultats}."""
    carpeta = Path(carpeta)
    fonts = {nom: (df, None) for nom, df in dfs.items()}
    noms = []
    for nom in dict.fromkeys(["val"] + list(cfg["datasets_avaluacio"])):   # val sempre: s'hi tria el llindar
        if nom in CONJUNTS_EXTERNS and nom not in fonts:
            extern = carregar_extern(nom)
            if extern is None:
                print(f"Avís: el conjunt extern {nom!r} no s'ha preparat (python src/preparar_tn3k.py); se salta")
                continue
            fonts[nom] = extern
        if nom not in fonts:
            raise ValueError(f"datasets_avaluacio: conjunt desconegut {nom!r} "
                             f"(opcions: {list(dfs) + list(CONJUNTS_EXTERNS)})")
        noms.append(nom)
    cfg = {**cfg, "datasets_avaluacio": [n for n in cfg["datasets_avaluacio"] if n in noms]}
    model.to(device)
    prediccions = {nom: predir(model, fonts[nom][0], cfg, val_tf, device, fonts[nom][1]) for nom in noms}
    return desar_avaluacio(carpeta, cfg, prediccions)


def desar_avaluacio(carpeta, cfg, prediccions):
    """Passos 1-3 a partir de prediccions JA fetes: {conjunt: {"y", "p",
    "pacients", "imatges", "caixes_pred", "caixes_reals"}} (ha d'incloure "val").

    Està separada d'avaluar_experiment perquè també la facin servir els models
    que no passen pel nostre bucle (YOLO d'Ultralytics): prediuen a la seva
    manera i aquí reben exactament el mateix tractament que la resta.
    """
    carpeta = Path(carpeta)

    # 1. Llindars, NOMÉS amb validació
    val = prediccions["val"]
    y_pac, p_pac, _ = agregar_per_pacient(val["y"], val["p"], val["pacients"], cfg["agregacio_pacient"])
    llindars = {"imatge": triar_llindar(val["y"], val["p"], "sensibilitat", cfg["sensibilitat_minima"]),
                "pacient": triar_llindar(y_pac, p_pac, "sensibilitat", cfg["sensibilitat_minima"]),
                "sensibilitat_minima": cfg["sensibilitat_minima"], "triat_a": "val",
                "agregacio_pacient": cfg["agregacio_pacient"], "tta": cfg["tta"]}
    desar_json(carpeta / "llindars.json", llindars)

    # 2. Resultats i prediccions de cada conjunt
    resultats = {}
    for nom in cfg["datasets_avaluacio"]:
        resultats[nom] = resultats_dataset(nom, prediccions[nom], llindars, cfg)
        desar_json(carpeta / f"resultats_{nom}.json", resultats[nom])
        desar_prediccions(carpeta / f"prediccions_{nom}.csv", prediccions[nom], llindars["imatge"])

    # 3. Figures i resum per pantalla
    desar_figures(carpeta, {n: prediccions[n] for n in resultats} | {"val": val}, llindars, resultats)
    print(f"\nLlindar (triat a val, sensibilitat >= {cfg['sensibilitat_minima']}): "
          f"imatge {llindars['imatge']:.3f} | pacient {llindars['pacient']:.3f}")
    print(f"{'conjunt':8s}{'unitat':9s}{'n':>6s}{'AUC':>7s}{'sens':>7s}{'espec':>7s}{'VPP':>7s}{'F2':>7s}")
    for nom, r in resultats.items():
        for unitat, n in (("imatge", r["n_imatges"]), ("pacient", r["n_pacients"])):
            m = r[f"per_{unitat}"]
            if m is None:                                  # conjunt extern: sense pacients
                continue
            print(f"{nom:8s}{unitat:9s}{n:6d}{m['auc']:7.3f}{m['sensibilitat']:7.3f}{m['especificitat']:7.3f}"
                  f"{m['vpp']:7.3f}{m['f2']:7.3f}")
        if "deteccio" in r:
            d = r["deteccio"]
            print(f"{'':8s}detecció: nòdul trobat (IoU >= 0.5) en el {d['localitzacio']:.0%} de les imatges | "
                  f"IoU mitjana {d['iou_mitjana']:.2f} | mAP@50 {d['map_50']:.3f}")
    return resultats


def main():
    p = argparse.ArgumentParser(description="Avalua un model ja entrenat")
    p.add_argument("--experiment", required=True, help="carpeta de l'experiment (amb config.yaml i best_model.pt)")
    p.add_argument("--datasets", nargs="+",
                   help="sobreescriu datasets_avaluacio (p. ex. val test tn3k). El llindar es tria sempre a val")
    p.add_argument("--tta", action="store_true", help="avaluar amb TTA (imatge tal qual + voltejada)")
    args = p.parse_args()

    carpeta = Path(args.experiment)
    cfg = validar_config(carregar_config(carpeta / "config.yaml"))   # el config que va desar main_train.py
    if args.datasets:
        cfg["datasets_avaluacio"] = args.datasets
    if args.tta:
        cfg["tta"] = True
    cfg["max_lots"] = None                                         # en tornar a avaluar, totes les imatges (sense límit de prova)
    device = triar_device(cfg["device"])
    dades = preparar_dades(cfg)                                    # la mateixa mostra que a l'entrenament (mateixa llavor)
    cfg["pretrained"] = False                                      # no cal baixar pesos: es carreguen els entrenats
    model = crear_model(cfg)
    punt = torch.load(carpeta / "best_model.pt", map_location="cpu")
    model.load_state_dict(punt["model"])
    print(f"Model de l'època {punt['epoch']} ({punt['monitor']} = {punt['valor']:.4f})")
    dfs = {"train": dades["df_train"], "val": dades["df_val"], "test": dades["df_test"]}
    avaluar_experiment(carpeta, cfg, model, dfs, dades["val_tf"], device)


if __name__ == "__main__":
    main()
