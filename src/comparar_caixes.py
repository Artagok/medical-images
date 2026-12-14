"""Compara visualment la caixa del nòdul que prediu el model amb l'original.

Per a un experiment ja avaluat, agafa les prediccions desades
(prediccions_<conjunt>.csv) i fa dues figures, cadascuna amb 10 imatges:

  1. caixes_iou_<conjunt>.png      les 5 imatges on la caixa predita encaixa
                                   millor amb l'original (IoU més alta) i les 5 pitjors
  2. caixes_classe_<conjunt>.png   les 5 imatges on el model encerta benigne/maligne
                                   amb més seguretat i les 5 on s'equivoca amb més
                                   seguretat (segons la probabilitat de maligne)

A cada imatge: la caixa ORIGINAL (verd, contínua) i la PREDITA (taronja,
discontínua) superposades, amb la IoU, la classe real i la probabilitat de
maligne que dona el model. La imatge es retalla al voltant de les dues caixes
perquè el nòdul es vegi bé (el nòdul ocupa de mitjana un 6 % de l'ecografia).

Coordenades: els models de main_train.py desen les caixes en fraccions de la
imatge QUADRADA (amb les franges negres del letterbox) i els d'Ultralytics, en
fraccions de la imatge ORIGINAL. Aquí es passen totes a píxels de l'original.

Executar (des de l'arrel del repo):
    python src/comparar_caixes.py --experiment outputs/experiments/<carpeta>
    python src/comparar_caixes.py --experiment outputs/experiments/<carpeta> --conjunt tn3k   # només el model escollit, al final
    python src/comparar_caixes.py --tots          # tots els experiments amb tot el dataset
Les figures es desen dins de la carpeta de cada experiment.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from configuracio import CONJUNTS_EXTERNS, RAIZ_REPO, carregar_config, carregar_extern
from metrics import COLORS_SERIES, TINTA, TINTA_SUAU
from transforms import llegir_imatge

COLOR_REAL, COLOR_PRED = COLORS_SERIES[2], COLORS_SERIES[1]       # verd, taronja
NOMS_CLASSE = {0: "benigne", 1: "maligne"}


def rutes_imatges(conjunt, cfg):
    """{nom de la imatge: ruta completa} del conjunt avaluat."""
    if conjunt in CONJUNTS_EXTERNS:
        extern = carregar_extern(conjunt)
        if extern is None:
            raise SystemExit(f"El conjunt {conjunt!r} no està preparat (python src/preparar_tn3k.py)")
        df, data_dir = extern
    else:
        df = pd.read_csv(RAIZ_REPO / cfg["split_csv"], dtype={"patient_id": str})
        data_dir = RAIZ_REPO / cfg["data_dir"]
    return {nom: data_dir / p for nom, p in zip(df["image"], df["path"])}


def a_pixels(caixa, ample, alt, letterbox):
    """Caixa [x0, y0, x1, y1] en fraccions -> píxels de la imatge original.

    letterbox=True: les fraccions són de la imatge quadrada que va veure el
    model. En píxels de l'original, aquell quadrat fa de costat el costat més
    llarg (L) i té franges negres de (L - ample) / 2 i (L - alt) / 2.
    """
    caixa = np.asarray(caixa, dtype=float)
    if not letterbox:
        return caixa * [ample, alt, ample, alt]
    costat = max(ample, alt)
    franja = np.array([(costat - ample) / 2, (costat - alt) / 2] * 2)
    return caixa * costat - franja


def es_letterbox(cfg):
    """Les caixes desades són de la imatge quadrada? (models de main_train.py amb letterbox)"""
    return cfg.get("model_name") != "ultralytics" and cfg.get("resize_mode", "letterbox") == "letterbox"


def triar_iou(pred, n=5):
    """Les n imatges amb més IoU i les n amb menys."""
    ordenat = pred.sort_values("iou", ascending=False)
    return ordenat.head(n), ordenat.tail(n).iloc[::-1]


def triar_classe(pred, n=5):
    """Les n imatges on el model encerta amb més seguretat i les n on s'equivoca
    amb més seguretat. Seguretat = probabilitat que dona a la classe REAL:
    p si la imatge és maligna, 1 - p si és benigna."""
    pred = pred.assign(seguretat=np.where(pred["label"] == 1, pred["prob_maligne"], 1 - pred["prob_maligne"]))
    ordenat = pred.sort_values("seguretat", ascending=False)
    return ordenat.head(n), ordenat.tail(n).iloc[::-1]


def dibuixar(ax, fila, ruta, letterbox, llindar):
    """Una imatge retallada amb les dues caixes i la seva informació."""
    import matplotlib.patches as patches
    imatge = llegir_imatge(ruta)
    alt, ample = imatge.shape[:2]
    real = a_pixels([fila[f"real_{c}"] for c in ("x0", "y0", "x1", "y1")], ample, alt, letterbox)
    predita = a_pixels([fila[f"pred_{c}"] for c in ("x0", "y0", "x1", "y1")], ample, alt, letterbox)
    # retall al voltant de les dues caixes, amb marge, i amb una mida mínima
    x0, y0 = min(real[0], predita[0]), min(real[1], predita[1])
    x1, y1 = max(real[2], predita[2]), max(real[3], predita[3])
    marge = max(x1 - x0, y1 - y0) * 0.6 + 20
    rx0, ry0 = int(max(0, x0 - marge)), int(max(0, y0 - marge))
    rx1, ry1 = int(min(ample, x1 + marge)), int(min(alt, y1 + marge))
    ax.imshow(imatge[ry0:ry1, rx0:rx1])
    for caixa, color, estil in ((real, COLOR_REAL, "-"), (predita, COLOR_PRED, "--")):
        ax.add_patch(patches.Rectangle((caixa[0] - rx0, caixa[1] - ry0), caixa[2] - caixa[0], caixa[3] - caixa[1],
                                       fill=False, edgecolor=color, linewidth=2.2, linestyle=estil))
    p = fila["prob_maligne"]
    decisio = "maligne" if p >= llindar else "benigne"
    encert = "encert" if decisio == NOMS_CLASSE[int(fila["label"])] else "error"
    ax.set_title(f"IoU {fila['iou']:.2f}\nreal: {NOMS_CLASSE[int(fila['label'])]} · P(maligne) {p:.0%}\n"
                 f"decisió: {decisio} ({encert})", fontsize=8.5, color=TINTA, loc="left")
    ax.text(0.01, 0.01, fila["image"], transform=ax.transAxes, fontsize=6, color="white", va="bottom")
    ax.set_xticks([]), ax.set_yticks([])


def figura(seleccio, titols, titol_general, rutes, letterbox, llindar, sortida):
    """Una figura de 2 files (millors / pitjors) x 5 imatges."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.lines as mlines
    import matplotlib.pyplot as plt
    fig, eixos = plt.subplots(2, 5, figsize=(17, 8.6))
    for fila_eixos, (grup, titol) in zip(eixos, zip(seleccio, titols)):
        fila_eixos[0].set_ylabel(titol, fontsize=11, color=TINTA)
        for ax, (_, fila) in zip(fila_eixos, grup.iterrows()):
            dibuixar(ax, fila, rutes[fila["image"]], letterbox, llindar)
            ax.set_ylabel(titol if ax is fila_eixos[0] else "", fontsize=11, color=TINTA)
    llegenda = [mlines.Line2D([], [], color=COLOR_REAL, linewidth=2.2, label="caixa original"),
                mlines.Line2D([], [], color=COLOR_PRED, linewidth=2.2, linestyle="--", label="caixa predita")]
    fig.legend(handles=llegenda, loc="upper right", fontsize=10, frameon=False)
    fig.suptitle(titol_general, x=0.01, ha="left", fontsize=13, color=TINTA)
    fig.text(0.01, 0.005, f"Llindar de decisió (triat a validació): {llindar:.3f}. "
             "Les imatges estan retallades al voltant de les caixes.", fontsize=8.5, color=TINTA_SUAU)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    fig.savefig(sortida, dpi=110, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def comparar(carpeta, conjunt="test", n=5):
    """Fa les dues figures d'un experiment. Retorna les rutes desades."""
    carpeta = Path(carpeta)
    fitxer = carpeta / f"prediccions_{conjunt}.csv"
    if not fitxer.exists():
        print(f"{carpeta.name}: no hi ha {fitxer.name} (cal avaluar-lo amb --datasets ... {conjunt})")
        return []
    cfg = carregar_config(carpeta / "config.yaml")
    pred = pd.read_csv(fitxer, dtype={"patient_id": str, "image": str})
    if "iou" not in pred:
        print(f"{carpeta.name}: el model no prediu caixes")
        return []
    import json
    llindar = json.loads((carpeta / "llindars.json").read_text(encoding="utf-8"))["imatge"]
    rutes, letterbox = rutes_imatges(conjunt, cfg), es_letterbox(cfg)
    model = cfg.get("backbone", "?") if cfg.get("model_name") in ("yolox", "ultralytics") else \
        str(cfg.get("backbone", "?")).replace("outputs/models/", "")
    nom_conjunt = {"test": "test de ThyroidXL", "val": "validació de ThyroidXL"}.get(conjunt, conjunt.upper())
    sortides = []
    for clau, triar, titols, titol in (
            ("iou", triar_iou, ("5 millors (IoU més alta)", "5 pitjors (IoU més baixa)"),
             f"{model} · {nom_conjunt} · localització: caixa original vs predita"),
            ("classe", triar_classe, ("5 encerts més segurs", "5 errors més segurs"),
             f"{model} · {nom_conjunt} · classificació: on encerta i on s'equivoca amb més seguretat")):
        sortida = carpeta / f"caixes_{clau}_{conjunt}.png"
        if clau == "classe" and llindar <= 0:
            # Llindar 0 = tot surt maligne: passa amb els YOLO d'Ultralytics avaluats abans de
            # corregir puntuacio_maligne(). La figura enganyaria; cal tornar a avaluar el model.
            print(f"{carpeta.name}: no es fa la figura de classes (llindar 0). Torna a avaluar-lo amb "
                  f"python src/entrenar_yolo.py --avaluar {carpeta} --datasets val test")
            continue
        figura(triar(pred, n), titols, titol, rutes, letterbox, llindar, sortida)
        sortides.append(sortida)
        print(f"{carpeta.name}: {sortida.name}")
    return sortides


def main():
    p = argparse.ArgumentParser(description="Compara la caixa predita amb l'original (5 millors i 5 pitjors)")
    p.add_argument("--experiment", nargs="+", help="carpetes d'experiments ja avaluats")
    p.add_argument("--tots", action="store_true", help="tots els experiments de outputs/experiments amb tot el dataset")
    p.add_argument("--conjunt", default="test", help="test | val | tn3k | tn3k_tot")
    args = p.parse_args()
    carpetes = [Path(e) for e in args.experiment or []]
    if args.tots:
        for c in sorted((RAIZ_REPO / "outputs" / "experiments").glob("*")):
            cfg_ruta = c / "config.yaml"
            if cfg_ruta.exists() and (yaml.safe_load(cfg_ruta.read_text(encoding="utf-8")) or {}).get("fraccio_dades", 1) == 1:
                carpetes.append(c)
    if not carpetes:
        raise SystemExit("Indica --experiment <carpeta> o --tots")
    for c in carpetes:
        comparar(c, args.conjunt)


if __name__ == "__main__":
    main()
