"""Prepara TN3K per a l'avaluació externa: el passa al mateix format que ThyroidXL.

TN3K és un dataset d'ecografia de tiroide d'un altre hospital i un altre
ecògraf. NO s'hi entrena mai: serveix per comprovar si els models entrenats
amb ThyroidXL funcionen amb imatges que no s'hi assemblen (validació externa).

Què té TN3K (repo públic de Hugging Face haifan-gong/TN3K, llicència MIT):
    trainval-image/, trainval-mask/   2.879 imatges i les seves màscares
    test-image/, test-mask/           614 imatges i les seves màscares
    label4trainval.csv, label4test.csv   "fitxer,etiqueta" sense capçalera; 0 benigne, 1 maligne
  * No té caixes: només màscares del nòdul (JPG). La caixa es calcula aquí a
    partir de la màscara (la regió més gran, si n'hi ha més d'una). Unes 260
    imatges (7 %) tenen una segona regió gran (probablement un segon nòdul):
    si el model hi posa la caixa, compta com a no trobat, i la localització a
    TN3K queda una mica per sota de la real.
  * No té identificador de pacient: cada imatge es tracta com un pacient a
    part, i per tant a TN3K només hi ha mètriques per imatge.

Què genera (tot dins de datasets/, que git ignora):
    datasets/TN3K_preparat/<conjunt>/images/<nom>.jpg   còpia de la imatge
    datasets/TN3K_preparat/<conjunt>/labels/<nom>.txt   caixa en format YOLO (classe = etiqueta)
    datasets/TN3K_preparat/split_tn3k.csv   una fila per imatge, amb les mateixes columnes que split.csv
Amb aquest format, el dataset, les transformacions, l'avaluació i Ultralytics
el llegeixen igual que ThyroidXL.

Conjunts: "tn3k" = el test oficial de TN3K (614 imatges, el que fa servir la
literatura). "tn3k_tot" = trainval + test (3.493 imatges): com que no s'hi
entrena, tot el dataset pot servir d'avaluació externa, amb més precisió.

Executar (des de l'arrel del repo, una sola vegada):
    hf download haifan-gong/TN3K --repo-type dataset --local-dir datasets/TN3K --exclude "*.rar"
    python src/preparar_tn3k.py
"""

import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

CARPETA = Path(__file__).resolve().parent                  # <repo>/src
RAIZ_REPO = CARPETA.parent                                 # <repo>
ORIGEN = RAIZ_REPO / "datasets" / "TN3K"
DESTI = RAIZ_REPO / "datasets" / "TN3K_preparat"
SPLIT_TN3K = DESTI / "split_tn3k.csv"           # amb les dades preparades (no es puja a git)

PARTS = {"test": ("test-image", "test-mask", "label4test.csv"),
         "trainval": ("trainval-image", "trainval-mask", "label4trainval.csv")}


def llegir_gris(ruta):
    """Llegeix una imatge en escala de grisos (també amb rutes amb accents, a Windows)."""
    dades = np.fromfile(str(ruta), dtype=np.uint8)
    return cv2.imdecode(dades, cv2.IMREAD_GRAYSCALE)


def caixa_de_mascara(mascara):
    """Caixa [x0, y0, x1, y1] (píxels) de la regió blanca més gran de la màscara,
    o None si la màscara és buida. Les màscares són JPG: la compressió deixa
    grisos a les vores, per això es binaritza a partir de 127."""
    binaria = (mascara > 127).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(binaria, connectivity=8)
    if n <= 1:
        return None, 0
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))       # la regió més gran (la 0 és el fons)
    x, y, w, h = stats[k, :4]
    return [int(x), int(y), int(x + w), int(y + h)], n - 1


def preparar(origen=ORIGEN, desti=DESTI, sortida_csv=SPLIT_TN3K):
    files, avisos = [], {"sense_mascara": [], "mascara_buida": [], "diverses_regions": 0}
    for part, (dir_img, dir_mask, csv) in PARTS.items():
        etiquetes = pd.read_csv(origen / csv, header=None, names=["image", "label"], dtype={"image": str})
        etiquetes["label"] = etiquetes["label"].astype(int)
        (desti / part / "images").mkdir(parents=True, exist_ok=True)
        (desti / part / "labels").mkdir(parents=True, exist_ok=True)
        for nom, etiqueta in zip(etiquetes["image"], etiquetes["label"]):
            img, msk = origen / dir_img / nom, origen / dir_mask / nom
            if not img.exists() or not msk.exists():
                avisos["sense_mascara"].append(f"{part}/{nom}")
                continue
            mascara = llegir_gris(msk)
            caixa, regions = caixa_de_mascara(mascara)
            if caixa is None:
                avisos["mascara_buida"].append(f"{part}/{nom}")
                continue
            avisos["diverses_regions"] += regions > 1
            alt, ample = mascara.shape
            x0, y0, x1, y1 = caixa
            # format YOLO: classe, centre x, centre y, amplada, alçada (fraccions de la imatge)
            linia = f"{etiqueta} {(x0 + x1) / 2 / ample:.6f} {(y0 + y1) / 2 / alt:.6f} {(x1 - x0) / ample:.6f} {(y1 - y0) / alt:.6f}\n"
            (desti / part / "labels" / (Path(nom).stem + ".txt")).write_text(linia, encoding="utf-8")
            shutil.copy2(img, desti / part / "images" / nom)
            files.append({"image": f"{part}_{nom}", "path": f"{part}/images/{nom}",
                          "patient_id": f"tn3k_{part}_{Path(nom).stem}",   # sense pacients: una imatge = un pacient
                          "label": int(etiqueta), "split": part, "duplicate": 0, "official_split": part})
    df = pd.DataFrame(files)
    df.to_csv(sortida_csv, index=False)
    print(f"TN3K preparat a {desti.relative_to(RAIZ_REPO)} (llista d'imatges: {sortida_csv.name})")
    for part, d in df.groupby("split"):
        print(f"  {part:9s}: {len(d):5d} imatges ({d['label'].mean():.0%} malignes)")
    print(f"  màscares amb més d'una regió (s'ha fet servir la més gran): {avisos['diverses_regions']}")
    for clau in ("sense_mascara", "mascara_buida"):
        if avisos[clau]:
            print(f"  descartades ({clau}): {len(avisos[clau])}, p. ex. {avisos[clau][:3]}")
    return df


def main():
    p = argparse.ArgumentParser(description="Prepara TN3K per a l'avaluació externa")
    p.add_argument("--origen", default=str(ORIGEN), help="carpeta on s'ha baixat TN3K")
    args = p.parse_args()
    origen = Path(args.origen)
    if not (origen / "label4test.csv").exists():
        raise SystemExit(f"No trobo TN3K a {origen}. Baixa'l primer:\n"
                         f"  hf download haifan-gong/TN3K --repo-type dataset --local-dir datasets/TN3K --exclude \"*.rar\"")
    preparar(origen)


if __name__ == "__main__":
    main()
