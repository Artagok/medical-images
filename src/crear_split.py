"""Fase 1 (dades): crea el fitxer split.csv amb la partició train / val / test.

Què fa, pas a pas:
  1. Recorre les imatges de ThyroidXL (carpetes train/ i test/ oficials).
  2. Per a cada imatge llegeix l'etiqueta del seu .txt de labels/ (format YOLO:
     el primer número de la línia és la classe, 0 = benigne, 1 = maligne).
  3. Treu l'identificador del pacient del nom del fitxer:
        00000058_2201CE11_0.png  ->  pacient 00000058
  4. Marca les imatges duplicades (llista de src/duplicades_thyroidxl.csv)
     perquè no comptin dues vegades.
  5. Divideix el train oficial en train i val PER PACIENT (mai per imatge),
     estratificant per classe i amb una llavor fixa (reproduïble).
  6. El test oficial de ThyroidXL queda com a test (no el toquem).
  7. Desa-ho tot a src/split.csv i comprova que cap pacient surt a dos llocs.

Per què per pacient: un pacient té de mitjana ~3 imatges del MATEIX nòdul. Si
una anés a train i una altra a val, el model "reconeixeria" el nòdul i la
mètrica de validació seria massa optimista (fuita de dades, "leakage").

Executar (des de l'arrel del repo, amb l'entorn medical-images):
    python src/crear_split.py
    python src/crear_split.py --val-frac 0.2 --seed 7
"""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

CARPETA = Path(__file__).resolve().parent                  # <repo>/src
RAIZ_REPO = CARPETA.parent                                 # <repo>
DATA_DIR = RAIZ_REPO / "datasets" / "ThyroidXL"            # el "data_dir" del config.yaml
DUPLICADES = CARPETA / "duplicades_thyroidxl.csv"          # parelles d'imatges idèntiques
SORTIDA = CARPETA / "split.csv"


def llegir_etiqueta(ruta_txt):
    """Retorna la classe (0 o 1) del fitxer YOLO. Totes les imatges de
    ThyroidXL tenen exactament una caixa, així que n'hi ha prou amb la 1a línia."""
    primera_linia = ruta_txt.read_text().split()
    return int(primera_linia[0])


def inventari(data_dir):
    """Una fila per imatge: nom, ruta relativa, pacient, etiqueta i carpeta oficial."""
    files = []
    for carpeta_oficial in ("train", "test"):
        for ruta in sorted((data_dir / carpeta_oficial / "images").glob("*.png")):
            files.append({
                "image": ruta.name,
                # ruta relativa a data_dir, amb "/" perquè funcioni a Windows, Mac i Linux
                "path": f"{carpeta_oficial}/images/{ruta.name}",
                "patient_id": ruta.name.split("_")[0],
                "label": llegir_etiqueta(data_dir / carpeta_oficial / "labels" / f"{ruta.stem}.txt"),
                "official_split": carpeta_oficial,
            })
    return pd.DataFrame(files)


def marcar_duplicades(df):
    """Afegeix la columna `duplicate` (1 = és la còpia que descartem).
    De cada parella d'imatges idèntiques en guardem una i descartem l'altra."""
    df["duplicate"] = 0
    if DUPLICADES.exists():
        descartades = set(pd.read_csv(DUPLICADES)["es_descarta"] + ".png")
        df.loc[df["image"].isin(descartades), "duplicate"] = 1
    else:
        print(f"AVÍS: no trobo {DUPLICADES.name}; no es marca cap duplicada")
    return df


def dividir_per_pacient(df, val_frac, seed):
    """Reparteix els PACIENTS del train oficial entre train i val.

    1. Fem una taula amb un pacient per fila i la seva etiqueta (tots els
       pacients tenen una sola classe, ho comprovem).
    2. train_test_split d'sklearn tria a l'atzar quins pacients van a val;
       `stratify` fa que la proporció benigne/maligne sigui la mateixa a
       train i a val; `random_state` (la llavor) fa que surti sempre igual.
    3. Cada imatge hereta el split del seu pacient.
    """
    oficial_train = df[df["official_split"] == "train"]
    pacients = oficial_train.groupby("patient_id")["label"].agg(["min", "max"])
    assert (pacients["min"] == pacients["max"]).all(), "hi ha pacients amb imatges de classes diferents"

    _, pacients_val = train_test_split(
        pacients.index, test_size=val_frac, stratify=pacients["max"], random_state=seed)

    df["split"] = "test"                                         # el test oficial es queda com a test
    es_train_oficial = df["official_split"] == "train"
    df.loc[es_train_oficial, "split"] = "train"
    df.loc[es_train_oficial & df["patient_id"].isin(set(pacients_val)), "split"] = "val"
    return df


def comprovar(df):
    """Comprovacions que han de passar sí o sí, i un resum per pantalla."""
    # 1) Cap pacient a dos splits diferents (el més important)
    splits_per_pacient = df.groupby("patient_id")["split"].nunique()
    assert (splits_per_pacient == 1).all(), "FUITA: hi ha pacients a més d'un split"
    # 2) Cap imatge repetida
    assert df["image"].is_unique

    usades = df[df["duplicate"] == 0]
    print(f"\nImatges totals: {len(df)}  (duplicades descartades: {df['duplicate'].sum()})")
    print(f"{'split':6s} {'pacients':>9s} {'imatges':>8s} {'benignes':>9s} {'malignes':>9s} {'% malignes':>11s}")
    for nom in ("train", "val", "test"):
        part = usades[usades["split"] == nom]
        n_mal = int(part["label"].sum())
        print(f"{nom:6s} {part['patient_id'].nunique():9d} {len(part):8d} {len(part) - n_mal:9d} "
              f"{n_mal:9d} {100 * n_mal / len(part):10.1f}%")
    print("\nOK: cap pacient apareix a més d'un split.")


def main():
    p = argparse.ArgumentParser(description="Crea src/split.csv (train/val/test per pacient)")
    p.add_argument("--val-frac", type=float, default=0.15, help="fracció de PACIENTS del train oficial que van a val")
    p.add_argument("--seed", type=int, default=42, help="llavor: amb la mateixa llavor, el mateix split")
    args = p.parse_args()

    df = inventari(DATA_DIR)
    df = marcar_duplicades(df)
    df = dividir_per_pacient(df, args.val_frac, args.seed)
    comprovar(df)

    columnes = ["image", "path", "patient_id", "label", "split", "duplicate", "official_split"]
    df[columnes].to_csv(SORTIDA, index=False)
    print(f"Desat a {SORTIDA.relative_to(RAIZ_REPO)}  (val_frac={args.val_frac}, seed={args.seed})")


if __name__ == "__main__":
    main()
