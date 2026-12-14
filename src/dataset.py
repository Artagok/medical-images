"""Dades: Dataset i DataLoaders de PyTorch per a ThyroidXL.

Com encaixa amb la resta de peces:

    split.csv  --load_split()-->  df_train, df_val, df_test
    get_transforms(img_size, augment_level, amb_caixes=...)  -->  (train_tf, val_tf)     (transforms.py)
    get_dataloaders(df_train, df_val, batch_size, (train_tf, val_tf), ...)  -->  train_loader, val_loader
    train_loader  -->  train_model(...)                                                   (train.py)

Què retorna cada lot (format complet, el que fa servir train.py):

    imatges, objectiu = next(iter(loader))
    imatges              tensor [N, 3, img_size, img_size]
    objectiu["label"]    tensor [N] de 0/1 (benigne / maligne)
    objectiu["index"]    tensor [N]: fila del DataFrame de cada imatge. Amb això es
                         recupera el pacient i el nom de la imatge: df.iloc[index]
    objectiu["box"]      tensor [N, 4] = [x0, y0, x1, y1] en FRACCIONS de la imatge
                         (0 a 1). Només si amb_caixes=True (classificació + detecció).

Per comprovar que tot funciona (des de l'arrel del repo):
    python src/dataset.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from transforms import llegir_caixes_yolo, llegir_imatge

CARPETA = Path(__file__).resolve().parent                  # <repo>/src
RAIZ_REPO = CARPETA.parent                                 # <repo>
DATA_DIR = RAIZ_REPO / "datasets" / "ThyroidXL"            # valor per defecte de "data_dir"
SPLIT_CSV = CARPETA / "split.csv"                          # valor per defecte de "split_csv"


def load_split(csv=SPLIT_CSV, treure_duplicades=True):
    """Llegeix split.csv i retorna tres DataFrames: (df_train, df_val, df_test).

    Cada fila és una imatge amb les columnes: image, path (relativa a
    data_dir), patient_id, label (0 benigne / 1 maligne), split, duplicate.
    Per defecte treiem les imatges duplicades (duplicate == 1).
    """
    # dtype=str per a patient_id: si no, "00000058" es llegiria com el número 58
    df = pd.read_csv(csv, dtype={"patient_id": str})
    if treure_duplicades:
        df = df[df["duplicate"] == 0]
    # reset_index perquè cada DataFrame tingui índexs 0, 1, 2... (ho necessita __getitem__)
    return tuple(df[df["split"] == nom].reset_index(drop=True) for nom in ("train", "val", "test"))


def mostra_per_pacients(df, fraccio=1.0, seed=42, minim_per_classe=4):
    """Es queda amb una FRACCIÓ dels pacients (camp `fraccio_dades` del config).

    Serveix per a les proves per fases: primer una mostra molt petita amb CPU,
    després una de més gran amb una GPU petita, i al final tot el dataset.

    Per què es trien PACIENTS i no imatges: totes les imatges d'un pacient
    s'han de quedar juntes (si no, l'avaluació per pacient no tindria sentit).
    Per què per separat benignes i malignes: perquè la mostra conservi la
    proporció de malignes. Amb una mostra a l'atzar petita, validació podria
    quedar sense cap maligne i no es podria calcular ni la sensibilitat ni l'AUC.
    minim_per_classe: com a mínim aquests pacients de cada classe.
    """
    if fraccio >= 1.0:
        return df
    if fraccio <= 0:
        raise ValueError(f"fraccio_dades ha de ser > 0 (rebo {fraccio})")
    rng = np.random.default_rng(seed)
    classe_pacient = df.groupby("patient_id")["label"].max()        # un pacient és maligne si ho és alguna imatge
    triats = []
    for classe in (0, 1):
        pacients = np.sort(classe_pacient.index[classe_pacient == classe].to_numpy())
        n = min(len(pacients), max(minim_per_classe, int(round(len(pacients) * fraccio))))
        triats.extend(rng.choice(pacients, size=n, replace=False))
    return df[df["patient_id"].isin(triats)].reset_index(drop=True)


def ruta_etiqueta(ruta_imatge):
    """Fitxer .txt (format YOLO) amb la caixa del nòdul d'una imatge:
    .../train/images/X.png -> .../train/labels/X.txt"""
    ruta_imatge = Path(ruta_imatge)
    return ruta_imatge.parent.parent / "labels" / (ruta_imatge.stem + ".txt")


class ThyroidDataset(Dataset):
    """Dataset de PyTorch: donat un índex, retorna la imatge transformada i el seu objectiu.

    PyTorch només necessita dos mètodes:
      * __len__: quantes imatges hi ha.
      * __getitem__(i): la imatge i-èsima, ja preparada per al model.
    El DataLoader crida __getitem__ moltes vegades i ajunta els resultats en lots ("batches").

    amb_caixes: True per a classificació + detecció. Llegeix la caixa del nòdul
        i la transforma EXACTAMENT igual que la imatge (el `transform` ha de
        venir de get_transforms(..., amb_caixes=True)).
    format_complet: True -> retorna (imatge, diccionari) amb label, index i box.
        False -> retorna (imatge, etiqueta), el format senzill d'abans (el fan
        servir els scripts d'exploració).
    transform_reserva: la transformació SENSE augmentació (val_tf). Només es fa
        servir si, després d'augmentar, la caixa ha quedat fora de la imatge
        (amb els moviments suaus que fem no hauria de passar, però així el lot
        sempre té una caixa vàlida per imatge).
    """

    def __init__(self, df, transform, data_dir=DATA_DIR, amb_caixes=False, format_complet=False,
                 transform_reserva=None):
        self.rutes = [Path(data_dir) / p for p in df["path"]]   # ruta completa de cada imatge
        self.etiquetes = df["label"].astype(int).tolist()        # 0 o 1
        self.transform = transform
        self.amb_caixes = amb_caixes
        self.format_complet = format_complet or amb_caixes       # les caixes només caben al format complet
        self.transform_reserva = transform_reserva

    def __len__(self):
        return len(self.rutes)

    def _imatge_i_caixa(self, i):
        """Imatge transformada [3, S, S] i caixa [x0, y0, x1, y1] en fraccions 0-1."""
        imatge = llegir_imatge(self.rutes[i])                    # NumPy [H, W, 3] uint8 (RGB)
        alt, ample = imatge.shape[:2]
        caixes, classes = llegir_caixes_yolo(ruta_etiqueta(self.rutes[i]), ample, alt)   # píxels
        # Prova la transformació amb augmentació; si la caixa s'ha perdut, la de reserva
        for transform in (self.transform, self.transform_reserva):
            if transform is None:
                continue
            sortida = transform(image=imatge, bboxes=caixes, labels=classes)
            if len(sortida["bboxes"]) > 0:
                tensor = sortida["image"]
                mida = tensor.shape[-1]                          # imatge quadrada de img_size
                caixa = torch.tensor(sortida["bboxes"][0], dtype=torch.float32) / mida
                return tensor, caixa.clamp(0, 1)
        raise RuntimeError(f"la caixa de {self.rutes[i].name} ha quedat fora de la imatge en transformar-la")

    def __getitem__(self, i):
        # torch.long és el tipus que esperen les pèrdues de losses.py (etiquetes 0/1)
        etiqueta = torch.tensor(self.etiquetes[i], dtype=torch.long)
        if self.amb_caixes:
            tensor, caixa = self._imatge_i_caixa(i)
            return tensor, {"label": etiqueta, "index": torch.tensor(i), "box": caixa}
        tensor = self.transform(image=llegir_imatge(self.rutes[i]))["image"]
        if self.format_complet:
            return tensor, {"label": etiqueta, "index": torch.tensor(i)}
        return tensor, etiqueta


def get_loader(df, batch_size, transform, data_dir=DATA_DIR, num_workers=0, amb_caixes=False,
               format_complet=False, barrejar=False, transform_reserva=None):
    """Un DataLoader per a un conjunt qualsevol (train, val, test...).

    barrejar=True només per a TRAIN: canvia l'ordre a cada època perquè el
    model no aprengui l'ordre de les imatges. Per avaluar, False: així les
    prediccions surten en el mateix ordre que el DataFrame.
    num_workers: processos que llegeixen imatges en paral·lel. A Windows, 0 és
    el més segur; amb GPU a Linux, 4 o 8 acceleren molt la càrrega.
    """
    dataset = ThyroidDataset(df, transform, data_dir, amb_caixes, format_complet, transform_reserva)
    return DataLoader(dataset, batch_size=batch_size, shuffle=barrejar, num_workers=num_workers)


def get_dataloaders(df_train, df_val, batch_size, transforms, data_dir=DATA_DIR, num_workers=0,
                    amb_caixes=False, format_complet=False):
    """Retorna (train_loader, val_loader), tal com es va acordar.

    transforms = (train_tf, val_tf), la sortida de get_transforms():
      * train fa servir train_tf (amb augmentació) i barreja l'ordre a cada època.
      * val fa servir val_tf (SENSE augmentació) i no barreja. Validació sense
        augmentar és el conjunt estàndard per comparar models: mesura com es
        comporta cadascun amb imatges "reals", s'hagi entrenat com s'hagi entrenat.
    """
    train_tf, val_tf = transforms
    train_loader = get_loader(df_train, batch_size, train_tf, data_dir, num_workers, amb_caixes,
                              format_complet, barrejar=True, transform_reserva=val_tf)
    val_loader = get_loader(df_val, batch_size, val_tf, data_dir, num_workers, amb_caixes, format_complet)
    return train_loader, val_loader


if __name__ == "__main__":
    # Comprovació ràpida: llegeix el split, crea els loaders i treu un lot de cada.
    import time
    from transforms import get_transforms

    df_train, df_val, df_test = load_split()
    print(f"Imatges -> train {len(df_train)}, val {len(df_val)}, test {len(df_test)}")
    petit = mostra_per_pacients(df_train, 0.02)
    print(f"Mostra del 2 % dels pacients: {len(petit)} imatges de {petit['patient_id'].nunique()} pacients, "
          f"{petit['label'].mean():.0%} malignes (al total: {df_train['label'].mean():.0%})")

    train_loader, val_loader = get_dataloaders(df_train, df_val, batch_size=8, amb_caixes=True,
                                               transforms=get_transforms(224, "basic", amb_caixes=True))
    for nom, loader in (("train", train_loader), ("val", val_loader)):
        inici = time.time()
        imatges, objectiu = next(iter(loader))
        print(f"{nom:5s}: {len(loader)} lots | imatges {tuple(imatges.shape)} | etiquetes {objectiu['label'].tolist()} "
              f"| caixa 0: {[round(v, 2) for v in objectiu['box'][0].tolist()]} | {time.time() - inici:.1f} s per lot")
        assert objectiu["box"].shape == (len(imatges), 4) and 0 <= objectiu["box"].min() and objectiu["box"].max() <= 1
    print("OK: el dataset retorna lots amb imatge, etiqueta, índex i caixa.")
