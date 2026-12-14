"""YOLO d'Ultralytics: entrena amb EL SEU entrenador i avalua amb LES NOSTRES mètriques.

Per què va a part de main_train.py: Ultralytics no és només una xarxa, és un
entorn sencer que porta el seu bucle d'entrenament, la seva augmentació
(mosaic, canvis de color...), la seva pèrdua i el seu optimitzador. Ficar-lo
dins del nostre bucle voldria dir reescriure'n les parts internes. Per això:

    1. ENTRENAMENT: el fa Ultralytics, amb les nostres imatges i el nostre
       repartiment train / val / test (el mateix split.csv i la mateixa mostra).
    2. AVALUACIÓ: es prediu validació i test SENSE augmentació i els resultats
       passen per avaluar_model.py, com els de qualsevol altre model: mateix
       llindar triat a validació, mateixes mètriques, mateixos JSON i figures.

Què es fa servir del nostre config.yaml: les dades (data_dir, split_csv,
fraccio_dades), img_size, batch_size, epochs, patience, seed, device,
num_workers i tot el bloc d'avaluació. NO es fan servir: transformacions,
pèrdua, optimitzador ni scheduler (són els d'Ultralytics).

Compte en comparar: aquest model s'ha entrenat amb una altra augmentació i
una altra pèrdua que els de main_train.py. La comparació és vàlida perquè
tots s'avaluen igual, sobre les mateixes imatges sense augmentar.

Llicència: Ultralytics és AGPL-3.0 (qui redistribueix codi que l'incorpora ha
de publicar-lo amb la mateixa llicència). Per això es manté en aquest script separat.

Executar (des de l'arrel del repo):
    pip install ultralytics
    python src/entrenar_yolo.py --config src/configs/config.yaml --pesos yolo11s.pt
    python src/entrenar_yolo.py --config src/configs/config_local.yaml --pesos yolo11n.pt   # prova amb CPU

Què deixa a la carpeta de l'experiment: el mateix que main_train.py
(history.json, llindars.json, resultats_<conjunt>.json, prediccions_<conjunt>.csv,
figures) i, a més, la carpeta `ultralytics/` amb tot el que desa el seu entrenador.
"""

import argparse
import csv
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

from avaluar_model import desar_avaluacio
from configuracio import (CARPETA, CONJUNTS_EXTERNS, RAIZ_REPO, carregar_config, carregar_extern, desar_json,
                          fixar_llavor, triar_device, validar_config)
from dataset import load_split, mostra_per_pacients, ruta_etiqueta


def preparar_dades_yolo(cfg, carpeta):
    """Escriu les llistes d'imatges i el data.yaml que demana Ultralytics.

    Ultralytics troba l'etiqueta de cada imatge canviant "images" per "labels"
    a la ruta, que és com ja està organitzat ThyroidXL, i les etiquetes ja són
    en el seu format (classe, centre, amplada, alçada). No cal copiar res.
    Retorna (ruta del data.yaml, {"train": df, "val": df, "test": df}).
    """
    dfs = load_split(RAIZ_REPO / cfg["split_csv"], cfg["treure_duplicades"])
    dfs = {nom: mostra_per_pacients(df, cfg["fraccio_dades"], cfg["seed"])
           for nom, df in zip(("train", "val", "test"), dfs)}
    data_dir = (RAIZ_REPO / cfg["data_dir"]).resolve()
    for nom, df in dfs.items():
        rutes = [str(data_dir / p).replace("\\", "/") for p in df["path"]]
        (carpeta / f"{nom}.txt").write_text("\n".join(rutes) + "\n", encoding="utf-8")
    dades = {"path": str(carpeta.resolve()).replace("\\", "/"), "train": "train.txt", "val": "val.txt",
             "test": "test.txt", "names": {0: "benigne", 1: "maligne"}}
    ruta_yaml = carpeta / "data.yaml"
    ruta_yaml.write_text(yaml.safe_dump(dades, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return ruta_yaml, dfs


def historial_d_ultralytics(ruta_csv):
    """Passa el results.csv d'Ultralytics al format del nostre history.json,
    perquè les corbes surtin amb les mateixes figures que la resta de models.

        box_loss -> loss_caixa      cls_loss -> loss_classe
        dfl_loss -> loss_dfl (una segona pèrdua de caixa, pròpia d'aquests YOLO)
        loss = la suma de les tres
    """
    history = {"epoch": []}
    noms = {"box_loss": "loss_caixa", "cls_loss": "loss_classe", "dfl_loss": "loss_dfl"}
    with open(ruta_csv, encoding="utf-8") as f:
        for fila in csv.DictReader(f):
            fila = {clau.strip(): valor for clau, valor in fila.items()}       # versions antigues hi posen espais
            history["epoch"].append(int(float(fila["epoch"])))
            for part in ("train", "val"):
                total = 0.0
                for seu, nostre in noms.items():
                    valor = float(fila.get(f"{part}/{seu}", "nan"))
                    history.setdefault(f"{part}_{nostre}", []).append(valor)
                    total += valor
                history.setdefault(f"{part}_loss", []).append(total)
    return history


CONF_MINIMA = 0.001        # confiança mínima de les caixes que es demanen a Ultralytics


def puntuacio_maligne(conf, classe, conf_minima=CONF_MINIMA):
    """Puntuació de maligne d'UNA imatge (0 a 1) a partir de les caixes d'Ultralytics.

    El problema que resol: després del NMS, Ultralytics dona a cada caixa UNA
    sola classe. Si el model veu el nòdul però el classifica com a benigne, la
    imatge no té cap caixa "maligne". Abans se li posava 0, i moltes imatges
    quedaven empatades a 0; si entre elles hi havia més d'un 10 % dels malignes
    de validació, per arribar a sensibilitat 0,90 el llindar havia de baixar a 0 i
    TOT sortia maligne (va passar amb un YOLO11m entrenat a 384 px).

    Ara es compara l'evidència de les dues classes:
        m = confiança de la millor caixa "maligne"
        b = confiança de la millor caixa "benigne"
        puntuació = m / (m + b)
    Si una de les dues classes no té cap caixa, la seva confiança és, com a
    molt, la mínima que es demana (conf_minima): es fa servir la meitat
    d'aquest valor. Així:
      * un nòdul clarament benigne (b = 0.9, sense maligne) -> ~0.0006
      * un nòdul dubtós (b = 0.1, sense maligne)            -> ~0.005
      * maligne 0.6 i benigne 0.3                           -> 0.67
    Totes les imatges queden ordenades (sense empats a 0), que és el que
    necessiten l'AUC i el llindar. Sense cap caixa -> 0.5 (no se sap res).
    """
    conf, classe = np.asarray(conf, dtype=float), np.asarray(classe)
    if len(conf) == 0:
        return 0.5
    absent = conf_minima / 2
    m = conf[classe == 1].max() if (classe == 1).any() else absent
    b = conf[classe == 0].max() if (classe == 0).any() else absent
    return float(m / (m + b))


def predir_yolo(model, df, cfg, device, data_dir=None):
    """Prediu totes les imatges d'un conjunt i ho resumeix en UNA predicció per
    imatge, com es fa amb YOLOX:
      * prob_maligne = puntuacio_maligne(): l'evidència de maligne comparada amb
        la de benigne (vegeu la funció)
      * caixa        = la caixa amb més confiança, de qualsevol classe
    conf=0.001: es demanen també les caixes poc segures; si no, moltes imatges
    quedarien amb probabilitat 0 i no es podria triar bé el llindar.
    Les caixes van en fraccions de la imatge ORIGINAL, tant la predita com la real.
    """
    data_dir = data_dir or RAIZ_REPO / cfg["data_dir"]
    rutes = [data_dir / p for p in df["path"]]
    p, caixes_pred, caixes_reals = [], [], []
    mida_lot = cfg["batch_size"]
    for inici in range(0, len(rutes), mida_lot):
        lot = rutes[inici:inici + mida_lot]
        resultats = model.predict([str(r) for r in lot], imgsz=cfg["img_size"], conf=CONF_MINIMA, device=str(device),
                                  augment=cfg["tta"], verbose=False)
        for ruta, r in zip(lot, resultats):
            conf, classe = r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()
            xyxy = r.boxes.xyxyn.cpu().numpy()
            p.append(puntuacio_maligne(conf, classe))
            caixes_pred.append(xyxy[conf.argmax()] if len(conf) else np.zeros(4))
            # caixa real, del .txt: (classe, cx, cy, w, h) en fraccions -> [x0, y0, x1, y1]
            _, cx, cy, w, h = map(float, ruta_etiqueta(ruta).read_text().split()[:5])
            caixes_reals.append([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
    return {"y": df["label"].to_numpy().astype(int), "p": np.array(p), "index": np.arange(len(df)),
            "caixes_pred": np.array(caixes_pred, dtype=np.float32), "caixes_reals": np.array(caixes_reals, dtype=np.float32),
            "pacients": df["patient_id"].to_numpy(), "imatges": df["image"].to_numpy()}


def main():
    p = argparse.ArgumentParser(description="Entrena YOLO (Ultralytics) i l'avalua amb les nostres mètriques")
    p.add_argument("--config", default=str(CARPETA / "configs" / "config.yaml"))
    p.add_argument("--pesos", default="yolo11s.pt",
                   help="model d'Ultralytics: yolo11n.pt, yolo11s.pt, yolo11m.pt... o la ruta d'un .pt ja baixat")
    p.add_argument("--epochs", type=int, help="sobreescriu `epochs` del config")
    p.add_argument("--fraccio-dades", type=float, help="sobreescriu `fraccio_dades` del config")
    p.add_argument("--avaluar", help="NO entrena: torna a avaluar aquesta carpeta d'experiment ja entrenat")
    p.add_argument("--datasets", nargs="+", help="amb --avaluar: conjunts a avaluar (p. ex. val test tn3k)")
    args = p.parse_args()
    if args.avaluar:
        tornar_a_avaluar(args.avaluar, args.datasets)
        return

    try:
        from ultralytics import YOLO
    except ImportError as e:
        raise SystemExit("Cal instal·lar Ultralytics: pip install ultralytics") from e

    cfg = carregar_config(args.config)
    for camp, valor in (("epochs", args.epochs), ("fraccio_dades", args.fraccio_dades)):
        if valor is not None:
            cfg[camp] = valor
    # camps que no decideix el nostre codi: es marquen perquè el config desat no enganyi
    cfg.update(tasca="deteccio", model_name="ultralytics", backbone=Path(args.pesos).stem, normalization="none")
    cfg["nom_experiment"] = cfg["nom_experiment"] or Path(args.pesos).stem
    validar_config({**cfg, "model_name": "yolox"})         # comprova, abans d'entrenar, que no falta cap camp
    # Si només es dona el nom del model (yolo11s.pt), els pesos es baixen a
    # <repo>/outputs/models/ultralytics/ (no es puja a git) i no a la carpeta des d'on s'executa.
    pesos = Path(args.pesos)
    if pesos.parent == Path("."):
        pesos = RAIZ_REPO / "outputs" / "models" / "ultralytics" / pesos.name
        pesos.parent.mkdir(parents=True, exist_ok=True)
    fixar_llavor(cfg["seed"])
    device = triar_device(cfg["device"])

    nom = cfg["nom_experiment"]
    if Path(args.pesos).stem not in nom:                   # evita noms com "yolo11m_yolo11m"
        nom = f"{nom}_{Path(args.pesos).stem}"
    carpeta = RAIZ_REPO / cfg["output_dir"] / f"{datetime.now():%Y%m%d-%H%M%S}_{nom}"
    carpeta.mkdir(parents=True, exist_ok=True)
    (carpeta / "config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    ruta_yaml, dfs = preparar_dades_yolo(cfg, carpeta)
    print(f"Experiment: {carpeta.relative_to(RAIZ_REPO)} | model: {pesos.name} | device: {device}")
    for nom, df in dfs.items():
        print(f"  {nom:5s}: {len(df):5d} imatges de {df['patient_id'].nunique():4d} pacients ({df['label'].mean():.0%} malignes)")

    # 1. Entrenament, amb l'entrenador d'Ultralytics
    model = YOLO(str(pesos))
    '''
    CODI ORIGINAL (ES MODIFICA PER PROPOSTA DE SONIA 4/12/26):
    model.train(data=str(ruta_yaml), epochs=cfg["epochs"], imgsz=cfg["img_size"], batch=cfg["batch_size"],
                patience=cfg["patience"], seed=cfg["seed"], device=str(device), workers=cfg["num_workers"],
                project=str(carpeta), name="ultralytics", exist_ok=True, plots=False, verbose=False)
    '''
    model.train(data=str(ruta_yaml), epochs=cfg["epochs"], imgsz=cfg["img_size"], batch=cfg["batch_size"],
            patience=cfg["patience"], seed=cfg["seed"], device=str(device), workers=cfg["num_workers"],
            project=str(carpeta), name="ultralytics", exist_ok=True, plots=False, verbose=False,
            mosaic=cfg.get("mosaic", 1.0))
    sortida = carpeta / "ultralytics"
    if (sortida / "results.csv").exists():
        desar_json(carpeta / "history.json", historial_d_ultralytics(sortida / "results.csv"))

    # 2. Avaluació amb el MILLOR model, sense augmentació i amb les nostres mètriques
    avaluar_yolo(YOLO(str(sortida / "weights" / "best.pt")), cfg, dfs, device, carpeta)
    print(f"\nFet. Resultats a {carpeta.relative_to(RAIZ_REPO)}")


def avaluar_yolo(model, cfg, dfs, device, carpeta):
    """Prediu val i els conjunts de `datasets_avaluacio` (inclosos els externs,
    com TN3K, si s'han preparat) i els passa per avaluar_model.desar_avaluacio."""
    fonts = {nom: (df, None) for nom, df in dfs.items()}
    noms = []
    for nom in dict.fromkeys(["val"] + list(cfg["datasets_avaluacio"])):
        if nom in CONJUNTS_EXTERNS and nom not in fonts:
            extern = carregar_extern(nom)
            if extern is None:
                print(f"Avís: el conjunt extern {nom!r} no s'ha preparat (python src/preparar_tn3k.py); se salta")
                continue
            fonts[nom] = extern
        noms.append(nom)
    cfg = {**cfg, "datasets_avaluacio": [n for n in cfg["datasets_avaluacio"] if n in noms]}
    prediccions = {nom: predir_yolo(model, fonts[nom][0], cfg, device, fonts[nom][1]) for nom in noms}
    return desar_avaluacio(carpeta, cfg, prediccions)


def tornar_a_avaluar(carpeta, datasets):
    """Torna a avaluar un experiment d'Ultralytics ja entrenat (per exemple, sobre TN3K)."""
    from ultralytics import YOLO
    carpeta = Path(carpeta)
    cfg = carregar_config(carpeta / "config.yaml")
    if datasets:
        cfg["datasets_avaluacio"] = datasets
    device = triar_device(cfg["device"])
    _, dfs = preparar_dades_yolo(cfg, carpeta)
    avaluar_yolo(YOLO(str(carpeta / "ultralytics" / "weights" / "best.pt")), cfg, dfs, device, carpeta)
    print(f"\nFet. Resultats a {carpeta}")


if __name__ == "__main__":
    main()
