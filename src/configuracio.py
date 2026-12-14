"""Del config.yaml a les peces preparades: dades, model, pèrdua i optimitzador.

Aquí hi ha tot el que és "muntar l'experiment" i que comparteixen
main_train.py (entrenar) i avaluar_model.py (avaluar un model ja entrenat).
Així train.py només conté el bucle d'entrenament.

    cfg = carregar_config("src/configs/config_local.yaml")
    dades = preparar_dades(cfg)              # DataFrames, transformacions i loaders
    model = crear_model(cfg)
    criterion = crear_perdua(cfg, dades["df_train"])
    optimizer, scheduler = crear_optimitzador(cfg, model)
"""

import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import yaml

from dataset import get_dataloaders, load_split, mostra_per_pacients
from losses import PerduaDelDetector, get_criterion, get_criterion_conjunt, sortides_model
from model import DETECTORS, MODEL_NAMES, build_detector, build_model
from optimizers import get_optimizer, get_scheduler
from transforms import get_transforms

CARPETA = Path(__file__).resolve().parent                  # <repo>/src
RAIZ_REPO = CARPETA.parent                                 # <repo>

TASQUES = ("classificacio", "conjunta", "deteccio")

# Conjunts d'AVALUACIÓ EXTERNA: d'altres hospitals, mai es fan servir per entrenar ni
# per triar el llindar. Es preparen amb preparar_tn3k.py. Es poden posar a
# `datasets_avaluacio`; si no s'han preparat, se salten amb un avís.
#   nom: (csv amb les imatges, carpeta de les dades, quines parts del csv)
CONJUNTS_EXTERNS = {
    "tn3k": ("datasets/TN3K_preparat/split_tn3k.csv", "datasets/TN3K_preparat", ["test"]),                 # test oficial de TN3K (614)
    "tn3k_tot": ("datasets/TN3K_preparat/split_tn3k.csv", "datasets/TN3K_preparat", ["test", "trainval"]),  # tot TN3K (3.493)
}


def carregar_extern(nom):
    """(DataFrame, carpeta de dades) d'un conjunt extern, o None si no s'ha preparat."""
    csv, data_dir, parts = CONJUNTS_EXTERNS[nom]
    if not (RAIZ_REPO / csv).exists() or not (RAIZ_REPO / data_dir).exists():
        return None
    import pandas as pd
    df = pd.read_csv(RAIZ_REPO / csv, dtype={"patient_id": str, "image": str})
    return df[df["split"].isin(parts)].reset_index(drop=True), RAIZ_REPO / data_dir
# Tots els camps que ha de tenir el config (després d'aplicar `hereta`). Si en
# falta algun o n'hi ha algun de mal escrit, s'avisa abans de començar.
CAMPS = {
    "seed", "device", "output_dir", "nom_experiment",
    "data_dir", "split_csv", "treure_duplicades", "fraccio_dades", "num_workers",
    "img_size", "augment_level", "resize_mode", "normalization",
    "tasca", "model_name", "backbone", "pretrained", "freeze_backbone", "dropout", "dinov3_repo", "dinov3_weights",
    "pesos_detector",
    "loss", "factor_maligne", "label_smoothing", "focal_gamma", "focal_alpha",
    "loss_caixa", "pes_caixa", "pes_l1", "pes_giou",
    "optimizer", "lr", "weight_decay", "backbone_lr_factor", "scheduler", "warmup_epochs", "plateau_patience",
    "batch_size", "epochs", "max_lots", "log_cada",
    "sensibilitat_minima", "monitor", "patience", "min_delta",
    "datasets_avaluacio", "tta", "agregacio_pacient", "ic_mostres",
}


def carregar_config(ruta):
    """Llegeix un config.yaml. Si té el camp `hereta`, primer llegeix aquell
    fitxer (ruta relativa al mateix directori) i després hi posa a sobre els
    camps d'aquest. Així els configs de cada fase només diuen el que canvia."""
    ruta = Path(ruta)
    cfg = yaml.safe_load(ruta.read_text(encoding="utf-8")) or {}
    base = cfg.pop("hereta", None)
    if base:
        cfg = {**carregar_config(ruta.parent / base), **cfg}
    return actualitzar_rutes_antigues(cfg)


def actualitzar_rutes_antigues(cfg):
    """Els experiments d'abans de la reorganització del repo (novembre de 2026)
    tenen rutes amb la carpeta antiga Blanca/. Es tradueixen a les actuals perquè
    aquells experiments es puguin tornar a avaluar:
        Blanca/outputs/...  ->  outputs/...
        Blanca/...          ->  src/...         (p. ex. Blanca/split.csv)"""
    for clau, valor in cfg.items():
        if isinstance(valor, str) and valor.startswith("Blanca/"):
            cfg[clau] = valor.replace("Blanca/outputs/", "outputs/", 1) if valor.startswith("Blanca/outputs/")                 else valor.replace("Blanca/", "src/", 1)
    return cfg


def validar_config(cfg):
    """Comprova que hi són tots els camps i que no n'hi ha cap de desconegut
    (un nom mal escrit s'ignoraria en silenci i es faria servir un altre valor)."""
    falten, sobren = sorted(CAMPS - set(cfg)), sorted(set(cfg) - CAMPS)
    if falten or sobren:
        raise ValueError(f"config incorrecte. Camps que falten: {falten}. Camps desconeguts: {sobren}")
    if cfg["tasca"] not in TASQUES:
        raise ValueError(f"tasca desconeguda: {cfg['tasca']!r} (opcions: {TASQUES})")
    # Cada tasca té la seva família de models
    if cfg["tasca"] == "deteccio":
        if cfg["model_name"] not in DETECTORS:
            raise ValueError(f"tasca 'deteccio': model_name ha de ser un detector {DETECTORS} "
                             f"(rebo {cfg['model_name']!r})")
        if cfg["normalization"] != "none":
            raise ValueError("tasca 'deteccio': cal normalization: none (el detector normalitza les imatges per dins)")
    elif cfg["model_name"] not in MODEL_NAMES:
        raise ValueError(f"tasca {cfg['tasca']!r}: model_name ha de ser un de {MODEL_NAMES} "
                         f"(rebo {cfg['model_name']!r})")
    return cfg


def triar_device(nom):
    """'auto' -> cuda (GPU NVIDIA) / mps (Mac) / cpu."""
    if nom != "auto":
        return torch.device(nom)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def fixar_llavor(seed):
    """Mateixa llavor -> mateixos pesos inicials, mateix ordre i mateixa augmentació."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def es_conjunta(cfg):
    """True si el model també prediu la caixa i, per tant, el dataset ha de
    donar les caixes reals (tasques `conjunta` i `deteccio`)."""
    return cfg["tasca"] in ("conjunta", "deteccio")


def preparar_dades(cfg):
    """Llegeix el split, n'agafa la mostra (fraccio_dades) i crea transformacions i loaders.

    Retorna un diccionari amb: df_train, df_val, df_test, train_tf, val_tf,
    train_loader, val_loader.
    """
    dfs = load_split(RAIZ_REPO / cfg["split_csv"], cfg["treure_duplicades"])
    df_train, df_val, df_test = (mostra_per_pacients(df, cfg["fraccio_dades"], cfg["seed"]) for df in dfs)
    train_tf, val_tf = get_transforms(cfg["img_size"], cfg["augment_level"], cfg["resize_mode"],
                                      cfg["normalization"], amb_caixes=es_conjunta(cfg))
    train_loader, val_loader = get_dataloaders(
        df_train, df_val, cfg["batch_size"], (train_tf, val_tf), data_dir=RAIZ_REPO / cfg["data_dir"],
        num_workers=cfg["num_workers"], amb_caixes=es_conjunta(cfg), format_complet=True)
    return {"df_train": df_train, "df_val": df_val, "df_test": df_test, "train_tf": train_tf, "val_tf": val_tf,
            "train_loader": train_loader, "val_loader": val_loader}


def crear_model(cfg):
    """El model segons el config. Les sortides del capçal de classe (1 o 2) les
    decideix la pèrdua, no un camp a part: així no poden quedar desquadrades."""
    if cfg["tasca"] == "deteccio":
        pesos = RAIZ_REPO / cfg["pesos_detector"] if cfg["pesos_detector"] else None
        return build_detector(cfg["model_name"], cfg["backbone"], pretrained=cfg["pretrained"], pesos=pesos)
    backbone = cfg["backbone"]
    if cfg["model_name"] == "dinov3_hf" and (RAIZ_REPO / backbone).exists():
        backbone = str(RAIZ_REPO / backbone)                # carpeta local, relativa a l'arrel del repo
    return build_model(cfg["model_name"], backbone, num_classes=sortides_model(cfg["loss"]),
                       pretrained=cfg["pretrained"], amb_caixa=es_conjunta(cfg),
                       freeze_backbone=cfg["freeze_backbone"], dropout=cfg["dropout"],
                       dinov3_repo=cfg["dinov3_repo"], dinov3_weights=cfg["dinov3_weights"])


def crear_perdua(cfg, df_train):
    """La pèrdua segons la tasca: de classificació sola, o conjunta (classe + caixa).
    Amb `deteccio` la calcula el mateix detector i aquí només es retorna un marcador."""
    if cfg["tasca"] == "deteccio":
        return PerduaDelDetector()
    # només es passen les opcions de la pèrdua triada (les altres no hi tenen efecte)
    opcions = {"factor_maligne": cfg["factor_maligne"]}
    if cfg["loss"] == "label_smoothing":
        opcions["label_smoothing"] = cfg["label_smoothing"]
    if cfg["loss"] == "focal":
        opcions.update(focal_gamma=cfg["focal_gamma"], focal_alpha=cfg["focal_alpha"])
    if cfg["tasca"] == "conjunta":
        return get_criterion_conjunt(cfg["loss"], etiquetes_train=df_train["label"], tipus_caixa=cfg["loss_caixa"],
                                     pes_caixa=cfg["pes_caixa"], pes_l1=cfg["pes_l1"], pes_giou=cfg["pes_giou"],
                                     **opcions)
    return get_criterion(cfg["loss"], etiquetes_train=df_train["label"], **opcions)


def mode_monitor(monitor):
    """'min' si la mètrica vigilada és una pèrdua (com més baixa, millor); 'max' si no."""
    return "min" if "loss" in monitor else "max"


def crear_optimitzador(cfg, model):
    """(optimizer, scheduler) segons el config. El scheduler `plateau` vigila
    la mateixa mètrica que el checkpoint i l'early stopping (camp `monitor`)."""
    optimizer = get_optimizer(model, cfg["optimizer"], lr=cfg["lr"], weight_decay=cfg["weight_decay"],
                              backbone_lr_factor=cfg["backbone_lr_factor"])
    scheduler = get_scheduler(optimizer, cfg["scheduler"], epochs=cfg["epochs"], warmup_epochs=cfg["warmup_epochs"],
                              plateau_patience=cfg["plateau_patience"], plateau_mode=mode_monitor(cfg["monitor"]))
    return optimizer, scheduler


def a_json(obj):
    """Deixa un resultat llest per desar en JSON: passa els tipus de NumPy a
    tipus normals i els NaN a null (NaN no és JSON vàlid i altres programes no el llegeixen)."""
    if isinstance(obj, dict):
        return {str(k): a_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [a_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return a_json(obj.tolist())
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return None if math.isnan(obj) or math.isinf(obj) else float(obj)
    return obj


def desar_json(ruta, obj):
    Path(ruta).write_text(json.dumps(a_json(obj), indent=2, ensure_ascii=False), encoding="utf-8")
