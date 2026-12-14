"""Llança un experiment sencer: llegeix el config, entrena i avalua.

Aquest script només ORQUESTRA; cada pas viu al seu fitxer:

    config.yaml ──> configuracio.py ──> dades (dataset.py + transforms.py)
                                    ├─> model (model.py)
                                    ├─> pèrdua (losses.py)
                                    └─> optimitzador i scheduler (optimizers.py)
    train.py: bucle d'entrenament, checkpoint i early stopping
    avaluar_model.py: llindar a validació, mètriques i figures per dataset (metrics.py)

Executar (des de l'arrel del repo):
    python src/main_train.py --config src/configs/config_local.yaml       # fase 1: mostra petita, CPU
    python src/main_train.py --config src/configs/config_gpu_petita.yaml  # fase 2: mostra mitjana, GPU petita
    python src/main_train.py --config src/configs/config.yaml             # fase 3: tot el dataset

Què deixa a la carpeta de l'experiment (outputs/experiments/<data>_<nom>/):
    config.yaml              la configuració exacta que s'ha fet servir
    best_model.pt            el millor model (segons `monitor`)
    history.json             pèrdues i mètriques de train i val, època a època
    llindars.json            llindar per imatge i per pacient, triats a validació
    resultats_<conjunt>.json    mètriques finals de cada conjunt
    prediccions_<conjunt>.csv   la predicció de cada imatge
    *.png                    corbes d'entrenament, ROC, llindar i matrius de confusió
"""

import argparse
from datetime import datetime
from pathlib import Path

import torch
import yaml

from avaluar_model import avaluar_experiment
from configuracio import (CARPETA, RAIZ_REPO, carregar_config, crear_model, crear_optimitzador, crear_perdua,
                          desar_json, fixar_llavor, preparar_dades, triar_device, validar_config)
from model import comptar_parametres
from train import train_model


def main():
    p = argparse.ArgumentParser(description="Entrena i avalua un model segons un config.yaml")
    p.add_argument("--config", default=str(CARPETA / "configs" / "config.yaml"))
    p.add_argument("--epochs", type=int, help="sobreescriu `epochs` del config")
    p.add_argument("--max-lots", type=int, help="prova ràpida: com a màxim N lots per època")
    p.add_argument("--fraccio-dades", type=float, help="sobreescriu `fraccio_dades` del config")
    p.add_argument("--sense-avaluacio", action="store_true", help="només entrena (no fa l'avaluació final)")
    args = p.parse_args()

    # 1. Configuració
    cfg = carregar_config(args.config)
    for camp, valor in (("epochs", args.epochs), ("max_lots", args.max_lots), ("fraccio_dades", args.fraccio_dades)):
        if valor is not None:
            cfg[camp] = valor
    validar_config(cfg)
    fixar_llavor(cfg["seed"])
    device = triar_device(cfg["device"])

    # Carpeta de l'experiment: una per execució, amb data i hora
    nom = cfg["nom_experiment"] or f"{cfg['backbone']}_{cfg['augment_level']}"
    carpeta = RAIZ_REPO / cfg["output_dir"] / f"{datetime.now():%Y%m%d-%H%M%S}_{nom}"
    carpeta.mkdir(parents=True, exist_ok=True)
    (carpeta / "config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")

    # 2. Dades, model, pèrdua i optimitzador
    dades = preparar_dades(cfg)
    model = crear_model(cfg)
    criterion = crear_perdua(cfg, dades["df_train"])
    optimizer, scheduler = crear_optimitzador(cfg, model)

    total, entrenables = comptar_parametres(model)
    print(f"Experiment: {carpeta.relative_to(RAIZ_REPO)}")
    print(f"Device: {device} | tasca: {cfg['tasca']} | model: {cfg['model_name']}/{cfg['backbone']} "
          f"({total / 1e6:.1f} M paràmetres, {entrenables / 1e6:.1f} M entrenables)")
    perdua = {"classificacio": cfg["loss"], "conjunta": f"{cfg['loss']} + {cfg['pes_caixa']} x {cfg['loss_caixa']}",
              "deteccio": "la del detector"}[cfg["tasca"]]
    print(f"Pèrdua: {perdua}"
          + f" | optimitzador: {cfg['optimizer']} (lr {cfg['lr']}) | scheduler: {cfg['scheduler']} | monitor: {cfg['monitor']}")
    for nom_df in ("train", "val", "test"):
        df = dades[f"df_{nom_df}"]
        print(f"  {nom_df:5s}: {len(df):5d} imatges de {df['patient_id'].nunique():4d} pacients "
              f"({df['label'].mean():.0%} malignes)")

    # 3. Entrenament
    history = train_model(model, dades["train_loader"], dades["val_loader"], optimizer, criterion, device,
                          cfg["epochs"], carpeta / "best_model.pt", scheduler=scheduler, monitor=cfg["monitor"],
                          patience=cfg["patience"], min_delta=cfg["min_delta"],
                          sensibilitat_minima=cfg["sensibilitat_minima"], max_lots=cfg["max_lots"],
                          log_cada=cfg["log_cada"], info_checkpoint={"config": cfg})
    desar_json(carpeta / "history.json", history)
    print(f"\nEntrenament acabat. Millor època: {history['millor_epoca']} de {len(history['epoch'])}")

    # 4. Avaluació final amb el MILLOR model (no el de l'última època)
    if not args.sense_avaluacio:
        model.load_state_dict(torch.load(carpeta / "best_model.pt", map_location="cpu")["model"])
        dfs = {"train": dades["df_train"], "val": dades["df_val"], "test": dades["df_test"]}
        avaluar_experiment(carpeta, cfg, model, dfs, dades["val_tf"], device)
    print(f"\nFet. Resultats a {carpeta.relative_to(RAIZ_REPO)}")


if __name__ == "__main__":
    main()
