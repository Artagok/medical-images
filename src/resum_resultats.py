"""Taula comparativa de tots els experiments: una fila per experiment.

Llegeix, de cada carpeta de outputs/experiments/, el config.yaml, el
history.json i el resultats_<conjunt>.json, i en treu les mètriques
principals. Desa la taula a outputs/resum_resultats_<conjunt>.csv (es pot
obrir amb Excel) i la mostra per pantalla.

Executar (des de l'arrel del repo):
    python src/resum_resultats.py                 # resultats de test
    python src/resum_resultats.py --conjunt val   # resultats de validació
    python src/resum_resultats.py --tots          # inclou les proves petites (fraccio_dades < 1)

Per defecte només surten els experiments amb TOT el dataset (fraccio_dades = 1):
les proves petites no són comparables.
"""

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml

CARPETA = Path(__file__).resolve().parent                  # <repo>/src
RAIZ_REPO = CARPETA.parent                                 # <repo>


def _llegir(ruta):
    try:
        if ruta.suffix == ".json":
            return json.loads(ruta.read_text(encoding="utf-8"))
        return yaml.safe_load(ruta.read_text(encoding="utf-8")) or {}
    except (OSError, ValueError, yaml.YAMLError):
        return {}


def fila(carpeta, conjunt):
    """Les mètriques d'un experiment, o None si encara no té resultats d'aquest conjunt."""
    r = _llegir(carpeta / f"resultats_{conjunt}.json")
    if not r:
        return None
    cfg, h = _llegir(carpeta / "config.yaml"), _llegir(carpeta / "history.json")
    imatge, pacient, det = r.get("per_imatge") or {}, r.get("per_pacient") or {}, r.get("deteccio") or {}
    model = cfg.get("backbone") if cfg.get("model_name") in ("yolox", "ultralytics") else \
        f"{cfg.get('backbone', '?')} ({cfg.get('model_name', '?')})"
    model = str(model).replace("outputs/models/", "")
    ic = imatge.get("ic95", {})
    rang = lambda clau: (f"{ic[clau][0]:.3f}-{ic[clau][1]:.3f}" if ic.get(clau) and None not in ic[clau] else "")
    return {
        "experiment": carpeta.name,
        "model": model,
        "tasca": cfg.get("tasca", ""),
        "fraccio_dades": cfg.get("fraccio_dades", ""),
        "epoques": len(h.get("epoch", [])) or "",
        "millor_epoca": h.get("millor_epoca") or "",
        "n_imatges": r.get("n_imatges"),
        "AUC_imatge": imatge.get("auc"),
        "sens_imatge": imatge.get("sensibilitat"),
        "espec_imatge": imatge.get("especificitat"),
        "VPP_imatge": imatge.get("vpp"),
        "F2_imatge": imatge.get("f2"),
        "IC95_sens_imatge": rang("sensibilitat"),
        "AUC_pacient": pacient.get("auc"),
        "sens_pacient": pacient.get("sensibilitat"),
        "espec_pacient": pacient.get("especificitat"),
        "localitzacio": det.get("localitzacio"),
        "IoU_mitjana": det.get("iou_mitjana"),
        "mAP50": det.get("map_50"),
    }


def resumir(carpeta_experiments, conjunt="test", tots=False):
    """Construeix, desa i mostra la taula. Retorna el DataFrame."""
    carpeta_experiments = Path(carpeta_experiments)
    files = [f for c in sorted(carpeta_experiments.glob("*")) if c.is_dir() and (f := fila(c, conjunt))]
    if not tots:
        files = [f for f in files if f["fraccio_dades"] in ("", 1, 1.0)]
    if not files:
        print(f"Cap experiment amb resultats de {conjunt} a {carpeta_experiments}")
        return pd.DataFrame()
    df = pd.DataFrame(files)
    sortida = carpeta_experiments.parent / f"resum_resultats_{conjunt}.csv"
    df.to_csv(sortida, index=False, float_format="%.4f")
    columnes = ["model", "epoques", "millor_epoca", "AUC_imatge", "sens_imatge", "espec_imatge", "F2_imatge",
                "AUC_pacient", "sens_pacient", "espec_pacient", "localitzacio", "mAP50"]
    with pd.option_context("display.width", 200, "display.max_columns", None, "display.float_format", "{:.3f}".format):
        print(f"\nResultats de {conjunt.upper()} (llindar triat a validació, sensibilitat objectiu del config):")
        print(df[columnes].to_string(index=False))
    print(f"\nTaula completa (amb intervals de confiança i noms de carpeta): {sortida.relative_to(RAIZ_REPO)}")
    return df


def main():
    p = argparse.ArgumentParser(description="Taula comparativa de tots els experiments")
    p.add_argument("--conjunt", default="test", choices=["test", "val", "train", "tn3k", "tn3k_tot"])
    p.add_argument("--tots", action="store_true", help="inclou les proves amb una mostra de dades")
    p.add_argument("--carpeta", default=str(RAIZ_REPO / "outputs" / "experiments"))
    args = p.parse_args()
    resumir(args.carpeta, args.conjunt, args.tots)


if __name__ == "__main__":
    main()
