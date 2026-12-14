"""Llança totes les proves finals una darrere l'altra, sense haver de vigilar-les.

Per a cada prova:
  * abans de començar, comprova que hi ha el que necessita (dades i pesos);
    si falta alguna cosa, la salta i ho diu, en lloc de fallar a mitja nit;
  * la llança amb el mateix Python, i en mostra la sortida per pantalla i
    alhora la desa a outputs/logs/<data>_<prova>.log;
  * si falla, apunta l'error i continua amb la següent.
Al final mostra quant ha trigat cada prova i com ha acabat, i fa la taula
comparativa de resultats (resum_resultats.py).

Executar (des de l'arrel del repo):
    python src/llancar_proves.py                          # totes les proves
    python src/llancar_proves.py --nomes yolox_l dinov3   # només aquestes
    python src/llancar_proves.py --salta resnet50         # totes menys aquestes
    python src/llancar_proves.py --llista                 # mostra les proves i si estan a punt
    python src/llancar_proves.py --prova                  # versió minúscula de totes (comprovar que arrenquen)

Per aturar-ho tot: Ctrl+C (s'atura la prova en curs i no es llancen les següents).
"""

import argparse
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

CARPETA = Path(__file__).resolve().parent                  # <repo>/src
RAIZ_REPO = CARPETA.parent                                 # <repo>
DADES = RAIZ_REPO / "datasets" / "ThyroidXL" / "train" / "images"
PESOS = RAIZ_REPO / "outputs" / "models"

# Les proves finals, en l'ordre en què es llancen. `necessita` = fitxers o
# carpetes que han d'existir abans de començar (a part de les dades).
PROVES = [
    {"nom": "resnet50", "descripcio": "ResNet50 amb dos capçals (baseline)",
     "script": "main_train.py", "args": ["--config", "src/configs/config.yaml"], "necessita": []},
    {"nom": "dinov3", "descripcio": "DINOv3 ViT-S/16 amb dos capçals",
     "script": "main_train.py", "args": ["--config", "src/configs/config_dinov3.yaml"],
     "necessita": [PESOS / "dinov3_vits16" / "model.safetensors"]},
    {"nom": "yolox_s", "descripcio": "YOLOX-S",
     "script": "main_train.py", "args": ["--config", "src/configs/config_yolox.yaml"],
     "necessita": [PESOS / "yolox" / "yolox_s.pth"]},
    {"nom": "yolox_m", "descripcio": "YOLOX-M",
     "script": "main_train.py", "args": ["--config", "src/configs/config_yolox_m.yaml"],
     "necessita": [PESOS / "yolox" / "yolox_m.pth"]},
    {"nom": "yolox_l", "descripcio": "YOLOX-L",
     "script": "main_train.py", "args": ["--config", "src/configs/config_yolox_l.yaml"],
     "necessita": [PESOS / "yolox" / "yolox_l.pth"]},
    {"nom": "yolo11s", "descripcio": "YOLO d'Ultralytics, mida S",
     "script": "entrenar_yolo.py", "args": ["--config", "src/configs/config.yaml", "--pesos", "yolo11s.pt"],
     "necessita": []},
    {"nom": "yolo11m", "descripcio": "YOLO d'Ultralytics, mida M",
     "script": "entrenar_yolo.py", "args": ["--config", "src/configs/config.yaml", "--pesos", "yolo11m.pt"],
     "necessita": []},
]
NOMS = [p["nom"] for p in PROVES]

# --prova: el mateix, però minúscul (3 % dels pacients, 1 època), per veure que tot arrenca
ARGS_PROVA = {"main_train.py": ["--fraccio-dades", "0.03", "--epochs", "1", "--max-lots", "2"],
              "entrenar_yolo.py": ["--fraccio-dades", "0.03", "--epochs", "1"]}


def falta(prova):
    """Llista del que falta per poder llançar la prova (buida = a punt)."""
    falten = [] if DADES.exists() else [str(DADES.relative_to(RAIZ_REPO))]
    falten += [str(f.relative_to(RAIZ_REPO)) for f in prova["necessita"] if not f.exists()]
    return falten


def gpu():
    """Nom de la GPU que farà servir PyTorch, o None si no n'hi ha."""
    try:
        import torch
        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:
        return None


def durada(segons):
    h, resta = divmod(int(segons), 3600)
    return f"{h} h {resta // 60:02d} min" if h else f"{resta // 60} min {resta % 60:02d} s"


def executar(prova, extra, carpeta_logs, marca):
    """Llança una prova i en desa la sortida. Retorna (codi de sortida, carpeta de resultats o None)."""
    ordre = [sys.executable, str(CARPETA / prova["script"])] + prova["args"] + extra
    log = carpeta_logs / f"{marca}_{prova['nom']}.log"
    print(f"\n{'=' * 78}\n{prova['descripcio']}  ({prova['nom']})\n$ {' '.join(ordre[1:])}\nRegistre: "
          f"{log.relative_to(RAIZ_REPO)}\n{'=' * 78}", flush=True)
    resultats = None
    entorn = {**__import__("os").environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
    with open(log, "w", encoding="utf-8") as f, subprocess.Popen(
            ordre, cwd=RAIZ_REPO, env=entorn, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace") as proces:
        for linia in proces.stdout:
            print(linia, end="", flush=True)
            f.write(linia)
            m = re.search(r"Fet\. Resultats a (.+)$", linia.strip())
            if m:
                resultats = m.group(1).strip()
    return proces.returncode, resultats


def main():
    p = argparse.ArgumentParser(description="Llança les proves finals una darrere l'altra")
    p.add_argument("--nomes", nargs="+", choices=NOMS, help="llançar només aquestes proves")
    p.add_argument("--salta", nargs="+", choices=NOMS, default=[], help="no llançar aquestes proves")
    p.add_argument("--prova", action="store_true", help="versió minúscula de cada prova, per comprovar que arrenquen")
    p.add_argument("--llista", action="store_true", help="només mostra les proves i si estan a punt")
    args = p.parse_args()

    triades = [pr for pr in PROVES if (not args.nomes or pr["nom"] in args.nomes) and pr["nom"] not in args.salta]
    nom_gpu = gpu()
    print(f"GPU: {nom_gpu or 'CAP (tot anirà per CPU i serà molt lent)'}")
    print(f"{'prova':10s}{'descripció':40s}estat")
    for pr in triades:
        falten = falta(pr)
        print(f"{pr['nom']:10s}{pr['descripcio']:40s}{'a punt' if not falten else 'FALTA: ' + ', '.join(falten)}")
    if args.llista:
        return

    marca = f"{datetime.now():%Y%m%d-%H%M%S}"
    carpeta_logs = RAIZ_REPO / "outputs" / "logs"
    carpeta_logs.mkdir(parents=True, exist_ok=True)
    resum = []
    inici_total = time.time()
    try:
        for pr in triades:
            falten = falta(pr)
            if falten:
                resum.append((pr["nom"], "SALTADA: falta " + ", ".join(falten), 0, None))
                print(f"\n>> {pr['nom']}: saltada, falta {', '.join(falten)}")
                continue
            inici = time.time()
            codi, resultats = executar(pr, ARGS_PROVA[pr["script"]] if args.prova else [], carpeta_logs, marca)
            estat = "OK" if codi == 0 and resultats else f"ERROR (codi {codi}): mira el registre"
            resum.append((pr["nom"], estat, time.time() - inici, resultats))
    except KeyboardInterrupt:
        resum.append(("(aturat)", "Ctrl+C: no s'han llançat les proves que faltaven", 0, None))

    # Resum de la tanda
    linies = [f"Tanda {marca}: {durada(time.time() - inici_total)} en total | GPU: {nom_gpu or 'cap'}",
              f"{'prova':10s}{'durada':>16s}  {'estat':52s}resultats"]
    for nom, estat, segons, resultats in resum:
        linies.append(f"{nom:10s}{durada(segons) if segons else '-':>16s}  {estat:52s}{resultats or '-'}")
    text = "\n".join(linies)
    print(f"\n{'=' * 78}\n{text}\n{'=' * 78}")
    (carpeta_logs / f"{marca}_resum.txt").write_text(text + "\n", encoding="utf-8")

    # Taula comparativa de tots els experiments que hi ha fins ara
    if any(r[3] for r in resum):
        from resum_resultats import resumir
        resumir(RAIZ_REPO / "outputs" / "experiments")


if __name__ == "__main__":
    main()
