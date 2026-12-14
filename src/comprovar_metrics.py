"""Comprova que metrics.py calcula bé, abans de tenir cap detector entrenat.

Idea: amb les caixes REALS de ThyroidXL simulem detectors dels quals ja sabem
el resultat que haurien de donar. Si les mètriques donen el que esperem,
podem confiar-hi quan les apliquem a un detector de veritat.

    detector          què fa                                      què hauria de sortir
    ----------------  ------------------------------------------  ---------------------------------
    perfecte          caixa exacta, classe correcta, confiança 1  mAP 1, localització 100 %, AUC 1
    realista          caixa una mica desplaçada, classe amb       mAP i AUC alts però < 1
                      soroll, i alguna caixa falsa
    sempre benigne    caixa exacta però diu sempre "benigne"      localització 100 %, sensibilitat 0, AUC 0.5
    atzar             caixa, classe i confiança a l'atzar         mAP ~0, AUC ~0.5

Executar (des de l'arrel del repo):
    python src/comprovar_metrics.py
"""

from pathlib import Path

import numpy as np

from metrics import evaluate_detections, evaluate_predictions, triar_llindar
from transforms import llegir_caixes_yolo

CARPETA = Path(__file__).resolve().parent
ETIQUETES = CARPETA.parent / "datasets" / "ThyroidXL" / "train" / "labels"
AMPLE, ALT = 727, 532              # mida típica de ThyroidXL (n'hi ha prou per simular)


def objectius_reals(n, rng):
    """n imatges a l'atzar amb la seva caixa i classe reals."""
    fitxers = rng.choice(sorted(ETIQUETES.glob("*.txt")), size=n, replace=False)
    objectius = []
    for f in fitxers:
        caixes, etiquetes = llegir_caixes_yolo(f, AMPLE, ALT)
        objectius.append({"boxes": caixes, "labels": etiquetes})
    return objectius


def moure_caixa(caixa, rng, soroll):
    """Desplaça i redimensiona una caixa una fracció `soroll` de la seva mida."""
    x0, y0, x1, y1 = caixa
    w, h = x1 - x0, y1 - y0
    dx, dy, dw, dh = rng.normal(0, soroll, 4)
    return [x0 + dx * w, y0 + dy * h, x1 + dx * w + dw * w, y1 + dy * h + dh * h]


def detector_perfecte(objectius, rng):
    return [{"boxes": o["boxes"], "scores": [1.0] * len(o["labels"]), "labels": o["labels"]} for o in objectius]


def detector_realista(objectius, rng):
    """Com un detector real: per a cada nòdul dona DUES caixes (una per classe)
    amb confiances que sumen ~1, la caixa una mica desplaçada, i de tant en
    tant una caixa falsa en un altre lloc amb poca confiança."""
    prediccions = []
    for o in objectius:
        caixes, scores, etiquetes = [], [], []
        for caixa, classe in zip(o["boxes"], o["labels"]):
            # confiança de maligne: alta si és maligne, baixa si és benigne (amb soroll)
            p_mal = float(np.clip(rng.normal(0.7 if classe == 1 else 0.3, 0.2), 0.01, 0.99))
            caixa_predita = moure_caixa(caixa, rng, soroll=0.08)
            caixes += [caixa_predita, caixa_predita]
            scores += [p_mal, 1 - p_mal]
            etiquetes += [1, 0]
        if rng.random() < 0.3:                                    # 30 %: una caixa falsa
            caixes.append([10, 10, 80, 80])
            scores.append(float(rng.uniform(0.05, 0.3)))
            etiquetes.append(int(rng.integers(0, 2)))
        prediccions.append({"boxes": caixes, "scores": scores, "labels": etiquetes})
    return prediccions


def detector_sempre_benigne(objectius, rng):
    return [{"boxes": o["boxes"], "scores": [0.9] * len(o["labels"]), "labels": [0] * len(o["labels"])}
            for o in objectius]


def detector_atzar(objectius, rng):
    prediccions = []
    for _ in objectius:
        x0, y0 = rng.uniform(0, AMPLE - 150), rng.uniform(0, ALT - 150)
        prediccions.append({"boxes": [[x0, y0, x0 + 120, y0 + 100]], "scores": [float(rng.random())],
                            "labels": [int(rng.integers(0, 2))]})
    return prediccions


def main():
    rng = np.random.default_rng(42)

    # --- 1. Classificació: un exemple fet a mà, amb el resultat calculat a mà
    #     4 malignes (dos detectats) i 4 benignes (un fals positiu) amb llindar 0.5
    r = evaluate_predictions([1, 1, 1, 1, 0, 0, 0, 0], [0.9, 0.8, 0.4, 0.3, 0.6, 0.2, 0.1, 0.05], 0.5)
    assert (r["vp"], r["fn"], r["fp"], r["vn"]) == (2, 2, 1, 3)
    assert abs(r["sensibilitat"] - 0.5) < 1e-9 and abs(r["especificitat"] - 0.75) < 1e-9
    print("Classificació, exemple a mà: VP 2, FN 2, FP 1, VN 3 -> sensibilitat 0.50, especificitat 0.75  OK")
    y = rng.integers(0, 2, 500)
    p = np.clip(rng.normal(0.35 + 0.3 * y, 0.2), 0, 1)
    for criteri in ("youden", "sensibilitat"):
        llindar = triar_llindar(y, p, criteri)
        m = evaluate_predictions(y, p, llindar)
        print(f"triar_llindar({criteri:12s}) -> {llindar:.2f}: sensibilitat {m['sensibilitat']:.2f}, "
              f"especificitat {m['especificitat']:.2f}")
    assert evaluate_predictions(y, p, triar_llindar(y, p, "sensibilitat"))["sensibilitat"] >= 0.90
    comprovar_prioritat_clinica(r, y, p, rng)

    # --- 2. Detecció: detectors simulats sobre caixes reals de ThyroidXL
    objectius = objectius_reals(400, rng)
    print(f"\nDetecció: {len(objectius)} imatges reals de ThyroidXL train "
          f"({np.mean([o['labels'][0] for o in objectius]):.0%} malignes)\n")
    columnes = ["det_map_50", "det_map", "det_map_50_nodul", "det_localitzacio", "det_iou_mitjana",
                "img_auc", "img_sensibilitat", "img_especificitat", "img_f1"]
    print(f"{'detector':16s}" + "".join(f"{c.replace('det_', '').replace('img_', ''):>14s}" for c in columnes))
    resultats, prediccions = {}, {}
    for nom, detector in (("perfecte", detector_perfecte), ("realista", detector_realista),
                          ("sempre benigne", detector_sempre_benigne), ("atzar", detector_atzar)):
        prediccions[nom] = detector(objectius, rng)
        r = evaluate_detections(prediccions[nom], objectius)
        resultats[nom] = r
        print(f"{nom:16s}" + "".join(f"{r[c]:14.3f}" for c in columnes))

    # Les comprovacions que han de complir-se sí o sí
    assert resultats["perfecte"]["det_map_50"] > 0.99 and resultats["perfecte"]["img_auc"] == 1.0
    assert resultats["perfecte"]["det_localitzacio"] == 1.0
    assert resultats["sempre benigne"]["det_localitzacio"] == 1.0
    assert resultats["sempre benigne"]["img_sensibilitat"] == 0.0
    assert resultats["sempre benigne"]["det_map_50_nodul"] > 0.99      # troba el nòdul, encara que la classe falli
    assert resultats["atzar"]["det_map_50"] < 0.1
    assert 0.35 < resultats["atzar"]["img_auc"] < 0.65
    assert 0.5 < resultats["realista"]["det_map_50"] < 1 and 0.7 < resultats["realista"]["img_auc"] < 1
    print("\nOK: totes les mètriques donen el que s'espera per a cada detector simulat.")

    # --- 3. Figures d'exemple (dades SIMULADES: serveixen per veure com són i com es llegeixen)
    figures_exemple(objectius, prediccions["realista"], rng)


def comprovar_prioritat_clinica(r_a_ma, y, p, rng):
    """Comprova les funcions afegides arran del comentari "més recall que
    precisió": F2, llindar per defecte, especificitat a sensibilitat fixa,
    agregació per pacient, interval de confiança i baselines.

    r_a_ma: el resultat de l'exemple fet a mà (VP 2, FN 2, FP 1, VN 3).
    y, p:   500 casos simulats (etiqueta i probabilitat).
    """
    from metrics import (agregar_per_pacient, avaluar_tirads, baselines_trivials,
                         especificitat_a_sensibilitat, interval_confianca)

    # F2 a mà: precisió 2/3, recall 1/2 -> 5·(2/3)·(1/2) / (4·(2/3) + 1/2) = 0.5263
    assert abs(r_a_ma["f2"] - 10 / 19) < 1e-9
    # F2 premia el recall: amb el mateix F1, guanya qui té més recall que precisió
    mes_recall = evaluate_predictions([1, 1, 0, 0, 0, 0], [0.9, 0.9, 0.9, 0.9, 0.1, 0.1], 0.5)     # R 1.0, P 0.5
    mes_precisio = evaluate_predictions([1, 1, 1, 1, 0, 0], [0.9, 0.9, 0.1, 0.1, 0.1, 0.1], 0.5)   # R 0.5, P 1.0
    assert abs(mes_recall["f1"] - mes_precisio["f1"]) < 1e-9 and mes_recall["f2"] > mes_precisio["f2"]
    print(f"\nF2: a mà 0.526 OK | recall 1.0 i precisió 0.5 -> F2 {mes_recall['f2']:.2f}; "
          f"recall 0.5 i precisió 1.0 -> F2 {mes_precisio['f2']:.2f} (mateix F1 {mes_recall['f1']:.2f})")

    # El llindar per defecte ara és el de sensibilitat mínima
    assert triar_llindar(y, p) == triar_llindar(y, p, "sensibilitat", 0.90)
    # Especificitat a sensibilitat fixa: exigir més sensibilitat costa especificitat
    e90, e95 = especificitat_a_sensibilitat(y, p, 0.90), especificitat_a_sensibilitat(y, p, 0.95)
    assert e95 <= e90
    print(f"Especificitat a sensibilitat 0.90: {e90:.2f} | a sensibilitat 0.95: {e95:.2f}")

    # Per pacient, a mà: A (maligne: 0.2 i 0.8), B (benigne: 0.3 i 0.1), C (benigne: 0.6)
    y_pac, p_max, ids = agregar_per_pacient([1, 1, 0, 0, 0], [0.2, 0.8, 0.3, 0.1, 0.6], ["A", "A", "B", "B", "C"])
    assert list(ids) == ["A", "B", "C"] and list(y_pac) == [1, 0, 0] and np.allclose(p_max, [0.8, 0.3, 0.6])
    _, p_mitjana, _ = agregar_per_pacient([1, 1, 0, 0, 0], [0.2, 0.8, 0.3, 0.1, 0.6], ["A", "A", "B", "B", "C"],
                                          "mitjana")
    assert np.allclose(p_mitjana, [0.5, 0.2, 0.6])
    # Amb el mateix llindar, el màxim per pacient no pot baixar la sensibilitat
    pacients = rng.integers(0, 150, len(y))                    # ~3 imatges per pacient
    y_per_pacient = (rng.random(150) < 0.3).astype(int)[pacients]   # totes les imatges d'un pacient, mateixa etiqueta
    # les imatges d'un pacient s'assemblen: una part del soroll és del pacient (comuna
    # a totes les seves imatges) i una altra de cada imatge. Com a les dades reals.
    soroll_pacient = rng.normal(0, 0.17, 150)[pacients]
    p_sim = np.clip(0.35 + 0.3 * y_per_pacient + soroll_pacient + rng.normal(0, 0.10, len(y)), 0, 1)
    per_imatge = evaluate_predictions(y_per_pacient, p_sim, 0.5)
    per_pacient = evaluate_predictions(*agregar_per_pacient(y_per_pacient, p_sim, pacients)[:2], 0.5)
    assert per_pacient["sensibilitat"] >= per_imatge["sensibilitat"]
    assert per_pacient["especificitat"] <= per_imatge["especificitat"]
    print(f"Per pacient (màxim), llindar 0.5: sensibilitat {per_imatge['sensibilitat']:.2f} -> "
          f"{per_pacient['sensibilitat']:.2f}, especificitat {per_imatge['especificitat']:.2f} -> "
          f"{per_pacient['especificitat']:.2f}")

    # Interval de confiança: ha de contenir el valor mesurat, i per pacient ha de ser més ample
    ic_imatge = interval_confianca(y_per_pacient, p_sim, 0.5, n_mostres=400)
    ic_pacient = interval_confianca(y_per_pacient, p_sim, 0.5, pacients=pacients, n_mostres=400)
    baix, alt = ic_imatge["sensibilitat"]
    assert baix <= per_imatge["sensibilitat"] <= alt
    amplada = lambda ic: ic["sensibilitat"][1] - ic["sensibilitat"][0]
    assert amplada(ic_pacient) > amplada(ic_imatge)
    print(f"IC 95 % de la sensibilitat: per imatge [{baix:.2f}, {alt:.2f}] | remostrejant pacients "
          f"[{ic_pacient['sensibilitat'][0]:.2f}, {ic_pacient['sensibilitat'][1]:.2f}] (més ample, el correcte)")

    # Baselines trivials
    b = baselines_trivials(y)
    assert b["sempre_benigne"]["sensibilitat"] == 0.0 and b["sempre_benigne"]["especificitat"] == 1.0
    assert b["sempre_maligne"]["sensibilitat"] == 1.0 and b["sempre_maligne"]["especificitat"] == 0.0
    assert b["sempre_benigne"]["auc"] == 0.5 and b["sempre_maligne"]["balanced_accuracy"] == 0.5
    # TI-RADS a mà: malignes amb 5, 4, 3; benignes amb 4, 2, sense anotar
    t4 = avaluar_tirads([1, 1, 1, 0, 0, 0], [5, 4, 3, 4, 2, None], tall=4)
    t5 = avaluar_tirads([1, 1, 1, 0, 0, 0], [5, 4, 3, 4, 2, None], tall=5)
    assert t4["n"] == 5 and (t4["vp"], t4["fn"], t4["fp"], t4["vn"]) == (2, 1, 1, 1)
    assert (t5["vp"], t5["fn"], t5["fp"], t5["vn"]) == (1, 2, 0, 2)
    print("Baselines trivials i TI-RADS (exemple a mà)  OK")


def figures_exemple(objectius, prediccions_detector, rng):
    """Genera les figures de metrics.py amb dades simulades a check/metrics/."""
    import matplotlib
    matplotlib.use("Agg")                         # només desar, sense obrir finestres
    import matplotlib.pyplot as plt
    from metrics import (etiqueta_per_imatge, figura_corbes_entrenament, figura_llindar,
                         figura_matriu_confusio, figura_precisio_recall, figura_roc,
                         probabilitat_maligne_per_imatge)

    sortida = CARPETA.parent / "check" / "metrics"
    sortida.mkdir(exist_ok=True)
    y = etiqueta_per_imatge(objectius)
    p_detector = probabilitat_maligne_per_imatge(prediccions_detector)
    # un "classificador" simulat una mica pitjor que el detector, per veure'n la comparació
    p_classificador = np.clip(rng.normal(0.38 + 0.22 * y, 0.18), 0, 1)
    llindar_det = triar_llindar(y, p_detector, "sensibilitat", 0.90)
    llindar_cls = triar_llindar(y, p_classificador, "sensibilitat", 0.90)

    figura_roc({"Detector (simulat)": (y, p_detector), "Classificador (simulat)": (y, p_classificador)},
               llindars={"Detector (simulat)": llindar_det, "Classificador (simulat)": llindar_cls},
               titol="ROC per imatge (dades simulades)", ruta=sortida / "roc.png")
    figura_matriu_confusio(evaluate_predictions(y, p_detector, llindar_det),
                           titol="Detector simulat", ruta=sortida / "matriu_confusio.png")
    figura_llindar(y, p_classificador, llindar_cls, titol="Classificador simulat: efecte del llindar",
                   ruta=sortida / "llindar.png")
    figura_precisio_recall(prediccions_detector, objectius, ruta=sortida / "precisio_recall.png")
    # història simulada de 15 èpoques: train continua millorant, val s'estanca (sobreajust a partir de ~8)
    e = np.arange(1, 16)
    history = {"train_loss": 0.68 * np.exp(-e / 5) + 0.10, "val_loss": 0.55 * np.exp(-e / 4) + 0.30 + 0.006 * np.maximum(0, e - 8) ** 1.5,
               "train_auc": 1 - 0.45 * np.exp(-e / 4), "val_auc": 0.88 - 0.30 * np.exp(-e / 3) - 0.002 * np.maximum(0, e - 8) ** 1.5}
    figura_corbes_entrenament({k: v.tolist() for k, v in history.items()}, ruta=sortida / "corbes_entrenament.png")
    plt.close("all")
    print(f"Figures d'exemple desades a {sortida}")


if __name__ == "__main__":
    main()
