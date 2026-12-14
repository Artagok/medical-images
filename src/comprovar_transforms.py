"""Comprovació visual del preprocessat i l'augmentació.

Per què cal: una augmentació mal configurada pot destrossar les imatges (un
nòdul que surt del quadre, una imatge tota negra...) i el model aprendria
d'imatges que no s'assemblen a les reals. L'única manera de saber-ho és
MIRAR-LES. Aquest script en guarda quadrícules per revisar-les.

Què genera (a check/transforms/, carpeta que es puja a git perquè és l'entregable visual):
  * quadricula_<nivell>.png  - per a cada nivell (none, basic, ultrasound):
        cada fila és una imatge de ThyroidXL; la primera columna és
        l'original, la segona com queda per a validació (resize +
        normalització) i la resta són versions augmentades a l'atzar.
  * comparativa_nivells.png  - una mateixa imatge amb els 3 nivells, un al
        costat de l'altre, per veure la diferència d'un cop d'ull.
A totes les imatges es dibuixa la caixa del nòdul (verd = benigne, vermell =
maligne): ha de seguir el nòdul en girar, desplaçar o fer zoom.
I comprova que el tensor de sortida té la forma i els valors esperats, i que
les caixes es transformen bé (comparant-les amb la màscara del nòdul).

Al final obre un VISUALITZADOR (una finestra) amb aquests resultats, un per
pantalla, que es recorren amb el teclat:

    ← / →     resultat anterior / següent
    1         comparativa_nivells
    2 3 4     quadrícula del nivell none / basic / ultrasound
    q / Esc   tancar

Executar (des de l'arrel del repo):
    python src/comprovar_transforms.py
    python src/comprovar_transforms.py --img-size 384 --n-imatges 6
    python src/comprovar_transforms.py --calcular-mitjana     # recalcula la normalització "thyroidxl"
    python src/comprovar_transforms.py --sense-finestra       # només desa les figures, sense visualitzador
"""

import argparse
import random
from pathlib import Path

import matplotlib
# "Agg" dibuixa sense obrir finestres: és el més ràpid per DESAR les figures.
# El visualitzador del final canvia a una finestra real (TkAgg) quan cal.
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402

import cv2                                 # noqa: E402
import numpy as np                         # noqa: E402

from transforms import (NIVELLS, caixa_de_mascara, calcular_mitjana_std,  # noqa: E402
                        desnormalitzar, get_transforms, llegir_caixes_yolo, llegir_imatge)

CARPETA = Path(__file__).resolve().parent                  # <repo>/src
RAIZ_REPO = CARPETA.parent                                 # <repo>
DADES = RAIZ_REPO / "datasets" / "ThyroidXL" / "train" / "images"
ETIQUETES = DADES.parent / "labels"                        # caixes en format YOLO (.txt)
MASCARES = DADES.parent / "masks"                          # màscares del nòdul (PNG blanc i negre)
SORTIDA = CARPETA.parent / "check" / "transforms"          # es puja a git: és l'entregable visual
NIVELLS_CANONICS = ["none", "basic", "ultrasound"]
# Color de la caixa segons la classe: verd = benigne, vermell = maligne
COLOR_CLASSE = {0: (40, 220, 90), 1: (255, 60, 60)}


def llegir_amb_caixes(ruta):
    """Imatge (NumPy RGB) + les seves caixes en píxels + les etiquetes."""
    imatge = llegir_imatge(ruta)
    alt, ample = imatge.shape[:2]
    caixes, etiquetes = llegir_caixes_yolo(ETIQUETES / f"{ruta.stem}.txt", ample, alt)
    return imatge, caixes, etiquetes


def dibuixar_caixes(imatge, caixes, etiquetes):
    """Còpia de la imatge amb les caixes dibuixades (gruix proporcional a la mida)."""
    imatge = np.ascontiguousarray(imatge).copy()
    gruix = max(2, imatge.shape[0] // 150)
    for (x0, y0, x1, y1), etiqueta in zip(caixes, etiquetes):
        cv2.rectangle(imatge, (int(x0), int(y0)), (int(x1), int(y1)), COLOR_CLASSE[int(etiqueta)], gruix)
    return imatge


def aplicar(transform, imatge, caixes, etiquetes, normalization):
    """Aplica una transformació a la imatge I a les caixes, i ho torna dibuixat."""
    s = transform(image=imatge, bboxes=caixes, labels=etiquetes)
    return dibuixar_caixes(desnormalitzar(s["image"], normalization), s["bboxes"], s["labels"])


def quadricula(rutes, nivell, img_size, repeticions, normalization, resize_mode):
    """Una figura: files = imatges; columnes = original | validació | augmentades.
    La caixa del nòdul es dibuixa a totes (verd = benigne, vermell = maligne):
    si la transformació és correcta, la caixa ha de seguir el nòdul."""
    train_tf, val_tf = get_transforms(img_size, nivell, resize_mode, normalization, amb_caixes=True)
    columnes = 2 + repeticions
    fig, eixos = plt.subplots(len(rutes), columnes, figsize=(2.6 * columnes, 2.6 * len(rutes)), squeeze=False)
    for fila, ruta in enumerate(rutes):
        original, caixes, etiquetes = llegir_amb_caixes(ruta)
        vistes = [("original\n%dx%d" % (original.shape[1], original.shape[0]),
                   dibuixar_caixes(original, caixes, etiquetes)),
                  ("validació", aplicar(val_tf, original, caixes, etiquetes, normalization))]
        # cada crida a train_tf dona un resultat DIFERENT (l'augmentació és aleatòria)
        vistes += [(f"augmentada {k + 1}", aplicar(train_tf, original, caixes, etiquetes, normalization))
                   for k in range(repeticions)]
        for col, (titol, img) in enumerate(vistes):
            ax = eixos[fila, col]
            ax.imshow(img)
            ax.set_xticks([]), ax.set_yticks([])
            if fila == 0:
                ax.set_title(titol, fontsize=9)
        eixos[fila, 0].set_ylabel(ruta.stem[:17], fontsize=7)
    fig.suptitle(f"augment_level = {nivell} | img_size = {img_size} | {resize_mode} | normalització {normalization}")
    fig.tight_layout()
    return fig


def comprovar_tensor(ruta, img_size, normalization, resize_mode):
    """Comprova que la sortida és la que esperarà el model: tensor float
    [3, img_size, img_size] amb valors normalitzats (al voltant de 0)."""
    for nivell in NIVELLS_CANONICS:
        train_tf, val_tf = get_transforms(img_size, nivell, resize_mode, normalization)
        for nom, tf in (("train", train_tf), ("val", val_tf)):
            t = tf(image=llegir_imatge(ruta))["image"]
            assert tuple(t.shape) == (3, img_size, img_size), f"forma inesperada: {tuple(t.shape)}"
            assert t.dtype.is_floating_point, "el tensor hauria de ser float"
            print(f"  {nivell:10s} {nom:5s} forma {tuple(t.shape)}  min {t.min():6.2f}  "
                  f"max {t.max():6.2f}  mitjana {t.mean():6.2f}")


def iou(a, b):
    """Intersection over Union de dues caixes [x0, y0, x1, y1]: 1 = idèntiques, 0 = no es toquen."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    interseccio = ix * iy
    unio = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - interseccio
    return interseccio / unio


def comprovar_caixes(rutes, img_size, normalization, resize_mode):
    """Comprova NUMÈRICAMENT que les caixes es transformen igual que la imatge.

    Truc: ThyroidXL té la MÀSCARA de cada nòdul. Transformem alhora imatge,
    caixa i màscara. La màscara es mou píxel a píxel amb la imatge, així que la
    caixa que l'envolta després de transformar és la "veritat". Si la caixa
    transformada hi coincideix (IoU alta), les caixes es transformen bé.

    Què esperar: IoU ~0.97 sense augmentació (no és 1 per arrodoniments en
    escalar), una mica menys amb augmentació (en girar, la caixa es fa una mica
    més gran que el nòdul). Alarma: IoU mitjana < 0.85, o caixes perdudes.
    """
    for nivell in NIVELLS_CANONICS:
        train_tf, _ = get_transforms(img_size, nivell, resize_mode, normalization, amb_caixes=True)
        valors, perdudes = [], 0
        for ruta in rutes:
            imatge, caixes, etiquetes = llegir_amb_caixes(ruta)
            mascara = cv2.imdecode(np.fromfile(str(MASCARES / ruta.name), np.uint8), cv2.IMREAD_GRAYSCALE)
            s = train_tf(image=imatge, bboxes=caixes, labels=etiquetes, mask=mascara)
            if len(s["bboxes"]) == 0:                  # la caixa ha sortit de la imatge
                perdudes += 1
                continue
            m = s["mask"].numpy() if hasattr(s["mask"], "numpy") else s["mask"]
            valors.append(iou(list(s["bboxes"][0]), caixa_de_mascara(m)))
        print(f"  {nivell:10s} IoU caixa vs màscara: mitjana {np.mean(valors):.3f}  mínima {np.min(valors):.3f}  "
              f"| caixes perdudes: {perdudes}/{len(rutes)}")


# Ordre en què el visualitzador mostra els resultats: primer la comparativa
# (la visió general) i després una quadrícula per a cada nivell.
RESULTATS = ["comparativa_nivells.png", "quadricula_none.png",
             "quadricula_basic.png", "quadricula_ultrasound.png"]


class Visualitzador:
    """Finestra que mostra els RESULTATS de la comprovació: les quadrícules
    que l'script acaba de desar a check/transforms/, una per pantalla.

    No calcula res de nou: obre els fitxers PNG tal com s'han desat, de manera
    que el que veus a la finestra és exactament l'entregable que es puja a git.
    """

    TECLES = "←/→ resultat anterior/següent   1 comparativa   2 none   3 basic   4 ultrasound   q tancar"

    def __init__(self, fitxers):
        self.fitxers = fitxers              # llista de PNG que es poden mostrar
        self.i = 0                          # quin s'està mostrant (comencem per la comparativa)
        self.fig, self.ax = plt.subplots(figsize=(14, 9))
        self.fig.canvas.manager.set_window_title("Resultats de la comprovació de transformacions")
        # deixem una mica de marge a baix per a la llegenda de tecles
        self.fig.subplots_adjust(left=0.01, right=0.99, top=0.94, bottom=0.05)
        self.fig.text(0.5, 0.01, self.TECLES, ha="center", fontsize=9,
                      bbox=dict(facecolor="#eeeeee", edgecolor="none"))
        # Connectem la funció _tecla a l'esdeveniment "s'ha premut una tecla"
        self.fig.canvas.mpl_connect("key_press_event", self._tecla)
        self.dibuixar()

    def dibuixar(self):
        """Mostra el fitxer actual ocupant tota la finestra."""
        fitxer = self.fitxers[self.i]
        self.ax.clear()
        self.ax.imshow(plt.imread(fitxer))  # llegeix el PNG desat
        self.ax.axis("off")                 # sense eixos: és una imatge, no un gràfic
        self.ax.set_title(f"{fitxer.name}   [{self.i + 1}/{len(self.fitxers)}]", fontsize=12, fontweight="bold")
        self.fig.canvas.draw_idle()         # demana a la finestra que es torni a pintar

    def _tecla(self, event):
        """Decideix què fer segons la tecla premuda."""
        if event.key == "right":
            self.i = (self.i + 1) % len(self.fitxers)      # % fa que després de l'últim torni al primer
        elif event.key == "left":
            self.i = (self.i - 1) % len(self.fitxers)
        elif event.key in ("1", "2", "3", "4") and int(event.key) <= len(self.fitxers):
            self.i = int(event.key) - 1
        elif event.key in ("q", "escape"):
            plt.close(self.fig)
            return
        else:
            return                                         # tecla sense funció: no fem res
        self.dibuixar()


def obrir_visualitzador(carpeta):
    """Obre el visualitzador amb els resultats de `carpeta` i espera fins que es tanca."""
    fitxers = [carpeta / nom for nom in RESULTATS if (carpeta / nom).exists()]
    if not fitxers:
        print(f"No hi ha resultats per mostrar a {carpeta}")
        return None
    plt.switch_backend("TkAgg")            # de "dibuixar sense finestra" a finestra real
    # Matplotlib té dreceres de teclat pròpies (p.ex. "s" desa, ← i → mouen el
    # zoom). Les desactivem mentre el visualitzador és obert perquè no es
    # barregin amb les nostres; "q" es manté.
    sense_dreceres = {k: [] for k in plt.rcParams if k.startswith("keymap.") and k != "keymap.quit"}
    with plt.rc_context(sense_dreceres):
        visor = Visualitzador(fitxers)
        print("\nVisualitzador obert. Tecles:", Visualitzador.TECLES)
        plt.show()                         # bloqueja aquí fins que es tanca la finestra
    return visor


def main():
    p = argparse.ArgumentParser(description="Desa quadrícules d'imatges augmentades")
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--n-imatges", type=int, default=4, help="files de cada quadrícula")
    p.add_argument("--repeticions", type=int, default=4, help="versions augmentades per imatge")
    p.add_argument("--normalization", default="imagenet", choices=["imagenet", "thyroidxl", "none"])
    p.add_argument("--n-caixes", type=int, default=200,
                   help="imatges per a la comprovació numèrica de les caixes (0 = no la fa)")
    p.add_argument("--resize-mode", default="letterbox", choices=["letterbox", "stretch"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--calcular-mitjana", action="store_true",
                   help="calcula la mitjana i desviació de ThyroidXL train (normalització 'thyroidxl')")
    p.add_argument("--sense-finestra", action="store_true",
                   help="no obre el visualitzador (només desa les figures)")
    args = p.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    SORTIDA.mkdir(parents=True, exist_ok=True)
    rutes = sorted(DADES.glob("*.png"))
    print(f"Imatges de train trobades: {len(rutes)}")

    if args.calcular_mitjana:
        m, s = calcular_mitjana_std(rutes)
        print(f"ThyroidXL train (500 imatges): mitjana = {m:.3f}  desviació = {s:.3f}")

    mostra = random.sample(rutes, args.n_imatges)

    print("\nComprovació del tensor de sortida:")
    comprovar_tensor(mostra[0], args.img_size, args.normalization, args.resize_mode)

    if args.n_caixes:
        print(f"\nComprovació de les caixes ({args.n_caixes} imatges, comparant amb la màscara del nòdul):")
        comprovar_caixes(random.sample(rutes, args.n_caixes), args.img_size, args.normalization, args.resize_mode)

    for nivell in NIVELLS_CANONICS:
        fig = quadricula(mostra, nivell, args.img_size, args.repeticions, args.normalization, args.resize_mode)
        fig.savefig(SORTIDA / f"quadricula_{nivell}.png", dpi=70)
        plt.close(fig)

    # una sola imatge, els 3 nivells en columnes (4 versions de cadascun)
    original, caixes, etiquetes = llegir_amb_caixes(mostra[0])
    fig, eixos = plt.subplots(len(NIVELLS_CANONICS), 4, figsize=(11, 8.4))
    for fila, nivell in enumerate(NIVELLS_CANONICS):
        train_tf, _ = get_transforms(args.img_size, nivell, args.resize_mode, args.normalization, amb_caixes=True)
        for col in range(4):
            eixos[fila, col].imshow(aplicar(train_tf, original, caixes, etiquetes, args.normalization))
            eixos[fila, col].set_xticks([]), eixos[fila, col].set_yticks([])
        eixos[fila, 0].set_ylabel(nivell, fontsize=11)
    fig.suptitle(f"{mostra[0].stem}: 4 passades per cada nivell d'augmentació")
    fig.tight_layout()
    fig.savefig(SORTIDA / "comparativa_nivells.png", dpi=70)
    plt.close(fig)
    print(f"\nFigures desades a {SORTIDA}")

    # Per acabar, obrim una finestra amb les figures que s'acaben de desar
    if not args.sense_finestra:
        obrir_visualitzador(SORTIDA)


if __name__ == "__main__":
    main()
