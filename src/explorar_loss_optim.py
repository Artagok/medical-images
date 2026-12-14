"""Exploració de funcions de pèrdua i optimitzadors. Genera figures a check/loss_optim/.

Tres parts (es poden executar per separat amb --part):

  corbes    Figures teòriques, sense entrenar res (segons):
              * com penalitza cada pèrdua una predicció segons la seva confiança
              * el camí de SGD, SGD+moment i Adam en una "vall" de prova
              * com evoluciona el lr amb cada scheduler
  lr        LR finder (~3 min amb CPU): prova lr cada cop més grans durant
            ~100 lots i mostra a partir de quin lr el model aprèn i quan "explota".
  comparar  Entrenaments curts (subconjunt petit, 2 èpoques) per comparar
            optimitzadors i pèrdues (~30 min amb CPU). Resultats ORIENTATIUS:
            amb poques dades, les diferències petites poden ser soroll.

Banc de proves: fa servir els esborranys locals dataset.py / model.py de
src/ i el transforms.py de la fase 3.

Executar (des de l'arrel del repo, entorn medical-images):
    python src/explorar_loss_optim.py --part corbes
    python src/explorar_loss_optim.py --part lr
    python src/explorar_loss_optim.py --part comparar
"""

import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                     # només desa figures, no obre finestres
import matplotlib.pyplot as plt            # noqa: E402
import numpy as np                         # noqa: E402
import torch                               # noqa: E402
import torch.nn.functional as F            # noqa: E402

from losses import get_criterion, probabilitat_maligne, sortides_model  # noqa: E402
from optimizers import get_optimizer, get_scheduler, lr_actual, pas_scheduler  # noqa: E402

CARPETA = Path(__file__).resolve().parent
SORTIDA = CARPETA.parent / "check" / "loss_optim"
COLORS = {"ce": "#1f6f8b", "weighted_ce": "#d0743c", "label_smoothing": "#7a5c99",
          "bce": "#2f7d4f", "focal": "#b8323b"}


# ---------------------------------------------------------------- 1. CORBES
def figura_perdues():
    """Pèrdua d'UNA imatge segons la probabilitat que el model dona a la classe correcta.

    Eix x: p = confiança en la resposta correcta (0 = segur i equivocat, 1 = segur i encertat).
    Llegir-la: com més alta la corba a l'esquerra, més "castiga" els errors.
    """
    p = np.linspace(0.01, 0.99, 300)
    ce = -np.log(p)
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.6))

    a.plot(p, ce, color=COLORS["ce"], lw=2.5, label="CE (referència)")
    a.plot(p, 1.92 * ce, color=COLORS["weighted_ce"], lw=2, label="weighted CE, imatge MALIGNA (x1.92)")
    a.plot(p, 0.68 * ce, color=COLORS["weighted_ce"], lw=2, ls="--", label="weighted CE, imatge BENIGNA (x0.68)")
    e = 0.05 / 2                                            # label smoothing 0.05 amb 2 classes
    a.plot(p, -(1 - e) * np.log(p) - e * np.log(1 - p), color=COLORS["label_smoothing"], lw=2,
           label="label smoothing 0.05")
    a.set_title("Pèrdues amb 2 sortides (softmax)")
    for gamma, estil in ((1, ":"), (2, "-"), (5, "--")):
        b.plot(p, (1 - p) ** gamma * ce, color=COLORS["focal"], lw=2, ls=estil, label=f"focal γ={gamma}")
    b.plot(p, ce, color=COLORS["ce"], lw=2.5, alpha=.5, label="CE / BCE (γ=0)")
    b.axvspan(0.7, 1, color="#999", alpha=.12)
    b.text(0.85, 3.6, "casos fàcils:\nla focal els\ngairebé ignora", ha="center", fontsize=9)
    b.set_title("Focal loss: rebaixa els casos fàcils")
    for ax in (a, b):
        ax.set_xlabel("p = probabilitat que el model dona a la classe CORRECTA")
        ax.set_ylabel("pèrdua d'aquesta imatge")
        ax.set_ylim(0, 4.6)
        ax.grid(alpha=.3)
        ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(SORTIDA / "1_perdues.png", dpi=110)
    plt.close(fig)


def figura_optimitzadors():
    """Camí de 3 optimitzadors en una funció de prova en forma de vall estreta i allargada.

    És una caricatura en 2 dimensions (el model real en té 4 milions), però
    mostra el comportament típic: SGD sol fa ziga-zaga; el moment agafa
    velocitat pel fons de la vall; Adam ajusta el pas de cada direcció.
    """
    def f(w):                                               # vall: molt costeruda en y, plana en x
        return 0.05 * w[0] ** 2 + 2.0 * w[1] ** 2

    configs = [("SGD", lambda p: torch.optim.SGD(p, lr=0.45), "#888888"),
               ("SGD + moment 0.8", lambda p: torch.optim.SGD(p, lr=0.1, momentum=0.8), COLORS["ce"]),
               ("Adam", lambda p: torch.optim.Adam(p, lr=0.3), COLORS["weighted_ce"])]
    xs, ys = np.meshgrid(np.linspace(-11, 2, 200), np.linspace(-3, 3, 200))
    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.contour(xs, ys, 0.05 * xs ** 2 + 2 * ys ** 2, levels=18, colors="#bbbbbb", linewidths=.7)
    for nom, crear, color in configs:
        w = torch.tensor([-10.0, 2.5], requires_grad=True)
        opt = crear([w])
        cami = [w.detach().clone().numpy()]
        for _ in range(40):                                 # 40 passos per a cadascun
            opt.zero_grad()
            f(w).backward()
            opt.step()
            cami.append(w.detach().clone().numpy())
        cami = np.array(cami)
        ax.plot(cami[:, 0], cami[:, 1], "o-", ms=3, lw=1.5, color=color,
                label=f"{nom}  (pèrdua final {f(torch.tensor(cami[-1])):.3f})")
    ax.plot(0, 0, "*", ms=16, color="#2f7d4f", label="mínim (objectiu)")
    ax.plot(-10, 2.5, "s", ms=8, color="black", label="inici")
    ax.set_xlabel("pes 1"), ax.set_ylabel("pes 2")
    ax.set_title("40 passos de cada optimitzador en una vall estreta (corbes de nivell = pèrdua)")
    ax.legend(fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(SORTIDA / "2_optimitzadors_vall.png", dpi=110)
    plt.close(fig)


def figura_schedulers(epochs=20):
    """Evolució del lr durant 20 èpoques amb cada scheduler (lr inicial 3e-4)."""
    fig, ax = plt.subplots(figsize=(9, 4))
    for nom, color in (("none", "#888888"), ("cosine", COLORS["ce"]), ("plateau", COLORS["weighted_ce"])):
        opt = torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=3e-4)
        sch = get_scheduler(opt, nom, epochs=epochs)
        # per a plateau simulem una AUC que puja fins a l'època 8 i després s'estanca
        aucs = [0.80 + 0.01 * min(e, 8) for e in range(epochs)]
        lrs = []
        for e in range(epochs):
            lrs.append(lr_actual(opt))
            opt.step()                            # (a l'entrenament real, aquí hi aniria tota l'època)
            pas_scheduler(sch, aucs[e])
        ax.step(range(1, epochs + 1), lrs, where="post", lw=2, color=color, label=nom)
    ax.set_yscale("log")
    ax.set_xlabel("època"), ax.set_ylabel("learning rate (escala log)")
    ax.set_title("Com canvia el lr amb cada scheduler\n(plateau: simulació amb l'AUC estancada a partir de l'època 8)")
    ax.grid(alpha=.3), ax.legend()
    fig.tight_layout()
    fig.savefig(SORTIDA / "3_schedulers.png", dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------- dades (banc de proves)
def preparar_dades(n_train, n_val, batch_size, seed=42):
    """Subconjunt petit de train i val (per pacient, del split local) i els seus loaders."""
    from dataset import get_dataloaders, load_split
    from transforms import get_transforms
    df_train, df_val, _ = load_split()
    df_train = df_train.sample(n=min(n_train, len(df_train)), random_state=seed).reset_index(drop=True)
    df_val = df_val.sample(n=min(n_val, len(df_val)), random_state=seed).reset_index(drop=True)
    loaders = get_dataloaders(df_train, df_val, batch_size, get_transforms(224, "basic"))
    return df_train, df_val, loaders


def nou_model(sortides, seed=42):
    from model import build_model
    torch.manual_seed(seed)                       # mateix punt de partida per a totes les proves
    return build_model("torchvision", "mobilenet_v3_large", num_classes=sortides, pretrained=True)


# ---------------------------------------------------------------- 2. LR FINDER
def lr_finder(n_lots=150, lr_min=1e-5, lr_max=1e-1, ignorar=10):
    """LR range test (Leslie Smith, 2015): a cada lot es multiplica el lr per
    un factor fix, de lr_min a lr_max, i s'apunta la pèrdua.

    Com llegir el gràfic: al principi (lr massa petit) la pèrdua no es mou; després
    baixa (el model aprèn); al final s'enfila (lr massa gran: "explota").
    Un bon lr és ~10 vegades MÉS PETIT que el punt on la pèrdua és mínima.
    """
    df_train, _, (train_loader, _) = preparar_dades(n_lots * 16, 16, 16)
    model = nou_model(2)
    criterion = get_criterion("weighted_ce", etiquetes_train=df_train["label"])
    optimizer = get_optimizer(model, "adamw", lr=lr_min, weight_decay=1e-4)
    factor = (lr_max / lr_min) ** (1 / (n_lots - 1))
    lrs, perdues, mitjana, millor = [], [], 0.0, np.inf
    model.train()
    for k, (x, y) in enumerate(train_loader):
        if k >= n_lots:
            break
        lr = lr_min * factor ** k
        for g in optimizer.param_groups:
            g["lr"] = lr
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        # mitjana mòbil exponencial: la pèrdua d'un sol lot és molt sorollosa.
        # El "/ (1 - 0.9 ** (k + 1))" corregeix que al principi la mitjana parteix de 0.
        mitjana = 0.9 * mitjana + 0.1 * loss.item()
        suau = mitjana / (1 - 0.9 ** (k + 1))
        lrs.append(lr), perdues.append(suau)
        if k >= ignorar:
            millor = min(millor, suau)
        if k % 20 == 0:
            print(f"  lot {k:3d}  lr {lr:.1e}  loss {suau:.3f}", flush=True)
        if k > ignorar and suau > 4 * millor:        # ha explotat: no cal continuar
            break
    # els primers lots no compten: la mitjana encara no és fiable
    lr_minim = lrs[ignorar + int(np.argmin(perdues[ignorar:]))]
    fig, ax = plt.subplots(figsize=(9, 4.3))
    ax.plot(lrs, perdues, lw=2, color=COLORS["ce"])
    ax.axvline(lr_minim, color=COLORS["focal"], ls="--", label=f"pèrdua mínima: lr = {lr_minim:.0e}")
    ax.axvspan(lr_minim / 30, lr_minim / 3, color=COLORS["weighted_ce"], alpha=.18,
               label=f"zona recomanada: {lr_minim / 30:.0e} – {lr_minim / 3:.0e}")
    ax.set_xscale("log")
    ax.set_xlabel("learning rate (escala log)"), ax.set_ylabel("pèrdua (mitjana mòbil)")
    ax.set_title("LR finder: AdamW + weighted CE, mobilenet_v3_large preentrenat")
    ax.grid(alpha=.3), ax.legend()
    fig.tight_layout()
    fig.savefig(SORTIDA / "4_lr_finder.png", dpi=110)
    plt.close(fig)
    print(f"Pèrdua mínima a lr = {lr_minim:.1e}  ->  zona recomanada {lr_minim / 30:.0e} – {lr_minim / 3:.0e}")


# ---------------------------------------------------------------- 3. COMPARAR
def entrenar_curt(loss, optim, lr, loaders, df_train, epochs, backbone_lr_factor=1.0):
    """Entrenament curt amb una combinació. Retorna la història per època."""
    from sklearn.metrics import roc_auc_score
    train_loader, val_loader = loaders
    model = nou_model(sortides_model(loss))
    criterion = get_criterion(loss, etiquetes_train=df_train["label"])
    optimizer = get_optimizer(model, optim, lr=lr, weight_decay=1e-4, backbone_lr_factor=backbone_lr_factor)
    hist = {"train_loss": [], "val_auc": [], "sensibilitat": [], "especificitat": []}
    for _ in range(epochs):
        model.train()
        perdues = []
        for x, y in train_loader:
            optimizer.zero_grad()
            loss_lot = criterion(model(x), y)
            loss_lot.backward()
            optimizer.step()
            perdues.append(loss_lot.item())
        model.eval()
        ys, ps = [], []
        with torch.no_grad():
            for x, y in val_loader:
                ys.append(y), ps.append(probabilitat_maligne(model(x)))
        y, p = torch.cat(ys).numpy(), torch.cat(ps).numpy()
        pred = p >= 0.5                                    # llindar provisional
        hist["train_loss"].append(float(np.mean(perdues)))
        hist["val_auc"].append(float(roc_auc_score(y, p)))
        hist["sensibilitat"].append(float(pred[y == 1].mean()))    # % de malignes detectats
        hist["especificitat"].append(float((~pred[y == 0]).mean()))  # % de benignes ben classificats
    return hist


def comparar(n_train=960, n_val=480, epochs=2):
    df_train, df_val, loaders = preparar_dades(n_train, n_val, 16)
    print(f"Subconjunt: train {len(df_train)} imatges ({df_train['label'].mean():.0%} malignes), "
          f"val {len(df_val)} ({df_val['label'].mean():.0%} malignes), {epochs} èpoques\n")
    experiments = {
        # A) optimitzadors, tots amb weighted_ce
        "optim": [("SGD (lr 1e-2)", "weighted_ce", "sgd", 1e-2, 1.0),
                  ("Adam (lr 3e-4)", "weighted_ce", "adam", 3e-4, 1.0),
                  ("AdamW (lr 3e-4)", "weighted_ce", "adamw", 3e-4, 1.0),
                  ("AdamW + backbone x0.1 (lr 1e-3)", "weighted_ce", "adamw", 1e-3, 0.1)],
        # B) pèrdues, totes amb AdamW 3e-4
        "loss": [("ce", "ce", "adamw", 3e-4, 1.0),
                 ("weighted_ce", "weighted_ce", "adamw", 3e-4, 1.0),
                 ("label_smoothing", "label_smoothing", "adamw", 3e-4, 1.0),
                 ("bce (pos_weight)", "bce", "adamw", 3e-4, 1.0),
                 ("focal (γ=2)", "focal", "adamw", 3e-4, 1.0)],
    }
    resultats = {}
    for grup, llista in experiments.items():
        for nom, loss, optim, lr, factor in llista:
            inici = time.time()
            h = entrenar_curt(loss, optim, lr, loaders, df_train, epochs, factor)
            resultats[f"{grup}|{nom}"] = h
            print(f"[{grup:5s}] {nom:34s} AUC {h['val_auc'][-1]:.3f}  sens {h['sensibilitat'][-1]:.2f}  "
                  f"espec {h['especificitat'][-1]:.2f}  ({time.time() - inici:.0f} s)", flush=True)
            (SORTIDA / "comparacio.json").write_text(json.dumps(resultats, indent=1), encoding="utf-8")
    figura_comparacio(resultats, epochs)


def figura_comparacio(resultats, epochs):
    """Barres de l'última època: AUC, sensibilitat i especificitat per a cada combinació."""
    fig, eixos = plt.subplots(1, 2, figsize=(13, 5))
    for ax, grup, titol in ((eixos[0], "optim", "A) Optimitzadors (pèrdua: weighted CE)"),
                            (eixos[1], "loss", "B) Pèrdues (optimitzador: AdamW 3e-4)")):
        noms = [k.split("|")[1] for k in resultats if k.startswith(grup)]
        if not noms:
            continue
        x = np.arange(len(noms))
        for j, (metrica, color) in enumerate((("val_auc", COLORS["ce"]), ("sensibilitat", COLORS["focal"]),
                                              ("especificitat", COLORS["bce"]))):
            vals = [resultats[f"{grup}|{n}"][metrica][-1] for n in noms]
            barres = ax.bar(x + (j - 1) * 0.27, vals, 0.27, color=color, label=metrica)
            ax.bar_label(barres, fmt="%.2f", fontsize=7.5, padding=1)
        ax.set_xticks(x, noms, rotation=20, ha="right", fontsize=9)
        ax.set_ylim(0, 1.08), ax.set_title(titol), ax.grid(axis="y", alpha=.3)
        ax.legend(fontsize=8.5, loc="lower right")
    fig.suptitle(f"Entrenaments curts ({epochs} èpoques, subconjunt petit) — resultats orientatius; "
                 f"sensibilitat/especificitat amb llindar 0.5")
    fig.tight_layout()
    fig.savefig(SORTIDA / "5_comparacio.png", dpi=110)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description="Explora funcions de pèrdua i optimitzadors")
    p.add_argument("--part", choices=["corbes", "lr", "comparar", "tot"], default="corbes")
    p.add_argument("--epochs", type=int, default=2, help="èpoques de cada entrenament de --part comparar")
    args = p.parse_args()
    SORTIDA.mkdir(exist_ok=True)
    if args.part in ("corbes", "tot"):
        figura_perdues(), figura_optimitzadors(), figura_schedulers()
        print("Figures teòriques desades.")
    if args.part in ("lr", "tot"):
        lr_finder()
    if args.part in ("comparar", "tot"):
        comparar(epochs=args.epochs)
    print(f"Resultats a {SORTIDA}")


if __name__ == "__main__":
    main()
