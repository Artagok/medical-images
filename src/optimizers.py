"""Optimitzadors i planificadors del learning rate (scheduler).

L'OPTIMITZADOR decideix COM es mouen els pesos a cada pas, a partir dels
gradients (la "pendent" de la pèrdua). Tots fan servir el learning rate (lr):
la mida del pas. El SCHEDULER canvia el lr al llarg de l'entrenament (passos
grans al principi, petits al final per afinar).

Opcions (camps del config.yaml):

    optimizer:  sgd    descens del gradient amb moment (el clàssic)
                adam   lr adaptatiu per a cada pes
                adamw  Adam amb weight decay ben aplicat (el recomanat per defecte)
    scheduler:  none     lr fix
                cosine   escalfament (warmup) curt i després baixa en forma de cosinus fins a ~0
                plateau  divideix el lr per 10 quan la mètrica de val deixa de millorar
    backbone_lr_factor:  el backbone preentrenat aprèn amb lr * factor (p. ex. 0.1)
                         i la capa final nova amb el lr sencer. 1.0 = tot igual.

Ús (des del bucle d'entrenament):

    from optimizers import get_optimizer, get_scheduler, pas_scheduler
    optimizer = get_optimizer(model, "adamw", lr=3e-4, weight_decay=1e-4, backbone_lr_factor=0.1)
    scheduler = get_scheduler(optimizer, "cosine", epochs=20)
    for epoca in range(epochs):
        ...entrenar i validar...
        pas_scheduler(scheduler, metrica_val)    # UN cop per època, després de validar

QUINA MÈTRICA DE VAL (prioritat clínica: més recall que precisió)
L'optimitzador només baixa la pèrdua: no "sap" res de recall ni de precisió.
La prioritat clínica entra per la pèrdua (losses.py) i pel llindar
(metrics.py). L'únic punt d'aquest fitxer on compta és `plateau`, que
necessita una mètrica de val per decidir quan baixar el lr. Ha de ser LA
MATEIXA amb què es tria el millor model (checkpoint) i es fa l'early stopping:

    from metrics import especificitat_a_sensibilitat
    metrica_val = especificitat_a_sensibilitat(y_val, p_val, 0.90)   # com més alta, millor

Si es vigilés l'AUC però el model es triés per una altra mètrica, el lr
baixaria en moments que no tenen res a veure amb el que volem millorar.
`plateau_mode="min"` permet vigilar també la pèrdua de val (com més baixa, millor).
No vigilar mai la sensibilitat amb llindar 0.5: canvia molt d'una època a
l'altra sense que el model sigui millor ni pitjor (només es mouen les probabilitats).
"""

import math

import torch
import torch.nn as nn

OPTIMITZADORS = ("sgd", "adam", "adamw")
SCHEDULERS = ("none", "cosine", "plateau")


def separar_cap_i_backbone(model):
    """Separa els pesos en dos grups: la part nova ("cap") i el backbone preentrenat.

    Com es troba el backbone, segons el tipus de model:
      * detecció i segmentació de torchvision (Faster R-CNN, DeepLabV3...):
        tenen un atribut `model.backbone`; tota la resta (FPN, RPN, capçals) és "cap".
      * segmentation_models_pytorch (U-Net...): el backbone es diu `model.encoder`.
      * classificació: la cap és l'última nn.Linear (la que es va substituir per
        tenir 1 o 2 sortides). Funciona amb torchvision i amb timm.
    """
    for nom in ("backbone", "encoder"):
        part = getattr(model, nom, None)
        # a la detecció de torchvision, model.backbone = xarxa preentrenada (.body) + FPN (nova):
        # només la .body ve d'ImageNet, així que l'FPN ha d'anar amb el lr sencer
        part = getattr(part, "body", part)
        if isinstance(part, nn.Module):
            ids_backbone = {id(p) for p in part.parameters()}
            backbone = [p for p in model.parameters() if id(p) in ids_backbone and p.requires_grad]
            cap = [p for p in model.parameters() if id(p) not in ids_backbone and p.requires_grad]
            return cap, backbone

    ultima_lineal = None
    for capa in model.modules():
        if isinstance(capa, nn.Linear):
            ultima_lineal = capa
    if ultima_lineal is None:
        raise ValueError("no trobo cap capa lineal final al model")
    ids_cap = {id(p) for p in ultima_lineal.parameters()}
    cap = [p for p in model.parameters() if id(p) in ids_cap and p.requires_grad]
    backbone = [p for p in model.parameters() if id(p) not in ids_cap and p.requires_grad]
    return cap, backbone


def _grups_de_parametres(model, lr, weight_decay, backbone_lr_factor):
    """Prepara els grups de pesos amb el seu lr i el seu weight decay.

    Dues regles:
      1. Backbone amb lr més petit (backbone_lr_factor): ja ve entrenat amb
         ImageNet i només cal retocar-lo; la capa final és nova i ha
         d'aprendre des de zero, així que va amb el lr sencer.
      2. Sense weight decay als biaixos ni a les capes de normalització
         (paràmetres d'1 dimensió): és la pràctica estàndard; frenar-los no
         ajuda i pot perjudicar.
    """
    if backbone_lr_factor == 1.0:
        # mateix lr per a tot: no cal saber on acaba el backbone (serveix per a qualsevol model)
        cap, backbone = [p for p in model.parameters() if p.requires_grad], []
    else:
        cap, backbone = separar_cap_i_backbone(model)
    grups = []
    for params, lr_grup in ((backbone, lr * backbone_lr_factor), (cap, lr)):
        amb_decay = [p for p in params if p.ndim > 1]      # pesos de convolucions i lineals
        sense_decay = [p for p in params if p.ndim <= 1]   # biaixos i BatchNorm
        if amb_decay:
            grups.append({"params": amb_decay, "lr": lr_grup, "weight_decay": weight_decay})
        if sense_decay:
            grups.append({"params": sense_decay, "lr": lr_grup, "weight_decay": 0.0})
    return grups


def get_optimizer(model, nom="adamw", lr=3e-4, weight_decay=1e-4, backbone_lr_factor=1.0, momentum=0.9):
    """Retorna l'optimitzador (camp `optimizer` del config.yaml).

    lr: mida del pas. Valors típics per a fine-tuning: adam/adamw 1e-4 a 1e-3; sgd 1e-3 a 1e-2.
    weight_decay: "fre" que empeny els pesos cap a 0 per evitar que es facin
        massa grans (regularització). adamw 1e-4 a 5e-2; sgd ~1e-4.
    momentum (només sgd): fracció de la velocitat anterior que es conserva (0.9 = estàndard).
    """
    if nom not in OPTIMITZADORS:
        raise ValueError(f"optimizer desconegut: {nom!r}. Opcions: {OPTIMITZADORS}")
    grups = _grups_de_parametres(model, lr, weight_decay, backbone_lr_factor)
    if nom == "sgd":
        # nesterov: variant del moment que "mira endavant" abans de corregir; sol anar una mica millor
        return torch.optim.SGD(grups, lr=lr, momentum=momentum, nesterov=True)
    if nom == "adam":
        # Atenció: a Adam, el weight_decay es barreja amb el gradient i queda
        # "diluït" pel lr adaptatiu. Per això existeix AdamW.
        return torch.optim.Adam(grups, lr=lr)
    return torch.optim.AdamW(grups, lr=lr)


def get_scheduler(optimizer, nom="none", epochs=20, warmup_epochs=1, plateau_patience=2, plateau_mode="max"):
    """Retorna el scheduler del lr (camp `scheduler` del config.yaml), o None.

    cosine: les primeres `warmup_epochs` el lr puja de 10 % a 100 % (escalfament:
        evita que els primers passos, amb la capa final encara aleatòria,
        desfacin el que el backbone ja sabia); després baixa suaument fins a ~0.
    plateau: si la mètrica de val no millora en `plateau_patience` èpoques, lr / 10.
    plateau_mode: "max" si la mètrica vigilada és millor com més alta
        (especificitat a sensibilitat fixa, AUC); "min" si és la pèrdua de val.
    """
    if nom not in SCHEDULERS:
        raise ValueError(f"scheduler desconegut: {nom!r}. Opcions: {SCHEDULERS}")
    if plateau_mode not in ("max", "min"):
        raise ValueError(f"plateau_mode desconegut: {plateau_mode!r} (opcions: max, min)")
    if nom == "none":
        return None
    if nom == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode=plateau_mode, factor=0.1,
                                                          patience=plateau_patience)

    # cosine amb warmup, com una sola funció: multiplicador del lr segons l'època
    def multiplicador(epoca):
        if epoca < warmup_epochs:
            return 0.1 + 0.9 * epoca / warmup_epochs           # 0.1 -> 1.0 en línia recta
        progres = (epoca - warmup_epochs) / max(1, epochs - warmup_epochs)
        return 0.5 * (1 + math.cos(math.pi * progres))          # 1.0 -> 0.0 en forma de cosinus
    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplicador)


def pas_scheduler(scheduler, metrica_val=None):
    """Avança el scheduler UN cop per època, després de validar.
    `plateau` necessita la mètrica de val (la mateixa del checkpoint, vegeu
    dalt de tot); els altres l'ignoren."""
    if scheduler is None:
        return
    if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
        if metrica_val is None or math.isnan(metrica_val):
            # sense mètrica (p. ex. val sense malignes en una prova curta) no es pot
            # decidir: millor no tocar el lr que comptar-ho com "no ha millorat"
            return
        scheduler.step(metrica_val)
    else:
        scheduler.step()


def lr_actual(optimizer):
    """El lr del grup amb el lr més gran (la capa final), per mostrar-lo als logs."""
    return max(g["lr"] for g in optimizer.param_groups)
