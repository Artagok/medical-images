# Codi del projecte (`src/`)

Les **transformacions** que rep cada imatge de ThyroidXL abans d'entrar al model, i una **comprovació visual** per veure que tenen sentit.

## Entregables

| Fitxer | Què és |
| `transforms.py` | `get_transforms(img_size, augment_level)` retorna `(train_transform, val_transform)`. També inclou `llegir_imatge()` i altres utilitats |
| `comprovar_transforms.py` | Genera les imatges de comprovació i verifica la forma del tensor de sortida |
| `check/transforms/*.png` | **Imatges de comprovació**: una quadrícula per nivell i una comparativa dels 3 nivells |
| `requirements.txt` (arrel del repo) | Dependències, incloses les opcionals de cada model |

## Com s'utilitza des de `dataset.py` (fase 1)

```python
from transforms import get_transforms, llegir_imatge

train_tf, val_tf = get_transforms(img_size=224, augment_level="basic")   # valors del config.yaml

imatge = llegir_imatge(ruta)                 # NumPy [H, W, 3] uint8, RGB
tensor = train_tf(image=imatge)["image"]     # tensor float [3, 224, 224] (a val, val_tf)
```

## Detecció: transformar també les caixes

Amb `amb_caixes=True`, la caixa del nòdul rep **exactament les mateixes** transformacions geomètriques que la imatge: escalat, volteig, gir, desplaçament i farcit negre. Les fotomètriques (brillantor, soroll...) no afecten les caixes.

```python
from transforms import get_transforms, llegir_imatge, llegir_caixes_yolo

train_tf, val_tf = get_transforms(img_size=640, augment_level="basic",
                                  normalization="none", amb_caixes=True)
imatge = llegir_imatge(ruta_png)
caixes, etiquetes = llegir_caixes_yolo(ruta_txt, imatge.shape[1], imatge.shape[0])  # píxels [x0, y0, x1, y1]
s = train_tf(image=imatge, bboxes=caixes, labels=etiquetes)
tensor, caixes_noves = s["image"], s["bboxes"]
etiquetes = [int(e) for e in s["labels"]]          # Albumentations les retorna com a decimals
```

- `normalization="none"` deixa els píxels entre 0 i 1. És el que esperen els detectors de torchvision, que ja normalitzen per dins. Per a un classificador, cal continuar fent servir `imagenet`.
- **Gir de les caixes amb `rotate_method="ellipse"`:** en girar, la caixa nova es calcula a partir de l'el·lipse inscrita i no de les cantonades. Comparat amb la màscara, l'IoU és de 0,95, contra 0,87 amb el mètode per defecte.
- Si després de transformar en queda visible menys d'un 30 %, la caixa s'elimina (`min_visibility=0.3`). Amb els moviments suaus que fem no passa: 0 de 200.
- **Comprovació:** `comprovar_transforms.py` dibuixa les caixes a les quadrícules (verd = benigne, vermell = maligne). També calcula l'IoU entre la caixa transformada i la caixa de la **màscara** transformada:

| nivell | IoU mitjana (224 px) | IoU mitjana (640 px) | caixes perdudes |
|---|---|---|---|
| none | 0,945 | 0,972 | 0 |
| basic | 0,937 | 0,957 | 0 |
| ultrasound | 0,936 | 0,955 | 0 |

L'IoU no és exactament 1 per dues raons:
- la caixa de l'etiqueta no envolta la màscara al píxel (a l'original, l'IoU ja és de 0,987);
- en escalar hi ha arrodoniments, que pesen més com més petita és la imatge.

## Què fa cada transformació, i per què

Cada imatge passa per aquests passos, en aquest ordre:

1. **Escalar mantenint la proporció.** El costat llarg passa a fer `img_size`. Les imatges originals tenen mides diferents (sobretot 727×532) i la xarxa les necessita totes iguals.
2. **Augmentar**, només a train. Són canvis aleatoris perquè el model no memoritzi imatges concretes.
3. **Omplir amb negre** fins a fer un quadrat (*letterbox*). No estirem la imatge perquè el nòdul es deformaria, i **la forma del nòdul és un criteri diagnòstic** (TI-RADS: "més alt que ample" és sospitós).
4. **Normalitzar.** Per defecte amb la mitjana i la desviació d'ImageNet, perquè el backbone serà preentrenat amb aquestes dades.
5. **Passar a tensor.** El resultat és `[3, img_size, img_size]`.

La validació fa els passos 1, 3, 4 i 5, **sense augmentació**, perquè volem avaluar les imatges tal com són.

### Nivells d'augmentació (`augment_level` del config.yaml)

| Nivell | Què fa | Per què |
| `none` | Res | Serveix de referència per comparar |
| `basic` | Brillantor i contrast ±20 %, volteig horitzontal, zoom ±10 %, desplaçament ±5 % i gir ±10° | Imita les petites variacions de guany i de posició de la sonda |
| `ultrasound` | El que fa `basic`, més soroll *speckle*, desenfocament, gamma, CLAHE, menys resolució i atenuació amb la profunditat | Imita les diferències entre ecògrafs i hospitals. Pensant en el test extern amb TN3K |

**Què no fem, a propòsit:**
- **Volteig vertical:** la pell sempre és a dalt.
- **Girs grans i deformacions:** canvien la forma i el marge del nòdul.
- **Tapar trossos de la imatge:** podríem tapar el nòdul.
- **Canvis de color:** les ecografies són en grisos.

### Augmentació en avaluar (TTA)

`get_tta_transforms(img_size)` retorna dues transformacions sense atzar: la imatge tal qual i la imatge voltejada horitzontalment. En avaluar, es prediuen totes dues i es fa la mitjana de les probabilitats:

```python
tta = get_tta_transforms(224)
probs = [probabilitat_maligne(model(tf(image=imatge)["image"][None])) for tf in tta]
p = torch.stack(probs).mean(dim=0)
```

- **Per què:** la mitjana té menys soroll que una sola predicció, i hi ha menys malignes que quedin per sota del llindar «per poc». No fa el model més sensible per si sol.
- **Compte:** si es fa servir a test, també s'ha de fer servir a validació en triar el llindar.
- **Microcalcificacions:** el desenfocament i la baixada de resolució del nivell `ultrasound` poden esborrar aquest signe de malignitat. Si la sensibilitat surt pitjor que amb `basic`, són les primeres a treure.

### Com s'ha comprovat
`comprovar_transforms.py` mostra 4 imatges reals amb 4 versions augmentades de cadascuna. Gràcies a aquesta comprovació es van trobar i corregir dos errors:
- **El farcit negre es tornava gris quan s'aclaria la imatge.** Ara l'augmentació s'aplica abans del farcit.
- **El soroll speckle inicial era massa fort.** S'ha reduït a ±8 %.

També es comprova que el tensor de sortida té la forma correcta en els 3 nivells.

## Com executar-ho

Des de l'arrel del repo, amb l'entorn de l'equip:

```bash
conda activate medical-images
pip install -r requirements.txt
python src/comprovar_transforms.py
```

Les imatges es guarden a `check/transforms/`. Opcions útils:
- `--img-size 384`: genera les imatges a una altra mida.
- `--n-imatges 6`: posa més files a cada quadrícula.
- `--normalization thyroidxl`: fa servir la normalització pròpia.
- `--calcular-mitjana`: recalcula la mitjana i la desviació de ThyroidXL.
- `--sense-finestra`: només desa les figures, sense obrir el visualitzador.

### Visualitzador
Quan acaba de desar les figures, l'script obre una finestra amb els resultats, és a dir, les quadrícules de `check/transforms/`, una per pantalla. Abans de fer servir el teclat, fes clic a la finestra.

| Tecla | Què fa |
|---|---|
| ← / → | Resultat anterior o següent |
| 1 | `comparativa_nivells` |
| 2 / 3 / 4 | Quadrícula del nivell `none`, `basic` o `ultrasound` |
| q / Esc | Tanca la finestra |

El dataset ha d'estar a `datasets/ThyroidXL/train/images/`.

## Mètriques (classificació i detecció)

Fitxers:
- `metrics.py`: les mètriques, independents del detector.
- `comprovar_metrics.py`: les comprova amb detectors simulats sobre caixes reals de ThyroidXL.

```python
from metrics import evaluate_predictions, triar_llindar, evaluate_detections

# Classificació (signatura acordada; compute_metrics és el mateix)
llindar = triar_llindar(y_val, p_val, sensibilitat_minima=0.90)   # a VALIDACIÓ (criteri per defecte: sensibilitat)
m = evaluate_predictions(y_test, p_test, threshold=llindar)       # a TEST
# -> auc, sensibilitat, especificitat, vpp, vpn, f1, f2, accuracy, balanced_accuracy, vp/fn/fp/vn

# Detecció (llista d'un diccionari per imatge: boxes, scores, labels)
d = evaluate_detections(prediccions, objectius, threshold=llindar)
# -> det_map_50, det_map, det_map_50_nodul, det_localitzacio, det_iou_mitjana, img_auc, img_sensibilitat...
```

| Mètrica | Què respon |
|---|---|
| `det_map_50` | La mètrica estàndard de detecció (COCO, amb `torchmetrics`): troba el nòdul **i** n'encerta la classe? |
| `det_map` | El mateix, però més exigent amb la precisió de la caixa (IoU de 0,5 a 0,95) |
| `det_map_50_nodul` | Troba el nòdul, sense mirar si és benigne o maligne? |
| `det_localitzacio` | En quin % d'imatges la caixa més segura toca el nòdul (IoU ≥ 0,5)? |
| `img_auc`, `img_sensibilitat`... | El detector fent de classificador: probabilitat de maligne per imatge = la confiança més alta entre les caixes «maligne». **Es pot comparar directament amb el classificador** |

### Prioritat clínica: més recall que precisió

Comentari de la presentació de mig curs: un **fals negatiu** (càncer no detectat) és molt pitjor que un **fals positiu** (punció innecessària). Per tant, ens interessa més la sensibilitat (recall) que la precisió (VPP). Però el recall sol no pot ser l'objectiu: dir sempre «maligne» dona recall 1. L'objectiu té dues parts: **sensibilitat ≥ un mínim i, amb aquesta condició, la màxima especificitat**.

```python
from metrics import (triar_llindar, especificitat_a_sensibilitat, agregar_per_pacient,
                     interval_confianca, baselines_trivials, avaluar_tirads)

# Durant l'entrenament, a cada època (per triar el millor model i per al scheduler plateau)
metrica_val = especificitat_a_sensibilitat(y_val, p_val, 0.90)

# Avaluació per pacient: el llindar es tria amb les probabilitats per pacient de VALIDACIÓ
yv, pv, _ = agregar_per_pacient(y_val, p_val, pacients_val)       # màxim de les imatges de cada pacient
yt, pt, _ = agregar_per_pacient(y_test, p_test, pacients_test)
m_pacient = evaluate_predictions(yt, pt, triar_llindar(yv, pv))

ic = interval_confianca(y_test, p_test, llindar, pacients=pacients_test)   # {"sensibilitat": (0.84, 0.95), ...}
terra = baselines_trivials(y_test)                 # sempre benigne / sempre maligne
radioleg = avaluar_tirads(y_test, tirads_test, tall=4)   # TI-RADS >= 4 = sospitós
```

| Funció | Què respon |
|---|---|
| `triar_llindar` | Quin llindar garanteix la sensibilitat mínima amb els mínims falsos positius? Ara és el criteri **per defecte** (abans era Youden, que tracta els dos errors igual) |
| `f2` (a `evaluate_predictions`) | Com l'F1, però el recall hi compta el doble que la precisió |
| `especificitat_a_sensibilitat` | Si exigim detectar el 90 % dels malignes, quin % de benignes encertem? Un sol número per **comparar models** (l'AUC fa la mitjana de tota la corba, també de la zona que no farem servir) |
| `agregar_per_pacient` | Les mètriques per pacient: n'hi ha prou que una imatge surti sospitosa. És com es decideix a la clínica i com ho reporta l'article de ThyroidXL |
| `interval_confianca` | Quant de soroll té cada mètrica (bootstrap). Amb `pacients=`, remostreja pacients sencers |
| `baselines_trivials` | El terra: «sempre benigne» té accuracy 0,74 i sensibilitat 0 |
| `avaluar_tirads` | La baseline clínica: el TI-RADS del radiòleg sobre les mateixes imatges |

**Què necessitem del `train.py`** (el fa un altre membre de l'equip):
- que desi, de validació i de test, l'etiqueta, la probabilitat de maligne i l'**identificador de pacient** de cada imatge;
- que triï la millor època amb `especificitat_a_sensibilitat` (o que la registri a l'historial al costat de l'AUC);
- que no reporti sensibilitat amb llindar 0,5: canvia molt d'una època a l'altra sense que el model sigui millor.

**Baselines** amb què comparar (taula final):
1. `baselines_trivials`.
2. El nostre model més simple, sense augmentació ni pesos.
3. L'article de ThyroidXL (MICCAI 2025), mateix dataset. **Xifres pendents de verificar al PDF.**
4. `avaluar_tirads`: cal llegir el camp `TIRADS` de `train_annotations.json` (feina del `dataset.py`).

**Figures** (cada funció retorna la figura i, amb `ruta=`, la desa en PNG):

| Funció | Què mostra |
|---|---|
| `figura_llindar(y, p, llindar)` | Sensibilitat, especificitat i precisió segons el llindar: el compromís recall / precisió, amb el llindar triat marcat |
| `figura_roc({nom: (y, p)}, llindars={nom: t})` | Corbes ROC de diversos models a la mateixa gràfica (classificador vs detector), amb el punt de treball de cada llindar |
| `figura_matriu_confusio(evaluate_predictions(...))` | VP, FN, FP i VN, amb el % de cada fila (la diagonal és la sensibilitat i l'especificitat) |
| `figura_precisio_recall(prediccions, objectius)` | La corba que hi ha darrere del mAP@0.5, per a benigne, maligne i «nòdul» sense classe |
| `figura_corbes_entrenament(history)` | Train vs val per a cada mètrica de la història, amb la millor època marcada |

Hi ha exemples, fets amb dades **simulades**, a `check/metrics/`. Es generen amb `python src/comprovar_metrics.py`.

Amb torchvision, les etiquetes són 1 = benigne i 2 = maligne (el 0 és el fons): `etiqueta_maligne=2`. Per avaluar, el llindar de confiança del detector ha de ser molt baix (`box_score_thresh=0.001` a torchvision, `conf=0.001` a YOLO).

## Funcions de pèrdua i optimitzadors

Fitxers:
- `losses.py`: `get_criterion()`, `sortides_model()`, `probabilitat_maligne()`.
- `optimizers.py`: `get_optimizer()`, `get_scheduler()`, `pas_scheduler()`.
- `explorar_loss_optim.py`: genera les figures i les proves de `check/loss_optim/`.

Es poden fer servir des de qualsevol bucle d'entrenament:

```python
from losses import get_criterion, sortides_model, probabilitat_maligne
from optimizers import get_optimizer, get_scheduler, pas_scheduler

model = build_model(..., num_classes=sortides_model(cfg["loss"]))       # 1 o 2 sortides segons la pèrdua
criterion = get_criterion(cfg["loss"], etiquetes_train=df_train["label"],
                          factor_maligne=cfg["factor_maligne"])
optimizer = get_optimizer(model, cfg["optimizer"], cfg["lr"], cfg["weight_decay"], cfg["backbone_lr_factor"])
scheduler = get_scheduler(optimizer, cfg["scheduler"], epochs=cfg["epochs"])

loss = criterion(logits, etiquetes)        # etiquetes 0/1 (long), igual per a totes les pèrdues
p_maligne = probabilitat_maligne(logits)   # per a l'AUC i la resta de mètriques
pas_scheduler(scheduler, metrica_val)      # un cop per època, després de validar
```

- **`factor_maligne`** (només `weighted_ce` i `bce`): els pesos de classe només *compensen* que hi ha menys malignes. Aquest factor hi afegeix el cost clínic: amb 2.0, cada maligne compta el doble. Amb `focal`, el mateix paper el fa `focal_alpha=0.75`. Bona part de l'efecte equival a baixar el llindar, que és gratis: és un hiperparàmetre per provar (1 a 3), no la palanca principal.
- **`metrica_val`**: el scheduler `plateau` ha de vigilar la mateixa mètrica amb què es tria el millor model, `especificitat_a_sensibilitat(y_val, p_val, 0.90)`. Amb `plateau_mode="min"` també pot vigilar la pèrdua de val. L'optimitzador en si no canvia: la prioritat clínica entra per la pèrdua i pel llindar.

### Classificació + detecció: una sola pèrdua

Comentari de la supervisora: la pèrdua només tenia en compte la classificació. Si el model també prediu la caixa del nòdul, la pèrdua ha de sumar les dues tasques, perquè la backpropagation parteix d'un sol número:

**pèrdua total = pèrdua de classe + `pes_caixa` × pèrdua de caixa**

```python
from losses import get_criterion_conjunt, normalitzar_caixes, a_format_deteccio

criterion = get_criterion_conjunt(cfg["loss"], etiquetes_train=df_train["label"],
                                  tipus_caixa=cfg["loss_caixa"], pes_caixa=cfg["pes_caixa"])
logits, caixa = model(imatges)                    # dos capçals: classe (1 o 2 sortides) i caixa (4)
objectius = (etiquetes, normalitzar_caixes(caixes_pixels, cfg["img_size"]))   # caixes en fraccions 0-1
loss = criterion((logits, caixa), objectius)
loss.backward()                                   # un sol backward per a les dues tasques
criterion.ultimes                                 # loss_total, loss_classe, loss_caixa, loss_l1, loss_giou

prediccions = a_format_deteccio((logits, caixa), cfg["img_size"])   # per a metrics.evaluate_detections
```

- **Model que hi encaixa:** un backbone amb dos capçals. A ThyroidXL cada imatge té un sol nòdul, així que n'hi ha prou amb una caixa per imatge. El capçal de caixa dona 4 números crus; `caixes_de_sortida()` els passa a `[x0, y0, x1, y1]` en fraccions de la imatge.
- **Pèrdua de caixa:** L1 (diferència coordenada a coordenada) més GIoU (quant se solapen les caixes, que és el que després avaluen les mètriques). Pesos 5 i 2, com a l'article DETR.
- **`pes_caixa`:** quant compta la localització. 1.0 és el punt de partida; si la sensibilitat de la classificació empitjora en afegir la caixa, cal baixar-lo.
- **Detector complet de torchvision** (Faster R-CNN): ja retorna les seves pèrdues en un diccionari. `sumar_perdues_detector(perdues, pesos)` les suma, amb pesos opcionals.
- **Què cal a la resta de peces:** `model.py` ha de tenir el capçal de caixa i exposar `model.backbone`; `dataset.py` ha de retornar la caixa de cada imatge (amb `get_transforms(..., amb_caixes=True)`).

Comprovat amb exemples a mà i amb un model petit de dos capçals que aprèn les dues tasques alhora. Falta provar-ho amb imatges reals.

Camps nous proposats per al `config.yaml`:

```yaml
loss: weighted_ce          # ce | weighted_ce | label_smoothing | bce | focal
factor_maligne: 1.0        # cost extra dels falsos negatius (weighted_ce i bce). 1.0 = només equilibrar classes
loss_caixa: l1+giou        # pèrdua de la caixa (classificació + detecció): l1 | giou | l1+giou
pes_caixa: 1.0             # pes de la caixa a la suma: total = classe + pes_caixa * caixa
sensibilitat_minima: 0.90  # sensibilitat que s'exigeix en triar el llindar i en comparar models
optimizer: adamw           # sgd | adam | adamw
lr: 0.0003
weight_decay: 0.0001
backbone_lr_factor: 1.0    # 0.1 = el backbone preentrenat aprèn 10 vegades més a poc a poc que la capa final
scheduler: cosine          # none | cosine | plateau
```

| Pèrdua | Sortides | Quan fer-la servir |
|---|---|---|
| `ce` | 2 | Referència. No té en compte que hi ha menys malignes |
| `weighted_ce` | 2 | **Proposta per defecte.** Un error amb un maligne pesa ~3 vegades més (pesos calculats a partir de train) |
| `label_smoothing` | 2 | Evita que el model estigui «massa segur»; ajuda si les etiquetes tenen soroll |
| `bce` | 1 | Equivalent a `weighted_ce`, però amb una sola sortida (`pos_weight`) |
| `focal` | 1 | Rebaixa el pes dels casos fàcils i se centra en els difícils |

| Optimitzador | Idea | lr típic |
|---|---|---|
| `sgd` | Pas proporcional a la pendent, amb moment (inèrcia) | 1e-3 – 1e-2 |
| `adam` | Pas adaptat a cada pes | 1e-4 – 1e-3 |
| `adamw` | **Proposta per defecte.** Adam amb el weight decay ben aplicat | 1e-4 – 1e-3 |

Figures (a `check/loss_optim/`):
- `1_perdues.png`: com castiga cada pèrdua els errors.
- `2_optimitzadors_vall.png`: el camí de cada optimitzador en una funció de prova.
- `3_schedulers.png`: com evoluciona el lr amb cada scheduler.
- `4_lr_finder.png`: quin lr va bé amb les nostres dades.
- `5_comparacio.png`: entrenaments curts que comparen les opcions.

**Primeres conclusions.** Són entrenaments curts: 960 imatges, 2 èpoques, CPU.
- Amb la mateixa configuració repetida dues vegades, l'AUC va sortir 0,73 i 0,77. Per tant, **les diferències d'AUC de menys de ~0,05 són soroll**.
- **Els pesos de classe gairebé no canvien l'AUC, però sí la sensibilitat.** Amb llindar 0,5:
  - `ce` només detecta el 7 % dels malignes;
  - `weighted_ce` en detecta el 48 %;
  - `bce` amb `pos_weight` en detecta el 71 %.
- El **LR finder** mostra que la pèrdua comença a pujar a partir de ~1e-3 i explota a ~1e-2. Amb AdamW, el rang raonable és **1e-4 – 3e-4**.
- **Proposta per als entrenaments llargs:** `adamw`, `lr 1e-4` a `3e-4`, `weighted_ce` (o `bce`), `scheduler: cosine`. Les comparacions de veritat s'han de fer amb el dataset sencer, més èpoques i, si es pot, diverses llavors.

```bash
python src/explorar_loss_optim.py --part corbes     # segons
python src/explorar_loss_optim.py --part lr         # ~3 min amb CPU
python src/explorar_loss_optim.py --part comparar   # ~30 min amb CPU
```

## Fase 1 (dades): proposta

Fitxers: `crear_split.py` (genera el split), `split.csv` (el split en si), `dataset.py` (Dataset i DataLoaders), `duplicades_thyroidxl.csv` (35 parelles d'imatges idèntiques).

**Com està fet el split:**
- El **test** és el test oficial de ThyroidXL (739 pacients). No el toquem.
- El **train** oficial es reparteix entre train (85 %) i val (15 %) **per pacient**. Està estratificat per classe i fet amb `seed=42`; amb la mateixa llavor, el split surt idèntic.
- L'etiqueta surt del `.txt` de `labels/`: 0 = benigne, 1 = maligne. Cada imatge té una sola caixa i cap pacient té imatges de classes diferents.
- De cada parella d'imatges duplicades se'n descarta una (columna `duplicate = 1`). `load_split()` les treu per defecte.

| split | pacients | imatges | % malignes |
|---|---|---|---|
| train | 2850 | 8109 | 26,1 % |
| val | 504 | 1408 | 26,6 % |
| test | 739 | 2083 | 46,7 % |

Al test hi ha més malignes que a train. Per això s'han de mirar AUC, sensibilitat i especificitat, i no només l'accuracy. Per compensar el desequilibri a train, la pèrdua fa servir pesos de classe (`losses.py`).

**Què retorna cada lot** (format complet, el de `train.py`): `imatges, objectiu`, amb `objectiu["label"]` (0/1), `objectiu["index"]` (fila del DataFrame, per recuperar el pacient) i, amb `amb_caixes=True`, `objectiu["box"]` (la caixa del nòdul en fraccions de la imatge, transformada igual que la imatge).

**Mostra per pacients:** `mostra_per_pacients(df, fraccio)` es queda amb una fracció dels pacients, mantenint la proporció de malignes. És el que fa servir el camp `fraccio_dades` del config per a les proves per fases.

```bash
python src/crear_split.py      # torna a generar split.csv (només si cal)
python src/dataset.py          # comprova que els loaders donen imatge, etiqueta, índex i caixa
```

## Model, entrenament i avaluació

| Fitxer | Què fa |
|---|---|
| `config.yaml` | Tots els paràmetres d'un experiment (configuració completa) |
| `config_local.yaml`, `config_gpu_petita.yaml` | Les fases de prova. Hereten de `config.yaml` (camp `hereta`) i només diuen el que canvia |
| `config_yolox.yaml`, `config_yolox_m.yaml`, `config_yolox_l.yaml` | YOLOX-S, YOLOX-M i YOLOX-L com a detectors (tasca `deteccio`) |
| `config_dinov3.yaml` | DINOv3 ViT-S/16 com a backbone amb els dos capçals (tasca `conjunta`) |
| `configuracio.py` | Del config a les peces: `preparar_dades`, `crear_model`, `crear_perdua`, `crear_optimitzador` |
| `model.py` | `build_model`: backbone preentrenat + capçal de classe (+ capçal de caixa) |
| `train.py` | Només les funcions del bucle: `entrenar_una_epoca`, `avaluar`, `train_model` |
| `main_train.py` | Llança l'experiment sencer: config, entrenament i avaluació |
| `avaluar_model.py` | Avaluació final: llindar a validació, mètriques, prediccions i figures per dataset |
| `entrenar_yolo.py` | YOLO d'Ultralytics: entrena amb el seu entrenador i avalua amb les nostres mètriques |
| `llancar_proves.py` | Llança totes les proves finals una darrere l'altra, amb registre de cada una |
| `resum_resultats.py` | Taula comparativa de tots els experiments (CSV) |
| `preparar_tn3k.py` | Prepara TN3K (dataset extern) per a l'avaluació |
| `comparar_caixes.py` | Figures amb la caixa predita i l'original superposades: 5 millors i 5 pitjors per IoU, i 5 encerts i 5 errors més segurs de classificació |

### Com es llança

```bash
python src/main_train.py --config src/configs/config_local.yaml       # fase 1: mostra petita, CPU (minuts)
python src/main_train.py --config src/configs/config_gpu_petita.yaml  # fase 2: mostra mitjana, GPU petita
python src/main_train.py --config src/configs/config.yaml             # fase 3: tot el dataset

python src/avaluar_model.py --experiment outputs/experiments/<carpeta>   # tornar a avaluar un model
```

### Avaluació externa amb TN3K

TN3K és un dataset d'ecografia de tiroide d'un altre hospital (repo públic de Hugging Face `haifan-gong/TN3K`, llicència MIT). **No s'hi entrena mai**: serveix per veure si els models entrenats amb ThyroidXL funcionen amb imatges diferents.

```bash
hf download haifan-gong/TN3K --repo-type dataset --local-dir datasets/TN3K --exclude "*.rar"   # ~190 MB
python src/preparar_tn3k.py          # el passa al format de ThyroidXL (caixes a partir de les màscares)
```

- **Només al final, i només el model escollit.** TN3K és el test final. El model es tria sense mirar TN3K (amb la validació de ThyroidXL) i, un cop triat, s'avalua a TN3K una sola vegada. Si s'hi avaluessin tots els models i ens quedéssim amb el millor, TN3K ja hauria servit per triar i el resultat sortiria optimista. Per això `datasets_avaluacio` del config **no** inclou `tn3k`: els entrenaments no el miren mai.
- **Conjunts:** `tn3k` és el test oficial de TN3K (614 imatges) i `tn3k_tot`, tot TN3K (3.493 imatges).
- **Llindar:** el de validació de ThyroidXL, sense tornar-lo a triar. És la prova honesta: com funcionaria el model tal com està en un altre hospital.
- **Només mètriques per imatge:** TN3K no té identificador de pacient.
- **Caixes:** surten de les màscares del nòdul (la regió més gran). Són més ajustades que les de ThyroidXL, i això pot fer baixar una mica la IoU. Unes 260 imatges (7 %) tenen un segon nòdul gran a la màscara: si el model marca l'altre, compta com a no trobat.
- **Avaluar el model escollit** (sense tornar a entrenar; `val` hi ha de ser perquè el llindar es tria a validació). Segons quin tipus de model sigui:

```bash
python src/avaluar_model.py --experiment outputs/experiments/<carpeta_model_escollit> --datasets val test tn3k
python src/entrenar_yolo.py --avaluar outputs/experiments/<carpeta_model_escollit> --datasets val test tn3k
```

### Comparar caixes predites i originals

```bash
python src/comparar_caixes.py --experiment outputs/experiments/<carpeta>               # test de ThyroidXL
python src/comparar_caixes.py --experiment outputs/experiments/<carpeta_model_escollit> --conjunt tn3k   # només al final
python src/comparar_caixes.py --tots                                                    # tots els experiments amb tot el dataset
```

Desa dues figures a la carpeta de l'experiment, de 10 imatges cadascuna, amb la caixa original (verd) i la predita (taronja, discontínua) superposades:

- `caixes_iou_<conjunt>.png`: les 5 imatges amb més IoU i les 5 amb menys.
- `caixes_classe_<conjunt>.png`: les 5 on el model encerta benigne/maligne amb més seguretat i les 5 on s'equivoca amb més seguretat (probabilitat que dona a la classe real). No es genera si el llindar és 0 (YOLO d'Ultralytics avaluat abans de la correcció de la puntuació).

Les caixes dels models de `main_train.py` estan desades sobre la imatge quadrada (letterbox) i les d'Ultralytics, sobre l'original; l'script les passa totes a l'original abans de dibuixar.

### Totes les proves finals seguides

```bash
python src/llancar_proves.py --llista                 # quines proves hi ha i si tenen dades i pesos
python src/llancar_proves.py                          # totes, una darrere l'altra
python src/llancar_proves.py --nomes yolox_l dinov3   # només aquestes (o --salta per treure'n)
python src/llancar_proves.py --prova                  # versió minúscula de totes, per veure que arrenquen
python src/resum_resultats.py                         # taula comparativa (test); --conjunt val per a validació
```

- **Proves:** `resnet50`, `dinov3`, `yolox_s`, `yolox_m`, `yolox_l`, `yolo11s`, `yolo11m`.
- **Abans de cada prova** comprova que hi ha les dades i els pesos; si en falta algun, la salta i ho diu.
- **Si una prova falla**, apunta l'error i continua amb la següent.
- **Registre de cada prova** a `outputs/logs/<data>_<prova>.log`, i un resum de la tanda (durada i estat de cada prova) a `outputs/logs/<data>_resum.txt`.
- **En acabar** fa la taula comparativa: `outputs/resum_resultats_test.csv`. Per defecte només inclou els experiments amb tot el dataset.

Opcions de `main_train.py` que sobreescriuen el config: `--epochs`, `--max-lots`, `--fraccio-dades`, `--sense-avaluacio`.

### Models

`model.py` cobreix els models que s'entrenen amb el nostre bucle i la nostra pèrdua: un backbone amb dos capçals.

| `model_name` | `backbone` | Notes |
|---|---|---|
| `torchvision` | `resnet50`, `mobilenet_v3_large`, `efficientnet_b0`... | Pesos d'ImageNet, es descarreguen sols |
| `timm` | qualsevol nom de timm | Cal `pip install timm` |
| `dinov3_hf` | carpeta del model baixat de Hugging Face, o el seu nom allà | **Via recomanada.** Exemple a `config_dinov3.yaml`. Cal `pip install -U transformers huggingface_hub`, acceptar la llicència a la pàgina del model, `hf auth login` i `hf download facebook/dinov3-vits16-pretrain-lvd1689m --local-dir outputs/models/dinov3_vits16` |
| `dinov3` | `dinov3_vits16`, `dinov3_vitb16`... | Via alternativa: el repo oficial de Meta clonat i els pesos descarregats (camps `dinov3_repo` i `dinov3_weights`). **Encara no s'ha provat** |

- **`tasca: classificacio`**: el model retorna només els logits.
- **`tasca: conjunta`**: el model retorna `(logits, caixa)` i s'entrena amb la pèrdua conjunta.
- Les sortides del capçal de classe (1 o 2) surten de la pèrdua triada; no hi ha camp `num_classes`.

- **`tasca: deteccio`**: un detector complet que calcula la seva pròpia pèrdua. De moment, YOLOX.

**YOLOX-S, YOLOX-M i YOLOX-L** (`model_name: yolox`, `backbone: yolox_s`, `yolox_m` o `yolox_l`; configs `config_yolox.yaml`, `config_yolox_m.yaml` i `config_yolox_l.yaml`):

```bash
pip install yolox --no-deps                                   # sense onnx, que no s'instal·la amb Python 3.12
pip install loguru scikit-image tqdm thop ninja tabulate
python src/main_train.py --config src/configs/config_yolox.yaml
```

- **Pesos preentrenats:** `yolox_s.pth`, `yolox_m.pth` i `yolox_l.pth` (434 MB), dels releases del repo oficial de YOLOX, a `outputs/models/yolox/` (no es pugen a git). La ruta va al camp `pesos_detector`.
- **S'entrena amb el nostre bucle:** mateix optimitzador, early stopping, historial i avaluació. La pèrdua la calcula el model i es desa per parts: `loss_caixa`, `loss_classe` i `loss_conf` («hi ha un nòdul aquí o no»).
- **Cal `normalization: none`** i una mida d'imatge múltiple de 32.
- **Una predicció per imatge**, per fer servir les mateixes mètriques que la resta: la probabilitat de maligne és la puntuació «maligne» més alta entre totes les caixes candidates, i la caixa és la de la candidata més segura.
- **De train només es desen les pèrdues:** entrenant, el detector no dona prediccions.
- **No s'apliquen** els pesos de classe ni `factor_maligne`, perquè la pèrdua de classificació és la del detector.

**YOLO d'Ultralytics** (`entrenar_yolo.py`, a part de `main_train.py`):

```bash
pip install ultralytics
python src/entrenar_yolo.py --config src/configs/config.yaml --pesos yolo11s.pt        # o yolo11m.pt
python src/entrenar_yolo.py --config src/configs/config_local.yaml --pesos yolo11n.pt  # prova amb CPU
```

- **S'entrena amb l'entrenador d'Ultralytics**, que porta la seva augmentació, la seva pèrdua i el seu optimitzador. Del nostre config només fa servir les dades, `img_size`, `batch_size`, `epochs`, `patience`, la llavor i el bloc d'avaluació.
- **S'avalua amb les nostres mètriques**, sobre validació i test sense augmentar: mateix llindar triat a validació, mateixos JSON, CSV i figures que la resta de models.
- **L'historial es converteix al nostre format** (`loss_caixa`, `loss_classe` i `loss_dfl`), perquè les corbes siguin comparables.
- **Probabilitat de maligne per imatge:** Ultralytics dona a cada caixa una sola classe, i si el nòdul surt com a benigne la imatge no té cap caixa «maligne». Per no deixar aquestes imatges empatades a 0 (cosa que pot fer caure el llindar a 0 i que tot surti maligne), la puntuació compara l'evidència de les dues classes: `m / (m + b)`, amb `m` i `b` la confiança de la millor caixa de cada classe (`puntuacio_maligne` a `entrenar_yolo.py`).
- **Tornar a avaluar** un experiment ja entrenat, sense reentrenar: `python src/entrenar_yolo.py --avaluar outputs/experiments/<carpeta> --datasets val test` (afegint `tn3k` només per al model escollit, al final).
- **Llicència AGPL-3.0:** per això va en un script separat, sense barrejar-se amb la resta del codi.

**En comparar models de famílies diferents** cal tenir present que no s'han entrenat igual (augmentació i pèrdua diferents). La comparació és vàlida perquè tots s'avaluen sobre les mateixes imatges de validació i test, sense augmentar.

CO-DETR **encara no està connectat** (queda per a més endavant, començant per la variant amb ResNet50).

### Què fa l'entrenament

- **Historial de train i de val amb les mateixes claus**, una posició per època:
  - pèrdues: `loss` (total), `loss_classe`, `loss_caixa`, `loss_l1`, `loss_giou` (i `loss_conf` amb detectors);
  - classificació: `auc`, `sensibilitat`, `espec_a_sens`, `vpp`, `f2`, `llindar`;
  - detecció: `iou`, `localitzacio`.
- **Les mètriques es calculen amb `compute_metrics`** (`metrics.py`), des de `entrenar_una_epoca` i des de `avaluar`.
- **No hi ha llindar fix:** a cada època el llindar és el que dona la sensibilitat mínima en aquell conjunt.
- **Millor model i early stopping** segons el camp `monitor` (per defecte `val_espec_a_sens`), amb `patience` i `min_delta`. El scheduler `plateau` vigila la mateixa mètrica.
- **Les mètriques de train són orientatives:** es calculen amb imatges augmentades i amb el model canviant a cada lot.

### Què desa cada experiment

A `outputs/experiments/<data>_<nom>/` (no es puja a git):

| Fitxer | Contingut |
|---|---|
| `config.yaml` | La configuració exacta que s'ha fet servir |
| `best_model.pt` | El millor model, amb l'època, la mètrica i el config |
| `history.json` | Pèrdues i mètriques de train i val, època a època |
| `llindars.json` | Llindar per imatge i per pacient, triats a validació |
| `resultats_<conjunt>.json` | Mètriques finals de cada conjunt: per imatge i per pacient, amb intervals de confiança, detecció i baselines |
| `prediccions_<conjunt>.csv` | Una fila per imatge: etiqueta, probabilitat, decisió, caixa predita i real, IoU |
| `corbes_perdues.png`, `corbes_metriques.png` | Train i val, amb la pèrdua de classificació i la de detecció per separat |
| `roc.png`, `llindar_val.png`, `matriu_confusio_<conjunt>.png` | Figures de l'avaluació |

El llindar es tria només a validació i s'aplica tal qual a la resta. Per això les mètriques de validació són una mica optimistes: el resultat que compta és el de test.

## Per acordar amb l'equip
1. **El retorn de `get_transforms`:** retorna `(train_transform, val_transform)`, no els loaders. A l'acord hi ha un error de còpia.
2. **On viu `get_transforms`:** l'acord el posa dins de `dataset.py`. Proposta: que `dataset.py` l'importi de `transforms.py`.
3. **Camps opcionals nous al `config.yaml`:** `resize_mode` (`letterbox`/`stretch`) i `normalization` (`imagenet`/`thyroidxl`). Si no hi són, s'usen els valors per defecte.
4. **Imatge sencera o retall del nòdul:** el nòdul ocupa de mitjana un 6 % de la imatge. Si es vol provar el retall, ja hi ha la funció `retallar_nodul()`.
5. **Avís per a tothom a Windows:** `cv2.imread` no obre rutes amb accents i retorna `None` sense donar cap error. Cal fer servir `llegir_imatge()`.
6. **Dades per a la fase 1:** a ThyroidXL hi ha **35 imatges duplicades**, sempre del mateix pacient i del mateix split. Convé treure'n una de cada parella. Tinc la llista.
7. **`model_name` vs `backbone` al config.yaml:** aquí s'han interpretat així: `model_name` és la biblioteca (`torchvision`/`timm`) i `backbone` és l'arquitectura (`mobilenet_v3_large`, `resnet18`...). Cal confirmar-ho.
