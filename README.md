# Detecció i classificació de nòduls tiroidals en ecografia amb deep learning

**Informe final del projecte · Postgrau en Intel·ligència Artificial amb Deep Learning · UPC School**

**Autors:** Blanca Alsina Sánchez, Jordi González Vidal, David Plaza González i Pau Núñez Amorós
**Supervisora:** Sonia Rabanaque Rodríguez
**Repositori:** https://github.com/artagok/medical-images

Aquest document és l'informe final del projecte i es llegeix de manera autònoma: conté la motivació, les dades, l'arquitectura, les instruccions d'execució, tots els experiments amb hipòtesi, configuració, resultats i conclusions, i la discussió final. Totes les xifres provenen dels fitxers JSON de `outputs/experiments/`, enllaçats un a un.

---

## Índex

1. [Resum](#1-resum)
2. [Context, motivació i objectius](#2-context-motivació-i-objectius)
3. [Dades](#3-dades)
4. [Metodologia i arquitectura](#4-metodologia-i-arquitectura)
5. [Instal·lació i execució del codi](#5-installació-i-execució-del-codi)
6. [Experiments](#6-experiments)
7. [Comparació i discussió](#7-comparació-i-discussió)
8. [Conclusions, limitacions i treball futur](#8-conclusions-limitacions-i-treball-futur)
9. [Organització del repositori](#9-organització-del-repositori)
10. [Referències](#10-referències)

---

## 1. Resum

El projecte desenvolupa i compara models de deep learning que, a partir d'una ecografia tiroidal, decideixen si el nòdul és benigne o maligne i el localitzen amb una caixa delimitadora. El criteri clínic adoptat és prioritzar la sensibilitat —un fals negatiu és molt més costós que un fals positiu— sense renunciar a l'especificitat: el llindar de decisió es tria sempre a validació com el que maximitza l'especificitat amb sensibilitat ≥ 0,90, i s'aplica al test sense reajustar-lo.

S'han implementat i comparat dues famílies de models sobre el mateix split, les mateixes transformacions i les mateixes mètriques: **(A)** backbone preentrenat amb dos capçals, classe i caixa, amb pèrdua i bucle propis (ResNet50 i DINOv3 ViT-S/16); i **(B)** detectors, amb YOLOX-M dins del nostre bucle d'entrenament i YOLO11m amb l'entrenador d'Ultralytics.

**Resultats principals.** Les quatre arquitectures queden molt a prop en classificació (AUC de validació entre 0,914 i 0,934). El model final és **ResNet50 a 224 px** ([`20261124-194225_resnet50_basic`](outputs/experiments/20261124-194225_resnet50_basic)), que obté la millor AUC, especificitat i F2 i localitza correctament el nòdul en el 95 % dels casos:

| Conjunt | AUC | AUC pacient | Sensibilitat | Especificitat | Localització | mAP50 |
|---|---:|---:|---:|---:|---:|---:|
| Validació ThyroidXL | 0,934 | 0,949 | 0,901 | 0,842 | 95,4 % | 0,839 |
| Test intern ThyroidXL | 0,930 | 0,946 | 0,857 | 0,849 | 94,7 % | 0,851 |

Sobre el mateix conjunt de test oficial, aquest model **iguala o supera el benchmark publicat del dataset** (Viet et al., MICCAI 2025) en exactitud, precisió, sensibilitat, F1 i especificitat, tot i entrenar amb una sola GPU de 12 GB (vegeu [7.2](#72-comparació-amb-el-benchmark-publicat-del-dataset)).

Les dues limitacions més rellevants són que la sensibilitat al test intern cau a 0,857, per sota de l'objectiu de 0,90 fixat a validació, i que **el rendiment no transfereix a un centre extern**: a TN3K l'AUC baixa a 0,81 i l'especificitat cau a 0,61–0,65. El sistema és un prototip de suport a la decisió, no un dispositiu diagnòstic.

---

## 2. Context, motivació i objectius

Els nòduls tiroidals són molt freqüents i la gran majoria són benignes. Segons la guia de l'American Thyroid Association (Haugen et al., 2015), fins al **68 % dels adults** presenten nòduls visibles a l'ecografia, i només un **7–15 %** són malignes. La conseqüència pràctica és que es fan moltes puncions (PAAF) que acaben sent innecessàries.

La valoració ecogràfica mitjançant TI-RADS depèn de la qualitat de la imatge i del criteri de l'explorador, amb variabilitat entre observadors documentada. Això motiva un sistema de suport a la decisió que ajudi a prioritzar casos, **sense deixar escapar malignes**.

**Objectius del projecte:**

1. Construir un pipeline de dades reproduïble, amb partició per pacient i sense fuites entre conjunts.
2. Escriure codi modular i parametritzat que permeti comparar arquitectures en igualtat de condicions.
3. Classificar benigne/maligne **i** localitzar el nòdul, amb una sensibilitat objectiu de 0,90.
4. Mesurar la robustesa del millor model en un centre extern.

El plantejament inicial era de detecció pura. Després de la revisió crítica (11 de novembre) es va reorientar cap a la classificació benigne/maligne amb localització, i es va incorporar el criteri explícit de maximitzar l'especificitat sota la restricció de sensibilitat ≥ 0,90.

---

## 3. Dades

### 3.1. ThyroidXL (entrenament, validació i test intern)

Conjunt d'un sol centre amb **11.635 imatges de 4.093 pacients** (~2,8 imatges per pacient), amb etiqueta benigne/maligne **confirmada per anatomia patològica**, caixa i màscara del nòdul, categoria TI-RADS, edat i sexe. Les imatges fan aproximadament 727 × 532 px.

Es manté el test oficial del dataset i es divideix el train oficial per pacient (85/15, estratificat, llavor 42). Cap pacient apareix en dos conjunts. S'han detectat i marcat **35 parelles d'imatges duplicades**, totes dins del mateix pacient i del mateix split; se n'exclou una de cada parella. La partició queda fixada a [`src/split.csv`](src/split.csv) i les duplicades es documenten a [`src/duplicades_thyroidxl.csv`](src/duplicades_thyroidxl.csv).

| Conjunt | Imatges originals | Duplicades excloses | Imatges utilitzades | Pacients | Malignes (imatges) |
|---|---:|---:|---:|---:|---:|
| Train | 8.133 | 24 | 8.109 | 2.850 | 2.113 (26,1 %) |
| Validació | 1.408 | 0 | 1.408 | 504 | 374 (26,6 %) |
| Test | 2.094 | 11 | 2.083 | 739 | 972 (46,7 %) |
| **Total** | **11.635** | **35** | **11.600** | **4.093** | **3.459** |

La prevalença de malignitat del test (46,7 %) és molt superior a la de train (26,1 %) i a la de la població general. Això s'ha de tenir present en llegir els valors predictius: en ús real hi hauria força més falsos positius. Les etiquetes en format YOLO codifiquen `0 = benigne` i `1 = maligne`, amb coordenades de caixa normalitzades.

### 3.2. TN3K (test extern)

Conjunt extern de diversos centres, aparells i vistes, amb etiqueta de radiòlegs i màscara del nòdul. **No s'utilitza ni per entrenar ni per triar el llindar.** El test oficial té 614 imatges (236 malignes i 378 benignes); el conjunt complet en té 3.493, incloses 2.879 de trainval, avaluables com a `tn3k_tot`; el model final s'ha avaluat sobre tots dos (vegeu 7.3).

La preparació converteix cada màscara en la caixa de la regió connectada més gran, cosa que pot penalitzar la localització en imatges amb més d'un nòdul. No hi ha identificador de pacient, de manera que només se'n reporten mètriques per imatge.

---

## 4. Metodologia i arquitectura

### 4.1. Preprocessament

El pipeline escala conservant proporcions, fa farcit negre (**letterbox**), normalitza i converteix a tensor; l'augmentació s'aplica **només a entrenament** i transforma també les caixes geomètricament. Hi ha tres nivells:

- `none`: cap augmentació.
- `basic`: brillantor/contrast ±20 %, volteig horitzontal, zoom ±10 %, desplaçament ±5 %, gir ±10°.
- `ultrasound`: a més, speckle, desenfocament, gamma, CLAHE, variació de resolució i atenuació.

No s'apliquen girs grans ni volteig vertical, perquè no corresponen a adquisicions ecogràfiques plausibles. La normalització és ImageNet per als backbones i la pròpia del detector en la resta. La resolució varia entre 224, 384 i 416 px segons l'experiment. Ultralytics aplica la seva pròpia augmentació (mosaic 1, scale 0,5, fliplr 0,5), que no és exactament la mateixa.

### 4.2. Famílies de models

| Família | Models | Com s'obté P(maligne) | Implementació |
|---|---|---|---|
| **A** · Classificador + detector | ResNet50, DINOv3 ViT-S/16 (MobileNetV3 Large per a la prova local) | Directament del capçal de classe | Backbone preentrenat amb dos capçals; pèrdua conjunta i bucle propis |
| **B** · Detectors | YOLOX-S/M/L | Confiança més alta de la classe «maligne» | Pèrdua pròpia del detector, bucle d'entrenament del projecte |
| **B\*** · Detector amb entrenador propi | YOLO11s/m (Ultralytics) | `m / (m + b)`, millor caixa de cada classe | Entrenador d'Ultralytics; avaluació comuna del projecte |

A la família A la pèrdua és entropia creuada ponderada més pèrdua de caixa L1 + GIoU (pesos: caixa 1, L1 5, GIoU 2), amb AdamW, scheduler cosine amb una època de warmup i early stopping. El monitor habitual és l'especificitat a sensibilitat mínima (patience 7, min_delta 0,001); les proves v2 del 6 de desembre utilitzen `val_auc` amb patience 10.

El wrapper d'Ultralytics delega l'optimitzador i l'augmentació: els seus `args.yaml` registren `optimizer: auto`, `lr0: 0.01`, `lrf: 0.01`, `weight_decay: 0.0005`. **El LR del YAML comú no es passa a `model.train()`** i no s'ha d'interpretar com el LR efectiu de YOLO11.

### 4.3. Protocol d'avaluació

És el mateix per a totes les arquitectures, i és el que fa comparables els resultats:

- **Llindar.** Es tria a validació maximitzant l'especificitat amb sensibilitat ≥ 0,90, i s'aplica al test i al conjunt extern **sense reajustar-lo**.
- **Per pacient.** S'agrega el màxim de les puntuacions de les imatges del pacient i es calcula un llindar propi a validació.
- **Mètriques de classificació.** AUC-ROC, sensibilitat (VP/(VP+FN)), especificitat (VN/(VN+FP)), F2, VPP, VPN, F1 i accuracy equilibrada. S'utilitza **F2 i no F1** perquè pondera més el recall: deixar escapar un maligne costa més que un fals positiu.
- **Mètriques de localització.** Localització = proporció d'imatges amb IoU ≥ 0,5 entre caixa predita i real; també es desen mAP (mitjana COCO amb IoU 0,5–0,95), mAP50 i IoU mitjana.
- **Intervals de confiança.** Bootstrap al 95 % amb 1.000 mostres en les proves completes, amb agrupació per pacient quan escau.
- **Baselines trivials.** Sempre-benigne i sempre-maligne tenen AUC 0,5; serveixen per recordar que la sensibilitat sola no és informativa.
- TTA desactivada en totes les execucions registrades.

### 4.4. Recursos computacionals

Els entrenaments complets s'han fet en un equip de l'equip de treball: **CPU Intel Core i9-13900, 128 GB de RAM i GPU NVIDIA RTX 4070 Ti de 12 GB**. Cap membre disposa d'una GPU gran al portàtil, de manera que el flux habitual ha estat: validar el codi a CPU amb una mostra petita (`config_local.yaml`), després proves parcials a GPU, i finalment entrenaments complets llançats en seqüència amb `src/llancar_proves.py`.

Els 12 GB de VRAM limiten la mida d'imatge i el batch, i condicionen el disseny experimental: els entrenaments registrats van d'**1 a 6 hores**, amb **unes 67 hores de GPU acumulades**. Una sola execució a 512 px va costar 24 h (unes 8 vegades més lenta per època), motiu pel qual la major part del treball s'ha fet a 224–384 px.

---

## 5. Instal·lació i execució del codi

Totes les ordres s'executen des de l'arrel del repositori. Calen Git, Miniconda i Python 3.12. Per a entrenaments complets es recomana una GPU NVIDIA; la CPU és suficient per a les proves petites. El manual detallat és [`docs/Manual_proves_finals.pdf`](docs/Manual_proves_finals.pdf).

### 5.1. Entorn

```bash
git clone https://github.com/artagok/medical-images.git
cd medical-images
conda env create -f environment.yml
conda activate medical-images
```

Instal·lar PyTorch i torchvision segons la plataforma (triar la roda CUDA compatible amb el controlador a [pytorch.org](https://pytorch.org/get-started/locally/)):

```bash
# NVIDIA (exemple CUDA 12.6)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
# CPU:
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
# macOS Apple Silicon:
# pip install torch torchvision

pip install -r requirements.txt
pip install yolox --no-deps
pip install loguru scikit-image tqdm thop ninja tabulate
pip install ultralytics
pip install -U huggingface_hub transformers
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

L'entorn conda ja instal·la `requirements.txt`; la instal·lació manual és l'alternativa per actualitzar. YOLOX amb `--no-deps` evita una dependència antiga d'ONNX que no cal per entrenar. Apple Silicon pot utilitzar MPS quan el backend i les operacions ho permetin. Les versions no estan completament fixades: per a reproducció estricta cal conservar un `pip freeze` de l'entorn original.

### 5.2. Preparar les dades

Les dades **no es publiquen al repositori**. Cal copiar ThyroidXL des de la còpia compartida de l'equip i respectar la llicència d'ús del dataset. L'estructura necessària és:

```text
datasets/ThyroidXL/
├── train/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

```bash
python src/dataset.py                                  # comprovació de la càrrega
python src/crear_split.py --val-frac 0.15 --seed 42    # només si cal regenerar la partició (ja inclosa)

# Test extern:
hf download haifan-gong/TN3K --repo-type dataset --local-dir datasets/TN3K --exclude "*.rar"
python src/preparar_tn3k.py
```

La comprovació ha de donar **8.109 / 1.408 / 2.083** imatges després de descartar les duplicades. TN3K preparat queda a `datasets/TN3K_preparat/`.

### 5.3. Pesos preentrenats

```bash
mkdir -p outputs/models/yolox
curl -L -o outputs/models/yolox/yolox_s.pth https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.pth
curl -L -o outputs/models/yolox/yolox_m.pth https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_m.pth
curl -L -o outputs/models/yolox/yolox_l.pth https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_l.pth

hf auth login
hf download facebook/dinov3-vits16-pretrain-lvd1689m --local-dir outputs/models/dinov3_vits16
```

Cal acceptar les condicions d'accés de DINOv3 a Hugging Face. En Windows es pot usar `curl.exe` i crear la carpeta amb PowerShell. Els pesos de YOLO11 els descarrega Ultralytics automàticament.

### 5.4. Comprovacions, entrenament i avaluació

```bash
# Comprovació del preprocessament
python src/comprovar_transforms.py --sense-finestra

# Prova funcional a CPU amb una mostra petita
python src/main_train.py --config src/configs/config_local.yaml

# Llançador de la bateria completa
python src/llancar_proves.py --llista      # veure què s'executarà
python src/llancar_proves.py --prova       # simulació
python src/llancar_proves.py               # execució real
```

Entrenaments individuals:

```bash
python src/main_train.py --config src/configs/config.yaml            # ResNet50
python src/main_train.py --config src/configs/config_dinov3.yaml     # DINOv3
python src/main_train.py --config src/configs/config_yolox_m.yaml    # YOLOX-M
python src/entrenar_yolo.py --config src/configs/config.yaml --pesos yolo11m.pt
```

Reavaluació i figures (substituir `CARPETA_EXPERIMENT` pel directori real; el checkpoint és `best_model.pt` per a A/B i `ultralytics/weights/best.pt` per a YOLO11):

```bash
python src/avaluar_model.py --experiment CARPETA_EXPERIMENT --datasets val test tn3k
python src/entrenar_yolo.py --avaluar CARPETA_EXPERIMENT --datasets val test tn3k   # alternativa YOLO11

python src/resum_resultats.py --conjunt test
python src/comparar_caixes.py --experiment CARPETA_EXPERIMENT --conjunt test
python src/explorar_loss_optim.py --part comparar --epochs 2
```

**Avís:** les ordres de reavaluació sobreescriuen els fitxers de resultats de la carpeta; convé conservar-ne una còpia abans si es volen comparar versions. Els YAML de `src/configs/` són les configuracions actuals: per reproduir una execució històrica cal passar a `main_train.py` el `config.yaml` de la carpeta d'aquell experiment.

---

## 6. Experiments

Cada experiment es presenta amb hipòtesi, configuració, resultats i conclusions. Les hipòtesis expliciten la pregunta experimental que motiva cada execució; no es tracta d'hipòtesis preregistrades. Totes les xifres provenen dels JSON enllaçats de `outputs/experiments/`. El llindar que apareix a les taules és el triat a validació i aplicat sense canvis a test i a TN3K.

### 6.1. Comprovació del preprocessament

**Hipòtesi.** És possible augmentar la variabilitat de les ecografies preservant la geometria del nòdul i la correspondència entre caixa i imatge.

**Configuració.** Comparació dels tres nivells d'augmentació (`none`, `basic`, `ultrasound`) amb caixes i màscares, a 224 i 640 px. Verificació de la forma del tensor, de la supervivència de les caixes i de les mètriques amb detectors simulats.

**Resultats.** IoU mitjana entre caixa i màscara a 224 px: 0,945 / 0,937 / 0,936 (none / basic / ultrasound); a 640 px: 0,972 / 0,957 / 0,955. No es va perdre cap caixa en la comprovació de 200 imatges. El gir per el·lipse va donar IoU 0,95 davant de 0,87 del mètode per defecte. Es va corregir un farcit que es tornava gris i es va reduir el speckle a ±8 %.

![Comparació dels nivells d'augmentació](check/transforms/comparativa_nivells.png)

**Conclusions.** El letterbox amb augmentació moderada és una base adequada i no destrueix la geometria del nòdul. Queda obert si les transformacions més agressives eliminen indicis fins com les microcalcificacions, cosa que justifica provar `ultrasound` per separat (vegeu 6.3.13). Les figures de `check/metrics/` són comprovacions amb detectors simulats, no resultats clínics.

### 6.2. Exploració de pèrdues i optimitzadors

**Hipòtesi.** El desequilibri de classes i la tria de l'optimitzador condicionen l'aprenentatge i, en particular, la sensibilitat assolible.

**Configuració.** [`src/explorar_loss_optim.py`](src/explorar_loss_optim.py) amb 960 imatges de train, 480 de validació, lots de 16 i 2 èpoques: quatre configuracions d'optimització amb weighted CE, i cinc pèrdues amb AdamW. Les mètriques són les de la darrera època del JSON exploratori, **no de test**.

**Resultats.**

| Prova | AUC val | Sensibilitat | Especificitat |
|---|---:|---:|---:|
| optim — SGD (lr 1e-2) | 0,708 | 0,993 | 0,087 |
| optim — Adam (lr 3e-4) | 0,772 | 0,785 | 0,559 |
| optim — AdamW (lr 3e-4) | 0,725 | 0,311 | 0,884 |
| optim — AdamW + backbone ×0,1 (lr 1e-3) | 0,674 | 0,830 | 0,394 |
| loss — ce | 0,768 | 0,067 | 0,997 |
| loss — weighted_ce | 0,768 | 0,481 | 0,852 |
| loss — label_smoothing | 0,683 | 0,015 | 1,000 |
| loss — bce (pos_weight) | 0,773 | 0,711 | 0,699 |
| loss — focal (γ=2) | 0,753 | 0,430 | 0,878 |

![Comparació de pèrdues i optimitzadors](check/loss_optim/5_comparacio.png)

**Conclusions.** Les AUC són similars (0,67–0,77) però els punts d'operació són radicalment diferents: la CE sense ponderar col·lapsa cap a predir benigne (sensibilitat 0,067) i SGD cap a predir maligne (especificitat 0,087). Amb només 2 èpoques no es pot establir un guanyador. La lliçó operativa és que **el punt d'operació el fixa el llindar, no la pèrdua**: es manté weighted CE amb AdamW i es trasllada la decisió clínica a la selecció del llindar a validació.

### 6.3. Entrenaments registrats

#### 6.3.1. Prova funcional del pipeline — `20261124-193551_local`

**Hipòtesi.** El pipeline complet (dades, entrenament, avaluació i figures) funciona amb recursos limitats, abans de gastar GPU.

**Configuració.** MobileNetV3 Large; 224 px; lot 16; 3 èpoques de 3; fracció de dades 0,03; augmentació `basic`; AdamW, LR 3e-4, factor LR backbone 1, weight decay 1e-4; llavor 42. [Configuració](outputs/experiments/20261124-193551_local/config.yaml) · [Historial](outputs/experiments/20261124-193551_local/history.json).

**Resultats.**

| Conjunt | N | AUC | Sens. | Espec. | F2 | Llindar | AUC pacient | Localització |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [val](outputs/experiments/20261124-193551_local/resultats_val.json) | 43 | 0,929 | 0,929 | 0,793 | 0,867 | 0,3478 | 0,932 | 20,9 % |
| [test](outputs/experiments/20261124-193551_local/resultats_test.json) | 69 | 0,551 | 0,265 | 0,743 | 0,292 | 0,3478 | 0,553 | 10,1 % |

**Conclusions.** El pipeline s'executa de punta a punta i genera tots els artefactes. Les mètriques **no són comparables** amb les proves completes: amb 43 i 69 imatges, la diferència entre val i test és soroll mostral. Serveix com a prova de funcionament, no de rendiment.

#### 6.3.2. Baseline ResNet50 a 224 px — `20261124-194225_resnet50_basic` ⭐ model final

**Hipòtesi.** Una baseline convolucional clàssica amb dos capçals és un punt de referència suficient abans d'introduir arquitectures més complexes.

**Configuració.** ResNet50 (torchvision); 224 px; lot 32; **19 èpoques** de 30 (early stopping; millor època la 12); fracció de dades 1,0; augmentació `basic`; AdamW, LR 3e-4, factor LR backbone ×1, weight decay 1e-4; label smoothing 0,05; scheduler cosine amb warmup; llavor 42. [Configuració](outputs/experiments/20261124-194225_resnet50_basic/config.yaml) · [Historial](outputs/experiments/20261124-194225_resnet50_basic/history.json).

**Resultats.**

| Conjunt | N | AUC | Sens. | Espec. | F2 | Llindar | AUC pacient | Localització | mAP | mAP50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [val](outputs/experiments/20261124-194225_resnet50_basic/resultats_val.json) | 1408 | 0,934 | 0,901 | 0,842 | 0,844 | 0,2349 | 0,949 | 95,4 % | 0,428 | 0,839 |
| [test](outputs/experiments/20261124-194225_resnet50_basic/resultats_test.json) | 2083 | 0,930 | 0,857 | 0,849 | 0,852 | 0,2349 | 0,946 | 94,7 % | 0,432 | 0,851 |

Matriu de confusió al test (llindar 0,2349): 833 VP, 139 FN, 168 FP, 943 VN. IC 95 % de l'AUC al test: 0,914–0,945.

![Corba ROC del model final](outputs/experiments/20261124-194225_resnet50_basic/roc.png)

![Matriu de confusió al test](outputs/experiments/20261124-194225_resnet50_basic/matriu_confusio_test.png)

**Conclusions.** És la millor execució del projecte en AUC, especificitat i F2, i localitza el nòdul en el 94,7 % de les imatges tot i no ser un detector. L'agregació per pacient millora clarament la sensibilitat (0,890 davant de 0,857), cosa coherent amb el fet que un pacient maligne té diverses vistes i en basta una de concloent. **El punt feble és que la sensibilitat cau de 0,901 a validació a 0,857 al test**: el llindar no transfereix exactament entre conjunts amb prevalences diferents (26,6 % davant de 46,7 %). Es tria com a model final.

#### 6.3.3. YOLO11m a 224 px — `20261124-210316_yolo11m_yolo11m`

**Hipòtesi.** Un detector integrat, entrenat amb el seu propi entrenador, pot oferir simultàniament bona classificació i millor localització que un capçal de caixa.

**Configuració.** YOLO11m; 224 px; lot 32; 30 èpoques de 30; fracció de dades 1,0; entrenador d'Ultralytics amb els paràmetres reals de `ultralytics/args.yaml` (optimizer auto, lr0 0,01, mosaic 1); llavor 42. [Configuració](outputs/experiments/20261124-210316_yolo11m_yolo11m/config.yaml) · [Historial](outputs/experiments/20261124-210316_yolo11m_yolo11m/history.json).

**Resultats.**

| Conjunt | N | AUC | Sens. | Espec. | F2 | Llindar | AUC pacient | Localització | mAP | mAP50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [val](outputs/experiments/20261124-210316_yolo11m_yolo11m/resultats_val.json) | 1408 | 0,925 | 0,901 | 0,796 | 0,824 | 0,0255 | 0,937 | 96,6 % | 0,555 | 0,852 |
| [test](outputs/experiments/20261124-210316_yolo11m_yolo11m/resultats_test.json) | 2083 | 0,929 | 0,895 | 0,811 | 0,876 | 0,0255 | 0,949 | 96,3 % | 0,556 | 0,880 |
| [tn3k](outputs/experiments/20261124-210316_yolo11m_yolo11m/resultats_tn3k.json) | 614 | 0,804 | 0,775 | 0,688 | 0,735 | 0,0255 | — | 74,1 % | 0,269 | 0,518 |

**Conclusions.** Confirma la hipòtesi en localització (96,3 %, el millor valor intern juntament amb YOLOX-M) i en mAP (0,556, molt per sobre de la família A), però l'especificitat és la més baixa de les quatre referències. És l'única de les quatre execucions de referència amb avaluació externa disponible, i la caiguda a TN3K és severa (AUC 0,929 → 0,804).

#### 6.3.4. YOLOX-M a 416 px — `20261124-224937_yolox_m`

**Hipòtesi.** YOLOX-M dins del nostre bucle d'entrenament és un detector de referència competitiu.

**Configuració.** YOLOX-M; 416 px; lot 16; 15 èpoques de 30; AdamW, LR 1e-4, weight decay 1e-4; augmentació `basic`; llavor 42. [Configuració](outputs/experiments/20261124-224937_yolox_m/config.yaml) · [Historial](outputs/experiments/20261124-224937_yolox_m/history.json).

**Resultats.**

| Conjunt | N | AUC | Sens. | Espec. | F2 | Llindar | AUC pacient | Localització | mAP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [val](outputs/experiments/20261124-224937_yolox_m/resultats_val.json) | 1408 | 0,907 | 0,904 | 0,809 | 0,832 | 0,2969 | 0,908 | 95,4 % | 0,466 |
| [test](outputs/experiments/20261124-224937_yolox_m/resultats_test.json) | 2083 | 0,921 | 0,887 | 0,807 | 0,868 | 0,2969 | 0,923 | 95,5 % | 0,483 |

**Conclusions.** Bona localització i AUC acceptable, però inferior a la família A en classificació. Motiva repetir-lo a 384 px amb un LR més baix (6.3.8) per aïllar l'efecte de la resolució.

#### 6.3.5. DINOv3 ViT-S/16 a 224 px — `20261125-190006_dinov3_vits16`

**Hipòtesi.** Un backbone fundacional autosupervisat (DINOv3) hauria de superar una baseline ImageNet en un domini visualment allunyat com l'ecografia.

**Configuració.** DINOv3 ViT-S/16; 224 px; lot 32; 15 èpoques de 30 (millor època la 8); AdamW, LR 1e-4, **factor LR backbone ×0,1**, weight decay 1e-4; augmentació `basic`; llavor 42. [Configuració](outputs/experiments/20261125-190006_dinov3_vits16/config.yaml) · [Historial](outputs/experiments/20261125-190006_dinov3_vits16/history.json).

**Resultats.**

| Conjunt | N | AUC | Sens. | Espec. | F2 | Llindar | AUC pacient | Localització | mAP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [val](outputs/experiments/20261125-190006_dinov3_vits16/resultats_val.json) | 1408 | 0,922 | 0,901 | 0,824 | 0,836 | 0,4805 | 0,942 | 92,5 % | 0,349 |
| [test](outputs/experiments/20261125-190006_dinov3_vits16/resultats_test.json) | 2083 | 0,928 | 0,880 | 0,825 | 0,866 | 0,4805 | 0,941 | 91,5 % | 0,369 |

**Conclusions.** **La hipòtesi no es confirma:** DINOv3 queda pràcticament empatat amb ResNet50 en AUC (0,928 davant de 0,930 al test) i per sota en especificitat i localització, amb un cost computacional més alt. El preentrenament fundacional no aporta un avantatge mesurable en aquest domini amb aquesta quantitat de dades etiquetades.

#### 6.3.6. ResNet50 a 384 px — `20261125-200823_resnet50_basic`

**Hipòtesi.** Augmentar la resolució i baixar el LR hauria de millorar la baseline.

**Configuració.** ResNet50; 384 px; lot 32; 24 èpoques de 100; AdamW, LR 1e-5, factor LR backbone ×1, weight decay 1e-3; llavor 42. [Configuració](outputs/experiments/20261125-200823_resnet50_basic/config.yaml) · [Historial](outputs/experiments/20261125-200823_resnet50_basic/history.json).

**Resultats.**

| Conjunt | N | AUC | Sens. | Espec. | F2 | Llindar | AUC pacient | Localització |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [val](outputs/experiments/20261125-200823_resnet50_basic/resultats_val.json) | 1408 | 0,926 | 0,901 | 0,819 | 0,834 | 0,3253 | 0,939 | 89,6 % |
| [test](outputs/experiments/20261125-200823_resnet50_basic/resultats_test.json) | 2083 | 0,926 | 0,884 | 0,828 | 0,870 | 0,3253 | 0,937 | 90,2 % |

**Conclusions.** Guanya sensibilitat (0,884 davant de 0,857) però perd AUC, especificitat i sobretot localització (90,2 % davant de 94,7 %). **No és una comparació controlada**: canvien alhora resolució, LR i weight decay, de manera que no es pot atribuir l'efecte a cap dels tres. Es manté la configuració de 224 px com a referència.

#### 6.3.7. DINOv3 a 384 px — `20261125-214732_dinov3_vits16`

**Hipòtesi.** DINOv3 hauria de beneficiar-se més de la resolució alta que una CNN, pel seu tractament per patches.

**Configuració.** DINOv3 ViT-S/16; 384 px; lot 32; 53 èpoques de 100 (millor època la 46); AdamW, LR 1e-5, factor LR backbone ×0,1, weight decay 1e-3; llavor 42. [Configuració](outputs/experiments/20261125-214732_dinov3_vits16/config.yaml).

**Resultats.**

| Conjunt | N | AUC | Sens. | Espec. | F2 | Llindar | AUC pacient | Localització |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [val](outputs/experiments/20261125-214732_dinov3_vits16/resultats_val.json) | 1408 | 0,916 | 0,901 | 0,796 | 0,824 | 0,4284 | 0,929 | 93,2 % |
| [test](outputs/experiments/20261125-214732_dinov3_vits16/resultats_test.json) | 2083 | 0,928 | 0,896 | 0,811 | 0,876 | 0,4284 | 0,942 | 91,8 % |

Matriu de confusió al test: 871 VP, 101 FN, 210 FP, 901 VN.

**Conclusions.** Millora la sensibilitat respecte de la versió de 224 px amb AUC gairebé idèntica, al preu de l'especificitat. Les corbes de pèrdua mostren **sobreajust clar en la component de classificació**, que motiva les proves de regularització del desembre (6.3.13 i 6.3.14).

#### 6.3.8. YOLOX-M a 384 px — `20261126-013449_yolox_m`

**Hipòtesi.** Reduir la resolució de 416 a 384 px i baixar el LR millorarà l'estabilitat de YOLOX-M sense perdre localització.

**Configuració.** YOLOX-M; 384 px; lot 16; 16 èpoques de 100 (millor època la 9); AdamW, LR 1e-5, weight decay 1e-3; early stopping per especificitat a sensibilitat ≥ 0,90; llavor 42. [Configuració](outputs/experiments/20261126-013449_yolox_m/config.yaml).

**Resultats.**

| Conjunt | N | AUC | Sens. | Espec. | F2 | Llindar | AUC pacient | Localització | mAP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [val](outputs/experiments/20261126-013449_yolox_m/resultats_val.json) | 1408 | 0,914 | 0,901 | 0,817 | 0,833 | 0,4327 | 0,923 | 96,7 % | 0,509 |
| [test](outputs/experiments/20261126-013449_yolox_m/resultats_test.json) | 2083 | 0,916 | 0,885 | 0,818 | 0,869 | 0,4327 | 0,922 | 96,4 % | 0,514 |

**Conclusions.** És la millor localització de totes les execucions internes (96,4–96,7 %) amb una AUC lleugerament inferior a la família A. Confirma el patró general del projecte: **els detectors localitzen millor, els classificadors discriminen millor**.

#### 6.3.9. YOLO11m a 384 px — `20261126-031239_yolo11m` ⚠️ execució degenerada

**Hipòtesi.** Augmentar la resolució de YOLO11m hauria de millorar la detecció de nòduls petits.

**Configuració.** YOLO11m; 384 px; lot 32; 44 èpoques de 100; entrenador d'Ultralytics; llavor 42. [Configuració](outputs/experiments/20261126-031239_yolo11m/config.yaml).

**Resultats.**

| Conjunt | N | AUC | Sens. | Espec. | F2 | Llindar | AUC pacient | Localització |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [val](outputs/experiments/20261126-031239_yolo11m/resultats_val.json) | 1408 | 0,893 | 1,000 | 0,000 | 0,644 | 0,0000 | 0,942 | 96,9 % |
| [test](outputs/experiments/20261126-031239_yolo11m/resultats_test.json) | 2083 | 0,897 | 1,000 | 0,000 | 0,814 | 0,0000 | 0,947 | 96,2 % |
| [tn3k](outputs/experiments/20261126-031239_yolo11m/resultats_tn3k.json) | 614 | 0,789 | 1,000 | 0,000 | 0,757 | 0,0000 | — | 74,3 % |

**Conclusions.** **Resultat no vàlid com a punt d'operació.** L'AUC és informativa (0,897), però el llindar és 0 i totes les imatges es classifiquen com a malignes. La causa és un defecte en el càlcul de P(maligne) per a YOLO11, descrit i corregit a [7.4](#74-incidència-de-puntuació-en-yolo11m). S'exclou de les comparacions operatives i es conserva com a registre de la incidència.

#### 6.3.10. DINOv3 amb LR 1e-6 — `20261130-201348_dinov3_vits16`

**Hipòtesi.** Un LR encara més baix estabilitzarà DINOv3 i millorarà la generalització externa.

**Configuració.** DINOv3 ViT-S/16; 384 px; lot 32; 79 èpoques de 100; AdamW, **LR 1e-6**, factor LR backbone ×0,1, weight decay 1e-3; llavor 42. [Configuració](outputs/experiments/20261130-201348_dinov3_vits16/config.yaml).

**Resultats.**

| Conjunt | N | AUC | Sens. | Espec. | F2 | Llindar | AUC pacient | Localització |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [val](outputs/experiments/20261130-201348_dinov3_vits16/resultats_val.json) | 1408 | 0,798 | 0,901 | 0,515 | 0,722 | 0,3973 | 0,822 | 35,2 % |
| [test](outputs/experiments/20261130-201348_dinov3_vits16/resultats_test.json) | 2083 | 0,798 | 0,877 | 0,516 | 0,807 | 0,3973 | 0,827 | 34,1 % |
| [tn3k](outputs/experiments/20261130-201348_dinov3_vits16/resultats_tn3k.json) | 614 | 0,730 | 0,805 | 0,542 | 0,727 | 0,3973 | — | 21,2 % |

**Conclusions.** **Hipòtesi refutada amb claredat.** Amb LR 1e-6 el capçal de caixa pràcticament no aprèn (localització 34,1 % davant del 91,8 % amb LR 1e-5) i la classificació es degrada en paral·lel. El LR del capçal és el factor limitant, no l'estabilitat del backbone. Marca el límit inferior útil del LR per a aquesta arquitectura.

#### 6.3.11. YOLO11m amb puntuació corregida — `20261201-145715_yolo11m`

**Hipòtesi.** Amb la funció de puntuació corregida (`m/(m+b)`), YOLO11m a 384 px donarà un llindar no degenerat i resultats comparables.

**Configuració.** YOLO11m; 384 px; lot 32; 44 èpoques de 100; entrenador d'Ultralytics; llavor 42. Temps d'execució 2 h 52 min a la RTX 4070 Ti. [Configuració](outputs/experiments/20261201-145715_yolo11m/config.yaml).

**Resultats.**

| Conjunt | N | AUC | Sens. | Espec. | F2 | Llindar | AUC pacient | Localització |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [val](outputs/experiments/20261201-145715_yolo11m/resultats_val.json) | 1408 | 0,911 | 0,901 | 0,763 | 0,811 | 0,000908 | 0,939 | 96,9 % |
| [test](outputs/experiments/20261201-145715_yolo11m/resultats_test.json) | 2083 | 0,917 | 0,896 | 0,764 | 0,867 | 0,000908 | 0,946 | 96,2 % |
| [tn3k](outputs/experiments/20261201-145715_yolo11m/resultats_tn3k.json) | 614 | 0,804 | 0,797 | 0,590 | 0,730 | 0,000908 | — | 74,3 % |

**Conclusions.** Hipòtesi confirmada: el llindar és positiu i l'execució és operativa. Ara bé, **la puntuació no està calibrada** —un llindar de 0,0009 ho evidencia—, de manera que el valor numèric de P(maligne) no és interpretable com a probabilitat, tot i que l'ordenació sí que ho és. L'especificitat continua sent la més baixa del conjunt.

#### 6.3.12. DINOv3: ponderació de malignitat ×2 — `20261202-192846_dinov3_vits16 factor maligne 2`

**Hipòtesi.** Duplicar el pes de la classe maligna a la pèrdua millorarà la sensibilitat.

**Configuració.** DINOv3; 384 px; lot 32; 33 èpoques de 100; AdamW, LR 1e-5, backbone ×0,1; **factor maligne 2,0**; monitor `val_espec_a_sens`, patience 7; llavor 42. [Configuració](<outputs/experiments/20261202-192846_dinov3_vits16 factor maligne 2/config.yaml>).

**Resultats.**

| Conjunt | N | AUC | Sens. | Espec. | F2 | Llindar | AUC pacient | Localització |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [val](<outputs/experiments/20261202-192846_dinov3_vits16 factor maligne 2/resultats_val.json>) | 1408 | 0,899 | 0,904 | 0,759 | 0,811 | 0,5975 | 0,912 | 88,6 % |
| [test](<outputs/experiments/20261202-192846_dinov3_vits16 factor maligne 2/resultats_test.json>) | 2083 | 0,915 | 0,899 | 0,772 | 0,871 | 0,5975 | 0,929 | 88,4 % |

**Conclusions.** La sensibilitat puja a 0,899, però a costa d'AUC i especificitat. **Reforça la conclusió de 6.2:** ponderar la pèrdua i moure el llindar són dues maneres d'arribar al mateix compromís, i la segona no requereix reentrenar. No es demostra cap avantatge global.

#### 6.3.13. DINOv3: augmentació ecogràfica — `20261203-062859_dinov3_vits16 augment_level ultrasound`

**Hipòtesi.** L'augmentació específica d'ecografia (speckle, gamma, CLAHE, atenuació) reduirà el sobreajust observat a 6.3.7 i millorarà la robustesa.

**Configuració.** DINOv3; 384 px; lot 32; 41 èpoques de 100; **augmentació `ultrasound`**; LR 1e-5, backbone ×0,1; llavor 42. [Configuració](<outputs/experiments/20261203-062859_dinov3_vits16 augment_level ultrasound/config.yaml>).

**Resultats.**

| Conjunt | N | AUC | Sens. | Espec. | F2 | Llindar | AUC pacient | Localització |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [val](<outputs/experiments/20261203-062859_dinov3_vits16 augment_level ultrasound/resultats_val.json>) | 1408 | 0,905 | 0,904 | 0,780 | 0,820 | 0,4117 | 0,917 | 91,6 % |
| [test](<outputs/experiments/20261203-062859_dinov3_vits16 augment_level ultrasound/resultats_test.json>) | 2083 | 0,922 | 0,903 | 0,794 | 0,879 | 0,4117 | 0,938 | 90,6 % |

**Conclusions.** Supera el 90 % de sensibilitat al test intern, un dels pocs casos del projecte, amb AUC comparable a la referència. **No s'ha pogut comprovar la part clau de la hipòtesi** —si millora la robustesa externa— perquè no se'n va fer avaluació a TN3K. És la prova més prometedora de cara a treball futur.

#### 6.3.14. DINOv3: dropout 0,2 — `20261203-174831_dinov3_vits16 dropout 02`

**Hipòtesi.** Afegir dropout al capçal reduirà el sobreajust de classificació.

**Configuració.** DINOv3; 384 px; lot 32; 62 èpoques de 100; **dropout 0,2**; LR 1e-5, backbone ×0,1; augmentació `basic`; llavor 42. [Configuració](<outputs/experiments/20261203-174831_dinov3_vits16 dropout 02/config.yaml>).

**Resultats.**

| Conjunt | N | AUC | Sens. | Espec. | F2 | Llindar | AUC pacient | Localització |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [val](<outputs/experiments/20261203-174831_dinov3_vits16 dropout 02/resultats_val.json>) | 1408 | 0,917 | 0,901 | 0,800 | 0,826 | 0,4202 | 0,932 | 92,3 % |
| [test](<outputs/experiments/20261203-174831_dinov3_vits16 dropout 02/resultats_test.json>) | 2083 | 0,931 | 0,901 | 0,809 | 0,880 | 0,4202 | 0,944 | 90,6 % |

**Conclusions.** És la millor AUC de test de tot el projecte (0,931) amb sensibilitat 0,901, i el dropout sembla mitigar el sobreajust. Ara bé, **és una observació exploratòria, no una selecció independent**: la configuració s'ha triat mirant resultats anteriors del mateix conjunt de test, de manera que no compta com a validació neta. Candidata clara a repetició controlada.

#### 6.3.15. DINOv3 a 512 px — `20261204-210633_dinov3_vits16 image 512`

**Hipòtesi.** La resolució de 512 px millorarà la detecció de nòduls petits i dels indicis fins.

**Configuració.** DINOv3; **512 px**; 43 èpoques de 100; LR 1e-5, backbone ×0,1; augmentació `basic`; llavor 42. Cost: unes 24 h, aproximadament 8 vegades més lent per època que a 224 px. [Configuració](<outputs/experiments/20261204-210633_dinov3_vits16 image 512/config.yaml>).

**Resultats.**

| Conjunt | N | AUC | Sens. | Espec. | F2 | Llindar | AUC pacient | Localització |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [val](<outputs/experiments/20261204-210633_dinov3_vits16 image 512/resultats_val.json>) | 1408 | 0,911 | 0,901 | 0,787 | 0,821 | 0,4074 | 0,933 | 91,6 % |
| [test](<outputs/experiments/20261204-210633_dinov3_vits16 image 512/resultats_test.json>) | 2083 | 0,927 | 0,906 | 0,788 | 0,880 | 0,4074 | 0,941 | 91,2 % |

**Conclusions.** Sensibilitat 0,906, la més alta de les proves DINOv3, però AUC, especificitat i localització no milloren la referència de 384 px. **La relació cost/benefici és desfavorable**: 24 h d'entrenament per no superar la referència justifiquen la decisió de treballar a 224–384 px.

#### 6.3.16. DINOv3 v2: canvi de monitor a AUC — `20261206-085129_dinov3_vits16`

**Hipòtesi.** Seleccionar el checkpoint per AUC de validació (en lloc d'especificitat a sensibilitat mínima) i ampliar la paciència millorarà el rendiment global.

**Configuració.** DINOv3; 384 px; lot 32; 50 èpoques de 50; LR 1e-5, backbone ×0,1; **monitor `val_auc`, patience 10**; llavor 42. Temps d'execució 3 h 32 min. [Configuració](outputs/experiments/20261206-085129_dinov3_vits16/config.yaml).

**Resultats.**

| Conjunt | N | AUC | Sens. | Espec. | F2 | Llindar | AUC pacient | Localització |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [val](outputs/experiments/20261206-085129_dinov3_vits16/resultats_val.json) | 1408 | 0,903 | 0,901 | 0,771 | 0,814 | 0,4212 | 0,918 | 89,3 % |
| [test](outputs/experiments/20261206-085129_dinov3_vits16/resultats_test.json) | 2083 | 0,918 | 0,894 | 0,788 | 0,870 | 0,4212 | 0,932 | 88,9 % |

**Conclusions.** Hipòtesi no confirmada: no millora la referència del 25 de novembre en cap mètrica. Canviar el criteri de selecció del checkpoint no canvia el criteri de tria del llindar, i és aquest segon el que fixa el punt d'operació clínic.

#### 6.3.17. ResNet50 v2 — `20261206-174820_resnet50_basic` ⚠️ desviació de configuració

**Hipòtesi.** Comprovar l'efecte del canvi de monitor a AUC sobre la baseline ResNet50, mantenint la resta de la configuració acordada.

**Configuració registrada.** ResNet50; 384 px; lot 32; 99 èpoques de 100; AdamW, LR 1e-5, factor LR backbone ×0,1; monitor `val_auc`, patience 10; llavor 42. Temps d'execució 6 h 36 min. [Configuració](outputs/experiments/20261206-174820_resnet50_basic/config.yaml).

**Resultats.**

| Conjunt | N | AUC | Sens. | Espec. | F2 | Llindar | AUC pacient | Localització |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [val](outputs/experiments/20261206-174820_resnet50_basic/resultats_val.json) | 1408 | 0,868 | 0,901 | 0,632 | 0,761 | 0,3198 | 0,885 | 46,6 % |
| [test](outputs/experiments/20261206-174820_resnet50_basic/resultats_test.json) | 2083 | 0,873 | 0,899 | 0,666 | 0,851 | 0,3198 | 0,894 | 46,9 % |

**L'experiment no respon la hipòtesi**, perquè la configuració executada no és la prevista:

| Paràmetre | Prevista | Registrada al YAML |
|---|---:|---:|
| Learning rate | 0,0003 | 0,00001 |
| Factor LR backbone | 1,0 | 0,1 |
| Resolució | 224 px | 384 px |

**Conclusions.** La degradació (AUC 0,873 i localització 46,9 %) és consistent amb el patró de 6.3.10: un LR efectiu massa baix al capçal impedeix aprendre la caixa. **No es pot atribuir al canvi de monitor**, perquè van canviar tres factors alhora. Cal repetir-la amb els paràmetres acordats; no substitueix la baseline de 6.3.2.

#### 6.3.18. YOLO11m sense mosaic — prova no executada

**Hipòtesi.** L'augmentació mosaic d'Ultralytics, pensada per a escenes amb múltiples objectes, podria perjudicar imatges ecogràfiques amb un únic nòdul centrat; desactivar-la hauria de millorar classificació i localització.

**Configuració prevista.** YOLO11m, 224 px, 30 èpoques, lot 32, `mosaic: 0.0`, comparat amb la referència de 6.3.3 mantenint la resta de condicions i la mateixa funció de puntuació.

**Resultats.** No disponibles: la prova no s'ha arribat a executar per indisponibilitat de l'equip de càlcul.

**Conclusions.** Queda com a treball futur immediat (vegeu [8.3](#83-treball-futur)). És l'única comparació d'un sol factor pendent dins del disseny experimental previst.

---

## 7. Comparació i discussió

### 7.1. Comparació entre arquitectures

Les quatre execucions següents són les de referència del projecte: una per arquitectura, totes amb el mateix split, les mateixes mètriques i el mateix criteri de llindar (sensibilitat ≥ 0,90 a validació). Les configuracions no són idèntiques en resolució ni entrenador: **és una comparació d'arquitectures tal com s'han pogut entrenar, no un estudi controlat d'un sol factor**.

**Validació ThyroidXL** (N = 1.408; la sensibilitat és 0,901 per construcció):

| Model | Fam. | AUC | AUC pacient | Sens. | Espec. | F2 | Localització | mAP |
|---|:--:|---:|---:|---:|---:|---:|---:|---:|
| [**ResNet50**](outputs/experiments/20261124-194225_resnet50_basic) ⁽¹⁾ | A | **0,934** | **0,949** | 0,901 | **0,842** | **0,844** | 95,4 % | 0,428 |
| [DINOv3 ViT-S/16](outputs/experiments/20261125-190006_dinov3_vits16) ⁽²⁾ | A | 0,922 | 0,942 | 0,901 | 0,824 | 0,836 | 92,5 % | 0,349 |
| [YOLOX-M](outputs/experiments/20261126-013449_yolox_m) ⁽³⁾ | B | 0,914 | 0,923 | 0,901 | 0,817 | 0,833 | **96,7 %** | 0,509 |
| [YOLO11m](outputs/experiments/20261124-210316_yolo11m_yolo11m) ⁽⁴⁾ | B\* | 0,925 | 0,937 | 0,901 | 0,796 | 0,824 | 96,6 % | **0,555** |

**Test intern ThyroidXL** (N = 2.083, amb el llindar heretat de validació):

| Model | AUC | AUC pacient | Sens. | Espec. | F2 | Localització | mAP | mAP50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **ResNet50** | **0,930** | 0,946 | 0,857 | **0,849** | 0,852 | 94,7 % | 0,432 | 0,851 |
| DINOv3 ViT-S/16 | 0,928 | 0,941 | 0,880 | 0,825 | 0,866 | 91,5 % | 0,369 | 0,803 |
| YOLOX-M | 0,916 | 0,922 | 0,885 | 0,818 | 0,869 | **96,4 %** | 0,514 | 0,859 |
| YOLO11m | 0,929 | **0,949** | **0,895** | 0,811 | **0,876** | 96,3 % | **0,556** | **0,880** |

⁽¹⁾ 224 px · AdamW, LR 3·10⁻⁴, backbone ×1 · lot 32 · 19 èpoques (màx. 30)
⁽²⁾ 224 px · AdamW, LR 1·10⁻⁴, backbone ×0,1 · lot 32 · 15 èpoques (màx. 30)
⁽³⁾ 384 px · AdamW, LR 1·10⁻⁵ · lot 16 · 16 èpoques (màx. 100)
⁽⁴⁾ 224 px · entrenador d'Ultralytics (optimitzador auto, lr0 0,01) · lot 32 · 30 èpoques
Totes: augmentació `basic`, letterbox, label smoothing 0,05, scheduler cosine amb warmup, llavor 42, early stopping a validació.

**Lectura dels resultats.**

- **Les diferències de classificació són petites** (AUC 0,914–0,934 a validació) i els intervals de confiança se solapen. No s'ha fet cap prova estadística aparellada, de manera que no es pot afirmar la superioritat d'una arquitectura sobre una altra en AUC.
- **Els classificadors discriminen millor:** la família A obté especificitats de 0,824–0,842 davant de 0,796–0,817 dels detectors, amb la sensibilitat fixada al mateix valor.
- **Els detectors localitzen millor:** 96–97 % davant de 92–95 %, i la diferència en mAP és molt més gran (0,51–0,56 davant de 0,35–0,43), cosa esperable perquè el capçal de caixa de la família A no fa supervisió multiescala.
- **La sensibilitat no es conserva de validació a test.** Fixada a 0,901 a validació, al test cau a 0,857–0,895. L'explicació més plausible és el canvi de prevalença (26,6 % → 46,7 %) amb un llindar que no es recalibra.
- **L'agregació per pacient ajuda:** l'AUC per pacient és sistemàticament superior a la d'imatge (0,946 davant de 0,930 en el model final), perquè n'hi ha prou que una de les vistes del pacient sigui concloent.

**Model final: ResNet50** ([`20261124-194225_resnet50_basic`](outputs/experiments/20261124-194225_resnet50_basic)). Es tria perquè obté la millor AUC, la millor especificitat i la millor F2, i perquè el projecte prioritza la classificació per sobre de la localització; tot i això, localitza el nòdul en el 94,7 % de les imatges, a poca distància dels detectors. És a més el model més senzill i més barat d'entrenar dels quatre.

### 7.2. Comparació amb el benchmark publicat del dataset

El model final s'avalua sobre **el mateix conjunt de test oficial** (739 pacients) que utilitzen els autors del dataset, cosa que permet una comparació directa amb les taules 2 i 3 del treball original (Viet et al., MICCAI 2025).

| Model | Accuracy | Precisió | Sens. | F1 | Espec. | Sens. pacient | Espec. pacient | mAP | mAP50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ResNet50 (paper) | 0,826 | 0,793 | 0,846 | 0,806 | 0,806 | 0,867 | 0,806 | – | – |
| VGG-13 BN (millor classificador del paper) | 0,830 | 0,796 | 0,855 | 0,824 | 0,809 | 0,853 | 0,824 | – | – |
| YOLOX-M (millor detector del paper) | – | 0,906 | 0,830 | 0,866 | **0,925** | 0,873 | **0,930** | **0,580** | **0,904** |
| **ResNet50 (nostre)** | **0,853** | 0,832 | **0,857** | **0,844** | 0,849 | **0,890** | 0,855 | 0,432 | 0,851 |

**Lectura.** En classificació, la nostra baseline **supera el ResNet50 del paper en totes les mètriques** i també el seu millor classificador (VGG-13 BN) en accuracy, precisió, sensibilitat, F1 i especificitat. En detecció, el YOLOX-M del paper continua per davant: entrenen a 640 px amb 8 GPU A100, mentre que nosaltres treballem a 384 px amb una sola GPU de 12 GB, i la diferència de mAP (0,580 davant de 0,432) és coherent amb aquesta limitació.

Cal una precaució: **el paper no especifica quin llindar de decisió utilitza**, mentre que el nostre està fixat explícitament a validació amb el criteri de sensibilitat ≥ 0,90. Les mètriques dependents del llindar (accuracy, precisió, sensibilitat, especificitat, F1) no són, doncs, estrictament homologables; l'AUC ho seria, però el paper no la publica.

### 7.3. Generalització a un centre extern (TN3K)

**Hipòtesi.** El canvi d'equip, de protocol d'adquisició i de distribució de casos reduirà el rendiment, especialment l'especificitat i la localització.

**Configuració.** Avaluació sobre TN3K sense entrenar-hi ni reajustar el llindar, que es manté el que es va triar a la validació de ThyroidXL. Es fan servir els dos conjunts externs disponibles: el test oficial (614 imatges, el que utilitza la literatura) i TN3K sencer (3.493 imatges, test i trainval). Només es comparen resultats interns i externs **de la mateixa execució**. Com que TN3K no té identificador de pacient, només hi ha mètriques per imatge.

**Resultats del model final.** L'avaluació es va executar el 12 de desembre de 2026 a partir del checkpoint `best_model.pt` del model final (ResNet50, 224 px), amb llindar 0,2349 fixat a validació. Els fitxers són a [`outputs/experiments/20261212-144100_resnet50_basic_FINAL`](outputs/experiments/20261212-144100_resnet50_basic_FINAL/NOTA.md):

| Conjunt | N | Malignes | AUC | Sens. | Espec. | F2 | Localització | mAP | mAP50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [ThyroidXL validació](outputs/experiments/20261212-144100_resnet50_basic_FINAL/resultats_val.json) | 1.408 | 26,6 % | 0,926 | 0,901 | 0,841 | 0,844 | 93,8 % | 0,378 | 0,797 |
| [ThyroidXL test](outputs/experiments/20261212-144100_resnet50_basic_FINAL/resultats_test.json) | 2.083 | 46,7 % | 0,934 | 0,891 | 0,831 | 0,876 | 94,6 % | 0,401 | 0,848 |
| [**TN3K test oficial**](outputs/experiments/20261212-144100_resnet50_basic_FINAL/resultats_tn3k.json) | 614 | 38,4 % | **0,814** | 0,826 | 0,611 | 0,758 | 65,5 % | 0,182 | 0,423 |
| [**TN3K sencer**](outputs/experiments/20261212-144100_resnet50_basic_FINAL/resultats_tn3k_tot.json) | 3.493 | 34,6 % | **0,813** | 0,815 | 0,649 | 0,744 | 67,3 % | 0,165 | 0,427 |

Matriu de confusió a TN3K sencer: 986 VP, 224 FN, 801 FP, 1.482 VN. Al test oficial: 195 VP, 41 FN, 147 FP, 231 VN.

Respecte del test intern del mateix model, l'AUC baixa 12 punts, l'especificitat entre 18 i 22, i la localització entre 27 i 29. Els dos conjunts externs donen pràcticament el mateix valor (AUC 0,814 i 0,813) amb mides molt diferents, cosa que indica que **la caiguda no és un artefacte de la mida del test extern**. El símptoma principal és l'explosió de falsos positius: 801 sobre 2.283 imatges benignes a TN3K sencer, davant de 188 sobre 1.111 al test intern.

**El mateix patró en una segona arquitectura.** YOLO11m de 224 px, l'altre model de referència amb avaluació externa, mostra una degradació equivalent, de manera que no és un comportament particular de ResNet50:

| Execució | Conjunt | AUC | Sens. | Espec. | Localització |
|---|---|---:|---:|---:|---:|
| [YOLO11m 224 px](outputs/experiments/20261124-210316_yolo11m_yolo11m) | test intern | 0,929 | 0,895 | 0,811 | 96,3 % |
| | **tn3k** | **0,804** | 0,775 | 0,688 | 74,1 % |

Les altres dues execucions amb TN3K apunten en la mateixa direcció: [YOLO11m de 384 px](outputs/experiments/20261201-145715_yolo11m) passa d'AUC 0,917 a 0,804 amb l'especificitat caient de 0,764 a 0,590, i [DINOv3 amb LR 1e-6](outputs/experiments/20261130-201348_dinov3_vits16) passa de 0,798 a 0,730; aquesta última, però, ja era un model degradat internament (vegeu 6.3.10) i no aporta gaire a la lectura. **No hi ha mesura externa per a DINOv3 de referència ni per a YOLOX-M.**

**Conclusions.** La hipòtesi es confirma. En les quatre mesures vàlides l'AUC cau entre 7 i 12 punts i la localització entre 22 i 29, i la degradació és consistent entre arquitectures. Ara bé, **l'AUC es manté per sobre de 0,80**: el model continua ordenant raonablement els casos fora del centre d'origen, i el que deixa de ser vàlid és el punt d'operació, perquè el llindar triat sobre la distribució de ThyroidXL no es trasllada a un altre equip i un altre protocol. Això és una bona notícia metodològica: suggereix que el problema és de **calibratge i de llindar**, no necessàriament de representacions apreses, i que recalibrar amb una mostra etiquetada del centre de destinació podria recuperar bona part de l'especificitat perduda. La localització, en canvi, cau per motius addicionals que no es resolen amb el llindar (caixes derivades de màscares, més ajustades, i un 7 % d'imatges amb un segon nòdul gran).

### 7.4. Incidència de puntuació en YOLO11m

Després del NMS, Ultralytics retorna una sola classe per caixa. El càlcul inicial de P(maligne) assignava zero quan no hi havia cap caixa maligna, cosa que produïa empats massius a zero i feia que el llindar que garanteix sensibilitat ≥ 0,90 fos exactament 0: totes les imatges es classificaven com a malignes (sensibilitat 1, especificitat 0). És el cas de 6.3.9.

El codi actual de [`src/entrenar_yolo.py`](src/entrenar_yolo.py) compara les evidències màximes de les dues classes mitjançant `m / (m + b)`, amb un valor substitutiu petit quan falta una classe. L'execució de l'1 de desembre (6.3.11) ja té un llindar positiu i no és degenerada. **La puntuació resultant no és una probabilitat calibrada**, i els JSON anteriors a la correcció conserven els valors antics: cal reavaluar els pesos originals si se'n volen comparar les xifres.

### 7.5. Anàlisi qualitativa dels errors

Els encerts més segurs corresponen a nòduls grans, ben delimitats i amb trets ecogràfics clars. Els errors es concentren en tres patrons:

1. **Caixa ben situada, classe equivocada.** El model localitza el nòdul però li assigna la classe contrària; és l'error més freqüent entre els malignes amb probabilitat molt baixa.
2. **Caixa mal situada i classe equivocada.** Típicament en nòduls petits o amb contorn poc definit.
3. **Caixa mal situada, classe correcta.** La classificació no depèn només de la regió localitzada, cosa que suggereix que el capçal de classe utilitza context global de la imatge.

Les corbes de validació mostren **sobreajust en la component de classificació** mentre la pèrdua de caixa continua baixant; aquest patró va motivar les proves de dropout i d'augmentació ecogràfica de desembre (6.3.13 i 6.3.14).

![Corbes de pèrdua del model final](outputs/experiments/20261124-194225_resnet50_basic/corbes_perdues.png)

### 7.6. Comparabilitat entre experiments

Hi ha **17 carpetes d'execució** amb mètriques a `outputs/experiments/`, incloses la prova funcional local i l'execució degenerada. Tres advertències per llegir-les:

- Moltes comparacions **canvien més d'un factor alhora** (resolució, LR i weight decay a 6.3.6; tres paràmetres a 6.3.17). Allà on passa, s'indica explícitament i no s'atribueix l'efecte a cap factor concret.
- Les proves de desembre (6.3.12 a 6.3.16) es van dissenyar mirant resultats previs del mateix conjunt de test. Són **exploratòries**: els seus millors valors no s'han de llegir com una selecció independent, i per això el model final és la referència de novembre i no la millor AUC de test del projecte.
- No hi ha repeticions amb llavors diferents, de manera que no es disposa d'una estimació de la variabilitat per reinicialització.

---

## 8. Conclusions, limitacions i treball futur

### 8.1. Conclusions

1. **Al centre d'origen el sistema funciona i iguala o supera el benchmark publicat del dataset.** El model final obté AUC 0,930 al test intern (0,946 per pacient) i localitza el nòdul en el 94,7 % de les imatges, superant el ResNet50 i el millor classificador del treball original sobre el mateix conjunt de test.
2. **Un model senzill n'hi ha prou.** ResNet50 iguala o supera DINOv3 i els detectors amb la mateixa avaluació, amb menys cost computacional. El preentrenament fundacional no ha aportat cap avantatge mesurable en aquest domini.
3. **Classificar i localitzar són objectius diferents.** Els detectors localitzen millor (96–97 % davant de 92–95 %) i els classificadors discriminen millor (especificitat 0,82–0,84 davant de 0,80–0,82), de manera consistent entre execucions.
4. **El punt d'operació és una decisió explícita, no un subproducte.** Fixar el llindar a validació amb sensibilitat ≥ 0,90 fa comparables arquitectures molt diferents, i resulta més eficaç que modificar la pèrdua per desplaçar el compromís.
5. **Fora del centre d'origen encara no transfereix.** L'AUC es manté per sobre de 0,80 a TN3K —mesurat tant sobre el test oficial com sobre el conjunt sencer—, però el punt d'operació es degrada: l'especificitat del model final baixa a 0,61–0,65 i la localització al 65–67 %.

### 8.2. Limitacions

- **Dependència del centre.** Totes les imatges d'entrenament provenen d'un sol hospital i d'un sol equip. En un centre extern el rendiment baixa, sobretot l'especificitat.
- **Sempre hi ha exactament un nòdul.** Cada imatge d'entrenament en conté un, de manera que el model **mai no té l'opció d'afirmar que no n'hi ha cap**, ni de marcar-ne diversos. És una limitació estructural de cara a l'ús real.
- **El conjunt de prova no reflecteix la població.** Gairebé la meitat dels casos de test són malignes, molt per sobre del 7–15 % poblacional. En ús real hi hauria força més falsos positius dels que suggereixen aquests valors predictius.
- **La sensibilitat objectiu no es garanteix al test** (0,857 davant de l'objectiu de 0,90), perquè el llindar no es recalibra entre conjunts amb prevalences diferents.
- **Comparacions no sempre controlades**, sense repeticions amb llavors diferents ni proves estadístiques aparellades.
- **Avaluació externa incompleta:** no totes les arquitectures tenen mesures a TN3K, i TN3K no té identificador de pacient, de manera que no s'hi poden calcular mètriques per pacient.
- **No s'ha comparat el sistema amb radiòlegs** ni amb la categoria TI-RADS sobre una mateixa cohort. Els intervals bootstrap no substitueixen una validació clínica prospectiva.

### 8.3. Treball futur

Per ordre de prioritat:

1. **Completar l'avaluació externa** de DINOv3 i YOLOX-M a TN3K (ResNet50 i YOLO11m ja la tenen), i reentrenar ResNet50 amb la configuració de referència per tenir val, test i TN3K d'un sol entrenament.
2. **Executar la prova pendent de YOLO11m sense mosaic** (6.3.18), l'única comparació d'un sol factor que queda oberta.
3. **Repetir ResNet50 v2** amb la configuració acordada, per respondre realment la pregunta sobre el monitor de selecció.
4. **Calibrar les probabilitats** (Platt o isotònica) sobre validació i estudiar la readaptació del llindar per centre. Qualsevol ajust de llindar sobre TN3K requeriria un tercer conjunt extern independent per avaluar-lo.
5. **Reduir el sobreajust** combinant dropout i augmentació ecogràfica, que per separat ja han donat senyals favorables.
6. **Provar ensembles** d'un model de la família A i un detector, per aprofitar que un discrimina millor i l'altre localitza millor.
7. **Entrenar amb imatges sense nòdul i amb múltiples nòduls**, per eliminar la limitació estructural descrita a 8.2.
8. **Validació amb radiòlegs**, comparant el sistema amb la categorització TI-RADS sobre la mateixa cohort.

---

## 9. Organització del repositori

| Ruta | Contingut |
|---|---|
| `src/crear_split.py`, `dataset.py`, `split.csv` | Inventari, partició per pacient i càrrega de dades |
| `src/preparar_tn3k.py`, `transforms.py` | Preparació del conjunt extern i preprocessament |
| `src/model.py`, `losses.py`, `optimizers.py`, `train.py` | Models, pèrdues, optimitzadors i bucle d'entrenament |
| `src/main_train.py`, `entrenar_yolo.py`, `llancar_proves.py` | Punts d'entrada i llançador seqüencial |
| `src/metrics.py`, `avaluar_model.py` | Mètriques, selecció de llindar i figures |
| `src/comprovar_transforms.py`, `comprovar_metrics.py` | Comprovacions del preprocessament i de les mètriques |
| `src/comparar_caixes.py`, `resum_resultats.py` | Comparatives visuals i taules de resum |
| `src/configs/` | Configuracions YAML |
| `check/` | Resultats de les comprovacions de preprocessament, mètriques i optimització |
| `outputs/experiments/` | Una carpeta per execució: configuració, historial, JSON, CSV i figures |
| `outputs/logs/` | Registres i resums de les tandes |
| `docs/` | Manuals i documentació metodològica de l'equip |

**Flux del codi.** `configuracio.py` llegeix el YAML → `dataset.py` aplica el split per pacient amb `transforms.py` → es construeixen model, pèrdua i optimitzador → `train.py` entrena amb early stopping → `avaluar_model.py` calcula mètriques i figures amb `metrics.py`. Per a YOLO11 el punt d'entrada és `entrenar_yolo.py`: les fases de dades i d'avaluació són les mateixes, i el model i l'entrenament són d'Ultralytics. **Com que l'avaluació és comuna, els resultats són comparables.**

**Normes del repositori.** Els datasets i els checkpoints no es publiquen. Cal fer servir rutes relatives i respectar les extensions i els finals de línia gestionats a `.gitattributes`. Per actualitzar l'entorn: `git pull` i `conda env update -f environment.yml --prune`.

---

## 10. Referències

- Haugen, B. R. et al. (2015). *2015 American Thyroid Association Management Guidelines for Adult Patients with Thyroid Nodules and Differentiated Thyroid Cancer*. Thyroid, 26(1), 1–133. — Referència clínica de prevalença i malignitat.
- Viet, H. D. et al. (2025). *ThyroidXL: Expert-Labeled, Pathology-Validated Thyroid Ultrasound Dataset*. MICCAI 2025. — Dataset principal i benchmark de comparació (taules 2 i 3).
- [TN3K (distribució utilitzada)](https://huggingface.co/datasets/haifan-gong/TN3K). — Conjunt de test extern.
- [DINOv3](https://github.com/facebookresearch/dinov3) (Meta AI) · [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) · [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics) (AGPL-3.0).
- Documentació interna: [manual de proves finals](docs/Manual_proves_finals.pdf), [fases del pipeline](docs/explicacio_fases_1-3.pdf), [explicació de les mètriques](docs/explicacio_metrics.pdf), [documentació del codi](src/README.md).

**Llicències i ús de dades.** Ultralytics es distribueix sota AGPL-3.0, cosa que condiciona la redistribució de codi derivat. Les dades mèdiques no es publiquen en aquest repositori i el seu ús queda subjecte a les condicions de cada dataset. Aquest treball és un prototip acadèmic de suport a la decisió i **no és un dispositiu de diagnòstic clínic**.
