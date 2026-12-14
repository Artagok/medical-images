# Avaluació externa del model final (ResNet50) — TN3K

Carpeta d'**avaluació**, no d'entrenament: no hi ha `history.json` perquè aquí no s'hi ha entrenat res.
Conté les mètriques, les prediccions i les figures de l'avaluació del checkpoint final sobre els quatre
conjunts disponibles.

## Procedència

- **Checkpoint:** `best_model.pt` lliurat per l'equip l'11 de desembre de 2026 (96,5 MB).
  No és en aquesta carpeta: `.gitignore` exclou `*.pt` i `*.pth`. Cal demanar-lo a l'equip per
  reproduir o ampliar aquesta avaluació.
- **Avaluació:** executada el 12 de desembre de 2026 a CPU (`device: cpu` al `config.yaml`),
  amb `src/avaluar_model.py` i el llindar fixat a la validació de ThyroidXL, aplicat sense
  reajustar-lo a cap altre conjunt.
- **Configuració del model:** ResNet50, 224 px, AdamW, LR 3e-4, factor LR backbone 1,0, lot 32,
  weighted CE + L1/GIoU, label smoothing 0,05, llavor 42. És la mateixa configuració que
  `20261124-194225_resnet50_basic`.

## No és el mateix entrenament que `20261124-194225_resnet50_basic`

Tot i compartir configuració, els pesos són d'un entrenament diferent. Les probabilitats per imatge
no coincideixen i les mètriques internes tampoc:

| | `20261124-194225` | Aquesta carpeta |
|---|---:|---:|
| Llindar triat a validació | 0,2349 | **0,5387** |
| AUC validació | 0,9339 | 0,9262 |
| AUC test | 0,9301 | **0,9344** |
| Sensibilitat test | 0,8570 | **0,8909** |
| Especificitat test | 0,8488 | 0,8308 |
| Localització test | 95,4 % | 94,6 % |

**No barregeu files de les dues carpetes en una mateixa taula.** Per a qualsevol comparació que
inclogui el conjunt extern, feu servir les quatre files d'aquesta carpeta, que sí que són del mateix
model i del mateix llindar.

## Resultats

| Conjunt | N | Malignes | AUC | Sens. | Espec. | F2 | Localització | mAP | mAP50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [val](resultats_val.json) | 1.408 | 26,6 % | 0,926 | 0,901 | 0,841 | 0,844 | 93,8 % | 0,378 | 0,797 |
| [test](resultats_test.json) | 2.083 | 46,7 % | 0,934 | 0,891 | 0,831 | 0,876 | 94,6 % | 0,401 | 0,848 |
| [tn3k](resultats_tn3k.json) (test oficial) | 614 | 38,4 % | 0,814 | 0,826 | 0,611 | 0,758 | 65,5 % | 0,182 | 0,423 |
| [tn3k_tot](resultats_tn3k_tot.json) (sencer) | 3.493 | 34,6 % | 0,813 | 0,815 | 0,649 | 0,744 | 67,3 % | 0,165 | 0,427 |

Matrius de confusió: test oficial de TN3K 195 VP / 41 FN / 147 FP / 231 VN; TN3K sencer
986 VP / 224 FN / 801 FP / 1.482 VN.

TN3K no té identificador de pacient, de manera que els conjunts externs només tenen mètriques
per imatge.

## Com reproduir-ho

Amb el `best_model.pt` dins d'aquesta carpeta i TN3K preparat a `datasets/TN3K_preparat/`:

```bash
python src/avaluar_model.py --experiment outputs/experiments/20261212-144100_resnet50_basic_FINAL --datasets val test tn3k tn3k_tot
```
