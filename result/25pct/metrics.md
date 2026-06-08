# TransFG 25pct — metrics (Bogonet 3-class)

- model: TransFG (ViT-B/16, 448), Cars-init, crop **25pct**, 8,000 step
- data: split02 val 3,369, WeightedRandomSampler
- **balanced accuracy = 71.85%**, acc1 = 72.63%  (best @ step 8000)

## per-class (precision / recall / f1, %)
| class | precision | recall | f1 |
|---|---:|---:|---:|
| cut | 83.2 | 73.8 | 78.2 |
| danger | 64.8 | 72.2 | 68.3 |
| excluded | 59.8 | 69.5 | 64.3 |
| **avg** | **69.2** | **71.85** | **70.3** |

## confusion matrix (행=정답, 열=예측)
| true\pred | cut | danger | excluded |
|---|---:|---:|---:|
| cut | 1345 | 303 | 174 |
| danger | 181 | 708 | 91 |
| excluded | 91 | 82 | 394 |

## note
- danger recall {R['danger']:.1f}% (FN: danger→cut {CM['danger'][0]}, danger→excluded {CM['danger'][2]}).
- 학습 추이: train_val_history.md / overfit_curve.png
