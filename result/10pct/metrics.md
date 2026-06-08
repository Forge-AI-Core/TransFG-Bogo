# TransFG 10pct — metrics (Bogonet 3-class)

- model: TransFG (ViT-B/16, 448), Cars-init, crop **10pct**, 8,000 step
- data: split02 val 3,369, WeightedRandomSampler
- **balanced accuracy = 70.83%**, acc1 = 70.94%  (best @ step 8000)

## per-class (precision / recall / f1, %)
| class | precision | recall | f1 |
|---|---:|---:|---:|
| cut | 81.1 | 72.6 | 76.6 |
| danger | 62.6 | 66.3 | 64.4 |
| excluded | 59.7 | 73.5 | 65.9 |
| **avg** | **67.8** | **70.83** | **69.0** |

## confusion matrix (행=정답, 열=예측)
| true\pred | cut | danger | excluded |
|---|---:|---:|---:|
| cut | 1323 | 328 | 171 |
| danger | 220 | 650 | 110 |
| excluded | 89 | 61 | 417 |

## note
- danger recall 66.3% — 위험물 약 33.7% 놓침 (FN: danger→cut 220, danger→excluded 110). 25pct(danger recall 72.2%) 대비 −5.9%p 하락 → **컨텍스트가 줄어들 때 위험물 분류가 약해지는 경향**.
- excluded recall 73.5% — 25pct(69.5%)보다 +4.0%p 더 좋음. 타이트한 crop이 "제외품"의 본체 특징을 더 또렷이 보여주는 경향.
- 학습 추이: train_val_history.md / overfit_curve.png
