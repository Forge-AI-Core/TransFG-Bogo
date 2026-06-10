# TransFG 0pct — metrics (Bogonet 3-class)

- model: TransFG (ViT-B/16, 448), Cars-init, crop **0pct** (no surrounding context, tight bbox)
- data: split02 val 3,369, WeightedRandomSampler
- **balanced accuracy = 67.42%**, acc1 = 67.32%  (best @ step 8000)

## per-class (precision / recall / f1, %)
| class | precision | recall | f1 |
|---|---:|---:|---:|
| cut | 79.4 | 68.4 | 73.5 |
| danger | 57.8 | 63.7 | 60.6 |
| excluded | 55.3 | 70.2 | 61.9 |
| **avg** | **64.2** | **67.42** | **65.3** |

## confusion matrix (행=정답, 열=예측)
| true\pred | cut | danger | excluded |
|---|---:|---:|---:|
| cut | 1246 | 366 | 210 |
| danger | 244 | 624 | 112 |
| excluded | 79 | 90 | 398 |

## note
- danger recall 63.7% — 위험물 약 36.3% 놓침 (FN: danger→cut 244, danger→excluded 112). 25pct(72.2%) 대비 −8.5%p, 10pct(66.3%) 대비 −2.6%p — **컨텍스트가 없을 때 위험물 분류가 가장 약함**.
- excluded recall 70.2% — 25pct(69.5%) 비슷, 10pct(73.5%)보다 살짝 낮음.
- cut recall 68.4% — 3 crop 중 가장 낮음. 절단면은 객체 자체 특징이라 컨텍스트 영향이 작을 거라 예상했으나, 0pct가 가장 낮음 = bbox가 너무 타이트해 절단 패턴까지 잘라낸 것으로 추정.
- 학습 추이: train_val_history.md / overfit_curve.png
