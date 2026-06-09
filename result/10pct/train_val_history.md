# TransFG 10pct — train/val history (과적합 점검, step 기준)

eval_every 1000 step (8회). best balanced_acc 70.83% @ step 8000.

| step | val_loss | val_acc1 | val_balanced_acc |
|---:|---:|---:|---:|
| 1000 | 1.044 | 46.48 | 49.59 |
| 2000 | 1.015 | 49.93 | 56.13 |
| 3000 | 0.861 | 62.69 | 55.87 |
| 4000 | 0.875 | 60.91 | 63.94 |
| 5000 | 0.740 | 68.71 | 66.46 |
| 6000 | 0.727 | 70.32 | 68.63 |
| 7000 | 0.744 | 70.97 | 70.49 |
| 8000 | 0.760 | 70.94 | **70.83** |

## 과적합 진단
- val_loss 최저 0.727 @ step 6000 → step 8000 0.760 (소폭 상승). 약한 과적합 신호 가능성, 그러나 balanced_acc는 끝까지 상승.
- balanced_acc step 1000→8000 단조 상승(49.59 → 70.83, step 2→3 미미한 dip 외 일관) → **미수렴(undertrained)**, 더 학습 시 향상 여지.
- 25pct(71.85%)와 패턴 유사: val_loss 후반 평탄/소폭 상승, balanced_acc 미수렴. 두 crop이 동일 hyperparameter라 비교 공정.
- 전체 곡선: `overfit_curve.png`
