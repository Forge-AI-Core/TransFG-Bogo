# Test Eval — TransFG-Bogo 0pct crop

- Checkpoint: `/home/changilkim/Documents/aiffel_class/AiffelThon01/output/bogonet_from_cars_0pct/transfg_bogonet_from_cars_0pct_checkpoint.bin`
- Val set    : split02 val (3369 장)
- Test set   : `testset/crops_0pct` (326 장)
- Test class counts (cut/danger/excluded): [33, 266, 27]  (※ danger 압도)

## Validation 에서 결정한 τ*

- **τ\* = 0.55** (val balanced_acc 최대)
- 규칙: `P(danger) ≥ τ → danger; 아니면 argmax({cut, excluded})`
- Val balanced_acc(τ\*) = 0.6760
- 참고 — F-beta(0.5) 최대 τ = 0.75, fbeta=0.6538

(threshold sweep 전체: [`threshold_sweep.md`](threshold_sweep.md))

## Test 결과 — A. argmax

| class | precision | recall | f1 | support |
|---|---:|---:|---:|---:|
| cut      |  12.05 |  30.30 |  17.24 |    33 |
| danger   |  83.42 |  58.65 |  68.87 |   266 |
| excluded |  14.29 |  29.63 |  19.28 |    27 |

- Accuracy = **53.37%**
- Balanced acc = **39.53%**

### Confusion matrix (argmax)
```
              cut  danger  excluded
  cut         10     20        3
  danger      65    156       45
  excluded     8     11        8
```

## Test 결과 — B. τ\*=0.55 적용

| class | precision | recall | f1 | support |
|---|---:|---:|---:|---:|
| cut      |  10.00 |  30.30 |  15.04 |    33 |
| danger   |  82.42 |  51.13 |  63.11 |   266 |
| excluded |  13.11 |  29.63 |  18.18 |    27 |

- Accuracy = **47.24%**
- Balanced acc = **37.02%**

### Confusion matrix (τ\* 적용)
```
              cut  danger  excluded
  cut         10     19        4
  danger      81    136       49
  excluded     9     10        8
```

## PR Curve (one-vs-rest, test)

| class | AP |
|---|---:|
| cut | 0.1240 |
| danger | 0.8220 |
| excluded | 0.1091 |
| **mean AP** | **0.3517** |

![PR curves](pr_curve.png)

## Confusion Matrix

![Confusion matrix](confusion_matrix.png)
