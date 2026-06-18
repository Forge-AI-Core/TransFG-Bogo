# Test Eval — TransFG-Bogo 25pct crop

- Checkpoint: `/home/changilkim/Documents/aiffel_class/AiffelThon01/output/bogonet_from_cars/transfg_bogonet_from_cars_checkpoint.bin`
- Val set    : split02 val (3369 장)
- Test set   : `testset/crops_25pct` (326 장)
- Test class counts (cut/danger/excluded): [33, 266, 27]  (※ danger 압도)

## Validation 에서 결정한 τ*

- **τ\* = 0.50** (val balanced_acc 최대)
- 규칙: `P(danger) ≥ τ → danger; 아니면 argmax({cut, excluded})`
- Val balanced_acc(τ\*) = 0.7214
- 참고 — F-beta(0.5) 최대 τ = 0.85, fbeta=0.7102

(threshold sweep 전체: [`threshold_sweep.md`](threshold_sweep.md))

## Test 결과 — A. argmax

| class | precision | recall | f1 | support |
|---|---:|---:|---:|---:|
| cut      |  16.25 |  39.39 |  23.01 |    33 |
| danger   |  81.58 |  58.27 |  67.98 |   266 |
| excluded |  10.71 |  22.22 |  14.46 |    27 |

- Accuracy = **53.37%**
- Balanced acc = **39.96%**

### Confusion matrix (argmax)
```
              cut  danger  excluded
  cut         13     18        2
  danger      63    155       48
  excluded     4     17        6
```

## Test 결과 — B. τ\*=0.50 적용

| class | precision | recall | f1 | support |
|---|---:|---:|---:|---:|
| cut      |  15.48 |  39.39 |  22.22 |    33 |
| danger   |  81.18 |  56.77 |  66.81 |   266 |
| excluded |  10.71 |  22.22 |  14.46 |    27 |

- Accuracy = **52.15%**
- Balanced acc = **39.46%**

### Confusion matrix (τ\* 적용)
```
              cut  danger  excluded
  cut         13     18        2
  danger      67    151       48
  excluded     4     17        6
```

## PR Curve (one-vs-rest, test)

| class | AP |
|---|---:|
| cut | 0.1433 |
| danger | 0.8126 |
| excluded | 0.1105 |
| **mean AP** | **0.3555** |

![PR curves](pr_curve.png)

## Confusion Matrix

![Confusion matrix](confusion_matrix.png)
