# parameters — TransFG (crop 0pct)

> 학습 하이퍼파라미터(재현용). 실행: `run_bogonet_train.py` → `trainer.train()`. split02, leakage 0.

## 재현 명령
```bash
python run_bogonet_train.py --steps 8000 --expansion 0pct --eval_every 500
```

## 모델 / 초기화
| 항목 | 값 |
|---|---|
| backbone | ViT-B_16 (ViT-Base/16) |
| 입력 해상도 | 448 |
| patch split | overlap, slide_step 12 (→ 37×37 tokens) |
| init | **Cars checkpoint** backbone (CUB→Aircraft→Cars 체인), part_head(196→3) 재초기화 |
| #params | ~86M |
| num_classes | 3 (cut/danger/excluded) |
| zero_head | True |
| smoothing_value | 0.0 |

## 학습 (optimizer/scheduler)
| 항목 | 값 |
|---|---|
| train / eval batch | 8 / 8 |
| num_steps | 8000 |
| optimizer | SGD (momentum 0.9) |
| weight_decay | 0.0 |
| learning_rate | 3e-2 |
| scheduler | WarmupCosineSchedule |
| warmup_steps | 500 |
| decay_type | cosine |
| fp16 | True |
| gradient_accumulation_steps | 1 |
| max_grad_norm | 1.0 |
| num_workers | 16 |

## 불균형 / 평가
| 항목 | 값 |
|---|---|
| sampler | WeightedRandomSampler (balanced=True, train만) |
| best checkpoint 기준 | **balanced_acc** |

## transform
| train | Resize(600) → RandomCrop(448) → HFlip → Normalize(ImageNet) |
| eval | Resize(600) → CenterCrop(448) → Normalize(ImageNet) |

## 데이터
| split | split02 (image-level, leakage 0; ProtoPFormer와 동일 val) |
| crop | crops_0pct (annotation bbox 그대로, 컨텍스트 padding 없음) |
| val | 3,369 (cut 1,822 / danger 980 / excluded 567) |

## 주의
- 8000 step **미수렴** (25pct·10pct와 동일 조건, balanced_acc step 8000까지 단조 상승) → 절대 우열보다 경향으로 해석.
- 25pct·10pct와 동일 hyperparameter, `--expansion`만 다름 → crop 효과 정량 비교 가능.
