"""
TransFG Bogonet 위험물 분류 학습 (Stanford Cars checkpoint 초기화)

전제: 팀 공통 split02 (Bogonet_data/split02/classification_split/crops_*_split/{train,val}/{class}/) 사용.
      image-level split(leakage 0), ProtoPFormer와 동일 데이터 → 모델 간 공정 비교.

처음 실행:
    TransFG_venv/bin/python run_bogonet_train.py --steps 5000
이어서:
    TransFG_venv/bin/python run_bogonet_train.py --steps 5000 --resume

불균형 대응(1차): WeightedRandomSampler (--balanced, 기본 on). modeling.py 무수정.
  → class-weighted loss / Focal 등은 효과 확인되면 ablation으로 추가 (modeling.py 수정 필요).

baseline: PDF에 적힌 3-way 직접분류 52.1% 를 비교 목표 수치로만 사용 (달성 방법·설정은
자료 없음 → 우리 실험을 그 방법론에 맞추지 않음). 본 스크립트가 transfer로 이를 넘는지 측정.
"""
import sys, time, argparse
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--steps", type=int, default=5000)
parser.add_argument("--resume", action="store_true", help="checkpoint에서 이어서 학습")
parser.add_argument("--expansion", default="25pct", choices=["0pct", "10pct", "25pct"])
parser.add_argument("--balanced", action="store_true", default=True, help="WeightedRandomSampler 사용")
parser.add_argument("--no-balanced", dest="balanced", action="store_false")
parser.add_argument("--eval_every", type=int, default=0, help="평가 주기(step). 0이면 자동(steps 기반). eval이 무거우니 본학습은 500 권장")
args = parser.parse_args()

PROJECT_ROOT = Path(__file__).parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT / "TransFG"))
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
from models.modeling import VisionTransformer, CONFIGS
from data_loader_bogonet import get_bogonet_loaders
from dataset_bogonet import BogonetDataset
from trainer import train, validate

DEVICE          = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_ROOT       = PROJECT_ROOT / "Bogonet/Bogonet_data/split02/classification_split"  # 팀 공통 split02 (ProtoPFormer와 동일 데이터)
CARS_CHECKPOINT = PROJECT_ROOT / "output/stanford_cars_from_aircraft/transfg_cars_from_aircraft_checkpoint.bin"
OUTPUT_DIR      = PROJECT_ROOT / f"output/bogonet_from_cars_{args.expansion}"   # expansion별 분리(덮어쓰기 방지)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
RUN_NAME        = f"transfg_bogonet_from_cars_{args.expansion}"
NUM_CLASSES     = BogonetDataset.NUM_CLASSES   # 3
CLASS_NAMES     = BogonetDataset.CLASS_NAMES   # ['cut','danger','excluded']

print(f"Device      : {DEVICE}")
if DEVICE.type == "cuda":
    print(f"GPU         : {torch.cuda.get_device_name(0)}")
print(f"DATA_ROOT   : {DATA_ROOT}")
print(f"OUTPUT_DIR  : {OUTPUT_DIR}")
print(f"expansion   : crops_{args.expansion}")
print(f"balanced    : {args.balanced} (WeightedRandomSampler)")
print(f"steps       : {args.steps}  resume: {args.resume}\n")

# 데이터로더 — num_workers=16 (팀 결정: train 80 / val 20, test holdout 없음)
train_loader, val_loader, trainset, valset = get_bogonet_loaders(
    data_root            = str(DATA_ROOT),
    train_batch_size     = 8,
    eval_batch_size      = 8,
    img_size             = 448,
    num_workers          = 16,
    expansion            = args.expansion,
    use_weighted_sampler = args.balanced,
)
print(f"Train crops: {len(trainset)}  (class_counts={trainset.class_counts()})")
print(f"Val   crops: {len(valset)}    (class_counts={valset.class_counts()})\n")

# 모델 생성
config = CONFIGS["ViT-B_16"]
config.split      = "overlap"
config.slide_step = 12

model = VisionTransformer(
    config, img_size=448, zero_head=True, num_classes=NUM_CLASSES, smoothing_value=0.0,
)

if args.resume:
    print("[Resume] trainer.train() 내부에서 checkpoint를 자동 로드합니다.")
else:
    # 처음 시작: Cars checkpoint에서 backbone만 로드 (part_head 196→3 제외)
    assert CARS_CHECKPOINT.exists(), f"Cars checkpoint 없음: {CARS_CHECKPOINT}"
    print(f"[처음 시작] Cars checkpoint에서 backbone 로드: {CARS_CHECKPOINT}")
    ckpt = torch.load(str(CARS_CHECKPOINT), map_location="cpu", weights_only=False)  # torch2.6+
    cars_state_dict = ckpt["model"]
    filtered = {k: v for k, v in cars_state_dict.items() if not k.startswith("part_head")}
    missing, unexpected = model.load_state_dict(filtered, strict=False)
    print(f"  - 로드됨 : {len(filtered)} keys")
    print(f"  - missing (head): {missing}")
    print(f"  - Cars val_acc: {ckpt.get('best_acc', 0):.4f}")

model = model.to(DEVICE)
print(f"\n학습 파라미터: {sum(p.numel() for p in model.parameters() if p.requires_grad)/1e6:.1f}M\n")

# 학습
print("=" * 60)
print(f"Bogonet training: {args.steps} steps  (resume={args.resume})")
print("=" * 60)
t0 = time.time()

best_acc, history = train(
    model        = model,
    train_loader = train_loader,
    test_loader  = val_loader,        # 학습 중 평가는 val
    device       = DEVICE,
    num_steps    = args.steps,
    learning_rate= 3e-2,
    warmup_steps = 500 if args.steps >= 1000 else 50,
    decay_type   = "cosine",
    eval_every   = args.eval_every if args.eval_every > 0 else (100 if args.steps >= 1000 else 50),
    output_dir   = str(OUTPUT_DIR),
    run_name     = RUN_NAME,
    fp16         = True,
    gradient_accumulation_steps = 1,
    max_grad_norm = 1.0,
    resume       = args.resume,
)

elapsed = time.time() - t0
print(f"\n총 소요시간 : {elapsed:.1f}초 ({elapsed/3600:.2f}시간)")
print(f"Best val acc: {best_acc:.4f} ({best_acc*100:.2f}%)")


# ─── 최종 val 평가 (best checkpoint 로드) + per-class precision/recall ──────────
@torch.no_grad()
def evaluate_detailed(model, loader, device, num_classes, class_names):
    model.eval()
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)  # cm[true, pred]
    for x, y in loader:
        x = x.to(device)
        logits = model(x)
        preds = torch.argmax(logits, dim=-1).cpu().numpy()
        for t, p in zip(y.numpy(), preds):
            cm[t, p] += 1
    acc = cm.trace() / cm.sum()
    print("\n=== Val confusion matrix (행=정답, 열=예측) ===")
    print(" " * 12 + "".join(f"{n:>10}" for n in class_names))
    for i, n in enumerate(class_names):
        print(f"{n:>12}" + "".join(f"{cm[i, j]:>10}" for j in range(num_classes)))
    print(f"\n{'class':>12}{'precision':>11}{'recall':>9}{'f1':>8}{'support':>9}")
    recalls = []
    for i, n in enumerate(class_names):
        tp = cm[i, i]
        prec = tp / cm[:, i].sum() if cm[:, i].sum() else 0.0
        rec  = tp / cm[i, :].sum() if cm[i, :].sum() else 0.0
        f1   = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        recalls.append(rec)
        print(f"{n:>12}{prec:>11.4f}{rec:>9.4f}{f1:>8.4f}{cm[i, :].sum():>9}")
    balanced_acc = sum(recalls) / len(recalls) if recalls else 0.0
    print(f"\nTest accuracy : {acc:.4f} ({acc*100:.2f}%)")
    print(f"balanced_acc  : {balanced_acc:.4f} ({balanced_acc*100:.2f}%)  [클래스별 recall 평균 — 불균형 지표]")
    return acc, balanced_acc

best_ckpt = OUTPUT_DIR / f"{RUN_NAME}_checkpoint.bin"
if best_ckpt.exists():
    print(f"\n[최종 평가] best checkpoint 로드: {best_ckpt}")
    ck = torch.load(str(best_ckpt), map_location=DEVICE, weights_only=False)  # torch2.6+
    model.load_state_dict(ck["model"])
    val_acc, val_bacc = evaluate_detailed(model, val_loader, DEVICE, NUM_CLASSES, CLASS_NAMES)
    print(f"\n{'='*60}")
    print(f"baseline(PDF 3-way) 52.1%  vs  TransFG val acc {val_acc*100:.2f}% / balanced_acc {val_bacc*100:.2f}%")
    print(f"ProtoPFormer(split02) balanced_acc 73.16%  vs  TransFG balanced_acc {val_bacc*100:.2f}%  (동일 split 비교)")
    print(f"{'='*60}")
