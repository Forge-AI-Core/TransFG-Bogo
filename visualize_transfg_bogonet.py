"""
TransFG Bogonet attention-rollout 시각화 (PSM이 보는 판별 영역).
ProtoPFormer prototype heatmap 에 대응하는 TransFG 측 해석가능성 산출물.
실행: TransFG_venv/bin/python visualize_transfg_bogonet.py
출력: output/transfg_viz/transfg_<class>_<idx>.png  (입력 | attention rollout 오버레이)
"""
import sys, os, collections
import numpy as np
import torch
sys.path.insert(0, "TransFG"); sys.path.insert(0, ".")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from PIL import Image

from models.modeling import VisionTransformer, CONFIGS
from dataset_bogonet import BogonetDataset
from data_loader_bogonet import get_bogonet_transforms
from visualization import AttentionMapExtractor, denormalize

fm.fontManager.addfont("NotoSansCJK-Regular.ttc")
plt.rcParams["font.family"] = "Noto Sans CJK JP"; plt.rcParams["axes.unicode_minus"] = False

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CKPT   = "output/bogonet_from_cars/transfg_bogonet_from_cars_checkpoint.bin"
ROOT   = "Bogonet/Bogonet_data/split02/classification_split"
OUT    = "output/transfg_viz"; os.makedirs(OUT, exist_ok=True)
IMG    = 448

# 모델 (학습과 동일 config)
config = CONFIGS["ViT-B_16"]; config.split = "overlap"; config.slide_step = 12
model = VisionTransformer(config, img_size=IMG, zero_head=True, num_classes=3, smoothing_value=0.0)
ck = torch.load(CKPT, map_location="cpu", weights_only=False)
model.load_state_dict(ck["model"]); model = model.to(DEVICE).eval()
print(f"loaded {CKPT}  (best_acc={ck.get('best_acc')})")

_, eval_tf = get_bogonet_transforms(IMG)
val = BogonetDataset(ROOT, split="val", expansion="25pct", transform=eval_tf)
names = val.CLASS_NAMES

# 클래스당 2장
picks = collections.defaultdict(list)
for i, (p, lb) in enumerate(val.samples):
    if len(picks[lb]) < 2: picks[lb].append(i)
    if all(len(picks[c]) >= 2 for c in range(3)): break

def rollout(maps):
    """full-token 레이어만 누적 곱 (PSM 레이어는 seq_len 달라 제외)."""
    S = max(m.shape[-1] for m in maps)            # full-token seq_len
    full = [m[0].mean(0) for m in maps if m.shape[-1] == S]  # head 평균, (S,S)
    R = None
    for a in full:
        a = a + torch.eye(S)
        a = a / a.sum(-1, keepdim=True)
        R = a if R is None else a @ R
    return R                                       # (S,S)

for c in range(3):
    for idx in picks[c]:
        img, lb = val[idx]
        x = img.unsqueeze(0).to(DEVICE)
        with AttentionMapExtractor(model) as ex:
            with torch.no_grad():
                logits = model(x)
            maps = ex.attention_maps
        pred = int(logits.argmax(-1).item())
        R = rollout(maps)
        cls_to_patch = R[0, 1:].numpy()
        n_p = int(round(len(cls_to_patch) ** 0.5))
        hm = cls_to_patch[:n_p * n_p].reshape(n_p, n_p)
        hm = (hm - hm.min()) / (hm.max() - hm.min() + 1e-8)
        hm_img = np.array(Image.fromarray((hm * 255).astype("uint8")).resize((IMG, IMG), Image.BILINEAR)) / 255.0

        fig, ax = plt.subplots(1, 2, figsize=(7.5, 4))
        ax[0].imshow(denormalize(img)); ax[0].set_title(f"입력: {names[c]}"); ax[0].axis("off")
        ax[1].imshow(denormalize(img)); ax[1].imshow(hm_img, alpha=0.5, cmap="jet")
        ax[1].set_title(f"attention rollout (PSM)\n예측={names[pred]}"); ax[1].axis("off")
        plt.tight_layout()
        fn = f"{OUT}/transfg_{names[c]}_{idx}.png"
        plt.savefig(fn, dpi=110); plt.close()
        print("saved", fn, "| true", names[c], "pred", names[pred])
print("DONE")
