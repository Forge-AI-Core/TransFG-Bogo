# TransFG-Bogo

[![Paper](https://img.shields.io/badge/Paper-AAAI%202022-blue)](https://arxiv.org/abs/2103.07976)
[![Original](https://img.shields.io/badge/Original-TACJu%2FTransFG-black)](https://github.com/TACJu/TransFG)

TransFG adds a **Part Selection Module (PSM)** on top of ViT-B/16 to pick
discriminative tokens via attention rollout, giving **post-hoc attention
interpretability** for fine-grained recognition. This repo transfers TransFG
to the **Bogonet industrial dataset (3 classes: cut / danger / excluded)** —
the Phase 2 industrial leg of the team's fine-grained mechanism pool.

## 👁️ Project Goal
Make each prediction **auditable** — the model points to the image region
(PSM-selected patches) behind its decision. Target: safety-critical industrial
inspection where *why* matters.

## 🚀 Objective
```
ImageNet-21k (ViT-B/16)  →  CUB → Aircraft → Stanford Cars  →  Bogonet 3-class transfer (our own split02)
```
Crop-expansion ablation (0 / 10 / 25 %) on a shared image-level split (leakage 0)
to measure how much surrounding context the model needs.

This branch (**SCRUM-47**) delivers the **25pct crop expansion** full run (8000 step) + result artifacts.
Sibling tickets: SCRUM-57 (10pct), SCRUM-58 (0pct) for the 3-way crop ablation.

---

## 1. Setup (Python 3.12 · uv)

Reproducible environment via [uv](https://docs.astral.sh/uv/). A teammate only needs:

```bash
# 1) install uv (once per machine)
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2) reproduce the exact environment (creates .venv from uv.lock)
uv sync

# 3) run anything inside that environment
uv run python run_bogonet_train.py ...
```

- **Python**: `3.12` — pinned via `.python-version`
- **PyTorch**: `torch==2.10.0+cu130`, `torchvision==0.25.0+cu130` from the PyTorch **CUDA 13.0** index
  (declared in `pyproject.toml [tool.uv.sources]`, so `uv sync` fetches the correct aarch64 wheels automatically)
- **Hardware (dev)**: NVIDIA GB10 (DGX Spark, aarch64, CUDA 13.0)
- Exact versions are frozen in **`uv.lock`** (committed) → identical env for every teammate.

---

## 2. 🏋️ Training (this branch: crop=25pct)

```bash
# python run_bogonet_train.py --steps <N> --expansion <crop>
uv run python run_bogonet_train.py --steps 8000 --expansion 25pct --eval_every 500
```
- **Backbone init**: Cars checkpoint (CUB → Aircraft → Cars chain from the sibling academic repo). `part_head` (196→3) is re-initialized.
- **Class imbalance** (cut 54 % / danger 30 % / excluded 16 %) → `--balanced` (WeightedRandomSampler, default on, train loader only).
- Optimizer = SGD(lr=3e-2, momentum=0.9, weight_decay=0), cosine schedule with 500-step warmup, fp16, max_grad_norm=1.0.
- **Best checkpoint** is selected by **balanced accuracy** (mean per-class recall).
- Resume a stopped run: `--resume`.
- Full hyperparameters → [`result/25pct/parameters.md`](result/25pct/parameters.md)

## 3. 📊 Result — 25pct crop, 8000 step

Reported with **balanced accuracy** (mean per-class recall — the meaningful metric under imbalance), plus per-class **precision / recall / F1** and a **confusion matrix**.

| metric | value |
| :--- | :--- |
| balanced accuracy (best) | **71.85 %** |
| per-class recall (cut / danger / excluded) | 0.74 / 0.72 / 0.70 |
| per-class precision (cut / danger / excluded) | 0.83 / 0.65 / 0.60 |
| per-class F1 (cut / danger / excluded) | 0.78 / 0.68 / 0.64 |

**Crop-expansion ablation outlook** (same split02, 8000 step each):

| crop | balanced acc | ticket |
| :--- | ---: | :--- |
| **25pct** (this branch) | **71.85 %** | SCRUM-47 |
| 10pct | _TBD_ | SCRUM-57 |
| 0pct  | _TBD_ | SCRUM-58 |

> Sibling crops will fill in as their PRs land. The 25pct branch is the best so far; surrounding context helps the harder minority classes.

**Train/Val overfit check (25pct):**

![Train/Val overfit check — 25pct (TransFG)](result/25pct/overfit_curve.png)

Full artifacts in this branch: [`result/25pct/`](result/25pct/) — `metrics.md` (P/R/F1+confusion), `parameters.md` (hyperparams), `train_val_history.md` + `overfit_curve.png` (overfit check).

> ⚠️ 8000 step is **not yet converged** — absolute numbers may improve with longer training. Cross-model comparisons should be read as *trends*, not strict rankings.

## 4. 🔥 Attention Visualization ★ (core deliverable)

```bash
uv run python visualize_transfg_bogonet.py <checkpoint.bin>
```
Generates **attention rollout** heatmaps over the input image: which patches the PSM judged most discriminative, making each decision auditable.

> "Why was this sample classified as class X?" → "These patches contributed the most attention."

*(Sample images are omitted here — private dataset.)*

## 5. 📈 Output & Metrics

```
output/.../transfg_bogonet_from_cars_<crop>_checkpoint.bin   # best by balanced_acc
output/.../events.out.tfevents.*                             # TensorBoard scalars
output/.../*.log                                             # text log (per-step metrics, confusion matrix)
```
`output/` is gitignored; tracked summaries live under `result/<crop>/`.

---

## 🔧 Modifications from Original

| Area | Change | Why |
| :--- | :--- | :--- |
| torch 2.6 compat | `torch.load(weights_only=False)` for Cars checkpoint load | torch 2.6+ default change |
| Class imbalance | `--balanced` (WeightedRandomSampler) | minority classes (16 % / 30 %) |
| Metric | balanced accuracy + per-class confusion matrix | imbalanced eval |
| Checkpointing | best = balanced_acc; per-step `<run>_checkpoint.bin` (resume) | recall-first / robust long runs |
| Crop ablation | `--expansion` arg (0 / 10 / 25 %) | context-vs-tightness study |
| Workflow | script-only (long detached runs) | longer training than academic benchmarks |
| Hardware | NVIDIA GB10 / aarch64 / CUDA 13 single-GPU path | dev machine |

## ♻️ Reproducibility Policy

Any teammate should read this README, run the committed files as-is (`uv sync` → `uv run python run_bogonet_train.py ...`), and obtain the same result. Fixed sampler; environment frozen in `uv.lock`; results recorded under `result/<crop>/`; no aspirational commands.

## Citation

```bibtex
@inproceedings{he2022transfg,
  title={TransFG: A Transformer Architecture for Fine-grained Recognition},
  author={He, Ju and Chen, Jie-Neng and Liu, Shuai and Kortylewski, Adam and Yang, Cheng and Bai, Yutong and Wang, Changhu},
  booktitle={AAAI},
  year={2022}
}
```

### Acknowledgement
- Original TransFG implementation: [TACJu/TransFG](https://github.com/TACJu/TransFG)
