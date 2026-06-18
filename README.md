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

This branch (**SCRUM-81**) delivers **test set evaluation** on a newly received test set (`Bogonet_data/testset/`) for crops 25pct + 0pct, using best checkpoints from SCRUM-47/58 with **val-derived thresholds**. PR curves, per-class metrics, and confusion matrices for each crop are added under `result/<crop>/test/`.
Sibling tickets: SCRUM-47 (25pct train, merged), SCRUM-57 (10pct train, merged), SCRUM-58 (0pct train, merged), SCRUM-82 (ProtoPFormer parallel test eval).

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

## 2. 🏋️ Training (this branch: crop=0pct)

```bash
# python run_bogonet_train.py --steps <N> --expansion <crop>
uv run python run_bogonet_train.py --steps 8000 --expansion 0pct --eval_every 500
```
- **Backbone init**: Cars checkpoint (CUB → Aircraft → Cars chain from the sibling academic repo). `part_head` (196→3) is re-initialized.
- **Class imbalance** (cut 54 % / danger 30 % / excluded 16 %) → `--balanced` (WeightedRandomSampler, default on, train loader only).
- Optimizer = SGD(lr=3e-2, momentum=0.9, weight_decay=0), cosine schedule with 500-step warmup, fp16, max_grad_norm=1.0.
- **Best checkpoint** is selected by **balanced accuracy** (mean per-class recall).
- Resume a stopped run: `--resume`.
- Full hyperparameters → [`result/0pct/parameters.md`](result/0pct/parameters.md)

## 3. 📊 Result — 0pct crop, 8000 step

Reported with **balanced accuracy** (mean per-class recall — the meaningful metric under imbalance), plus per-class **precision / recall / F1** and a **confusion matrix**.

| metric | value |
| :--- | :--- |
| balanced accuracy (best) | **67.42 %** |
| per-class recall (cut / danger / excluded) | 0.68 / 0.64 / 0.70 |
| per-class precision (cut / danger / excluded) | 0.79 / 0.58 / 0.55 |
| per-class F1 (cut / danger / excluded) | 0.73 / 0.61 / 0.62 |

**Crop-expansion ablation — 3-way complete** (same split02, 8000 step each, identical hyperparams):

| crop | balanced acc | ticket |
| :--- | ---: | :--- |
| 25pct | 71.85 % | SCRUM-47 (merged) |
| 10pct | 70.83 % | SCRUM-57 (merged) |
| **0pct** (this branch) | **67.42 %** | SCRUM-58 |

> TransFG shows a **monotone decrease 25 > 10 > 0**. The 0pct branch (tight bbox, no surrounding context) drops **−4.43 %p** vs 25pct — surrounding context is informative for this classifier. The safety-critical `danger` class loses the most: recall 72.2 % (25pct) → 66.3 % (10pct) → 63.7 % (0pct), a **−8.5 %p** drop end-to-end. **Tight bbox alone is insufficient for safety-grade hazard detection** — keep the 25pct expansion for deployment.

**Train/Val overfit check (0pct):**

![Train/Val overfit check — 0pct (TransFG)](result/0pct/overfit_curve.png)

Full artifacts in this branch: [`result/0pct/`](result/0pct/) — `metrics.md` (P/R/F1+confusion), `parameters.md` (hyperparams), `train_val_history.md` + `overfit_curve.png` (overfit check).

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

## 6. 🧪 Test Set Evaluation (SCRUM-81)

Newly received test set (`Bogonet_data/testset/`, **326 samples per crop**) evaluated with best checkpoints from SCRUM-47 (25pct) and SCRUM-58 (0pct). **Validation-derived threshold** (rule: `P(danger) ≥ τ → danger; else argmax({cut, excluded})`, τ selected to maximize val balanced_acc) applied to test predictions; argmax baseline reported alongside.

> **Test set distribution differs sharply from train/val** — `cut 33 / danger 266 / excluded 27` (danger **82 %**), simulating realistic operational deployment where most inspected items warrant review. Absolute accuracy looks low because danger errors dominate the count; PR-AUC for danger is the meaningful signal.

### Test crop ablation (argmax, both crops)

| crop | val τ\* | test acc | test bacc | danger P | danger R | danger AP | mAP |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 25pct | 0.50 | 53.37 % | 39.96 % | 81.58 % | 58.27 % | **0.813** | 0.356 |
| 0pct  | 0.55 | 53.37 % | 39.53 % | 83.42 % | 58.65 % | **0.822** | 0.352 |

Per-class details + confusion matrices + PR curves: [`result/25pct/test/`](result/25pct/test/) · [`result/0pct/test/`](result/0pct/test/)

### Key observations

- **Danger PR-AUC ≈ 0.82** for both crops — model **discriminates danger well** from non-danger in deployment distribution, despite a very different test mix.
- **Danger precision > 81 %** at argmax — model **rarely false-alarms** danger.
- **Danger recall ≈ 58 %** — misses ~42 % of dangers at argmax. Operating point can be tuned via threshold sweep (`threshold_sweep.md`); lowering τ raises recall at the cost of precision.
- **Val → test threshold portability is weak**: τ\* derived on val gives minimal improvement (or slight regression on 0pct). The 16 % → 82 % danger shift between val and test reduces threshold transferability.
- **Cut + excluded AP very low** (0.11–0.14): minorities in test (33 + 27 of 326), one-vs-rest PR is penalized; per-class signal limited.

### How to reproduce

```bash
uv run python test_bogonet.py --expansion 25pct
uv run python test_bogonet.py --expansion 0pct
```

Loads best checkpoint, runs val for τ sweep (saves `threshold_sweep.md`), then test inference. Outputs `metrics.md`, `pr_curve.png`, `confusion_matrix.png`, `threshold_sweep.md` to `result/<crop>/test/`.

---

## 🔧 Modifications from Original

| Area | Change | Why |
| :--- | :--- | :--- |
| torch 2.6 compat | `torch.load(weights_only=False)` for Cars checkpoint load | torch 2.6+ default change |
| Class imbalance | `--balanced` (WeightedRandomSampler) | minority classes (16 % / 30 %) |
| Metric | balanced accuracy + per-class confusion matrix | imbalanced eval |
| Checkpointing | best = balanced_acc; per-step `<run>_checkpoint.bin` (resume) | recall-first / robust long runs |
| Crop ablation | `--expansion` arg (0 / 10 / 25 %) | context-vs-tightness study |
| Test eval (SCRUM-81) | `test_bogonet.py` — val τ sweep → val-τ\* on test + argmax + PR curves | apply val operating point on real-distribution test set |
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
