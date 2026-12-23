# `readout-adam`

**Pre-registered 5-day falsification harness** testing whether catastrophic forgetting and loss of plasticity (LoP) share a common root failure at the **Output Head × Optimizer** interface—and whether a zero-replay, self-calibrating readout rule (**`AutoEpsAdamW`** / **`AutoSNRSGD`**) beats fixed scalar `ε`, row gating, and spectral clipping without manual `ε` tuning or destructive head resets.

> **Status:** `v0.1` local kill-test scaffold (**not** a claim of breakthrough yet). Run the GPU matrix in `notebooks/kill_test_colab.ipynb` (`~11–37` Colab CUs on L4/G4) to evaluate the pre-registered PASS / PIVOT / KILL gates below.

---

## 1. Motivation & Verified Late-2026 Literature Context

| Paper | Date | Core Finding | Relation to `readout-adam` |
|---|---|---|---|
| **Han, Song & Park**, [*A Deafening Silence* (`arXiv:2610.09835v1`)](https://arxiv.org/abs/2610.09835) | Oct 7, 2026 | Rare/absent output embeddings (`c(t) < 1,000`) receive persistent one-sided softmax gradients (`-p_t h`) amplified by Adam's `m̂/(√v̂ + ε)` into full-sized drift. Raising output-scoped **`ε = 1e-4`** cuts **39.4–67.9%** of forgetting across 7 stable models (160M–12B) — *but* fails at Pythia-160M peak LR `3e-4` (`-22.1%`, `3.1` nats total collapse). | Mandatory baselines: **`OutputScopedEps(1e-4)`** and **`ActiveGate`** (§5.1 equivalent). |
| **Fang, Wang & Ezzat**, [*Do Dead Units Stay Dead?* (`arXiv:2612.17786v1`)](https://arxiv.org/abs/2612.17786) | Dec 10, 2026 | Under Continual ImageNet's default **SGD+momentum**, 98% of last-hidden-layer switch-offs recover within 10 tasks; halving them does not delay final collapse. **Never resetting the output head collapses accuracy to chance >10× sooner.** Under Adam, most of the layer goes silent. *(Note: only the arXiv abstract was accessible during design; no unverified constants from the body/HTML are assumed.)* | Motivates Track A (head **never reset**, testing **both** `SGD+m` and `AdamW`) + `HeadReset` oracle. |
| **Luo, Lee, Saxe & Sclocchi**, [*Two Timescales of Forgetting* (`arXiv:2611.33302v1`)](https://arxiv.org/abs/2611.33302) | Nov 24, 2026 | Diagnostic theory showing fast output/behavioral suppression vs. slow internal representational drift (`github.com/yilin-luo/two-timescales-of-forgetting`). | Context for separating fast head drift from slow body erosion. |
| **Kastner, De La Vega & Farahmand**, [*SingularClip* (`arXiv:2608.18319v1`)](https://arxiv.org/abs/2608.18319) | Aug 18, 2026 | Periodic SVD clipping (`[1/c, c]`, `c=2` CL / `c=4` RL) prevents body spectral collapse — explicitly noting *"all layers **except the final classification head**"* show exponential anisotropy growth. | Mandatory Track A body-side baseline (`include_head=False`). |
| *Related bonus context* (`arXiv:2609.32902`, Sep 26, 2026; Dec 2026 outlier-dims study) | Q3–Q4 2026 | Low-bit knowledge collapse also localizes to the output head; rare-token one-sided Adam steps pile up into residual-stream outlier dimensions. | Reinforces testing row-level readout rules against both `ε=1e-4` and `ActiveGate`. |

**Why this could be a FALSE unification (tested head-on):** `2612.17786` collapses `>10×` sooner even under **SGD+momentum** (no Adam `1/√v̂` amplification!), and `2610.09835`'s `Pythia-160M @ 3e-4` collapse breaks even when the **entire output head is frozen**. This repo explicitly includes **`SGD+m`** and a **5-minute `body_frozen` vs. `head_frozen` pre-check** so we cannot fool ourselves.

---

## 2. Candidate Readout Rules (Zero Replay, `O(1)` Extra Memory)

Let `a_k = 1[∃ (x_i, y_i) ∈ B : y_i = k]` mark active target rows in batch `B` of the output head `W`:

1. **`AutoEpsAdamW` (`selective=True`, default standard form)** — Self-calibrating, scale-invariant row-selective readout AdamW (no hardcoded `1e-4`, zero active-row slowdown):
   - **Active rows (`a_k = 1`):** exact standard `Δw_k = -η · (m_hat_k / (sqrt(v_hat_k) + ε) + λ w_k)` (**`1.000×` `AdamW` parity**).
   - **Absent rows (`a_k = 0`):** `s_ref(t) = max(median_{k: a_k=1}(sqrt(v_hat_k)), ε)` (in `fp32`), `Δw_k = -η · (m_hat_k / (sqrt(v_hat_k) + ε + c · s_ref(t)) + λ w_k)` (optional `absent_wd=False`; `selective=False` retained solely for uniform-head ablation; empty `active_rows` falls back safely to `ε`).
   - Tiny silent-row background leak (`g ≈ 1e-5` vs `s_ref = 1.0`) is **auto-damped (`~100,000×`)**; confident false-positive rows (`g ≈ 0.9` vs `s_ref = 1.0`) keep **`~47%` step (`0.9 / 1.9`)** and remain suppressed. Reduces identically to `AdamW` when `c = 0`.
2. **`AutoSNRSGD`** — SGD+momentum twin for non-Adam streams: computes `s_ref_g = max(median_{k: a_k=1}(||g_k||), 1e-12)` strictly on the **raw task gradient before weight decay**, scales absent rows' raw gradient by `clip(||g_k|| / (c · s_ref_g), 0, 1)`, and then applies standard coupled L2 weight decay (exact `SGD+m` parity on active rows and at `c = 0`).
3. **`ActiveGateAdamW` / `ActiveGateSGD`** — Zero-hyperparameter ablation control generalizing `2610.09835` §5.1 per-step batch gating (freezes grad, `m`, `v`, and optional WD on `a_k = 0`; disables gating on input lookup if embeddings are tied).

---

## 3. Pre-Registered Day-5 Decision Gates (Zero Moving Goalposts)

- **STRONG PASS (scale to Pythia-410M/1.4B + full Continual ImageNet):**
  - **Track A (`AdamW`, head never reset, 5 seeds):** delays collapse **`≥ 5×`** vs. `AdamW(1e-8)` **AND** beats **both** `OutputScopedEps(1e-4)` and `ActiveGate` on the *(plasticity + retention)* joint frontier.
  - **Track B (`Pythia-160M`, 3 seeds):** **`≥ 70%`** forgetting reduction at `lr=3e-5` (target `learn` within `±3%` of `AdamW(1e-8)`), **AND** either beats `OutputScopedEps(1e-4)` by **`≥ 10 pp`** at `lr=3e-4` (if pre-check shows collapse is head-driven) OR matches `ε=1e-4` across `1e-5 → 3e-4` with **zero manual `ε` tuning** while winning Track A.
- **HONEST PIVOT (valid scientific result):** If Track A proves non-reset collapse is identical in `SGD+m` via logit/head-norm blowup (unrelated to Adam `√v̂`), drop the unification claim and pursue whichever single clean mechanism wins.
- **HARD KILL:** If `AutoEps` / `AutoSNRSGD` merely ties or loses to **both** `OutputScopedEps(1e-4)` and `ActiveGate` on both tracks → stop cleanly inside `≤ 40` Colab CUs.

---

## 4. Quick Start (Local CPU Smoke Test)

```bash
# On CPU-only machines, install CPU-only PyTorch first to avoid ~3 GB CUDA wheels:
uv venv && uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cpu torch
uv pip install --python .venv/bin/python --no-deps -e .
.venv/bin/pytest -v
.venv/bin/python -m readout_adam.exp_lop --smoke --synthetic --out-dir results/smoke/track_a
.venv/bin/python -m readout_adam.exp_llm --smoke --out-dir results/smoke/track_b
.venv/bin/python -m readout_adam.analyze --results-dir results/smoke --figures-dir figures/smoke
```

## 5. 3-Step Colab Kill Test (`~11–37 CUs` Total)

1. Open `notebooks/kill_test_colab.ipynb` in Google Colab and pick **L4** (Track A, `~5–10 CUs`) or **G4 96GB** (Track A + B, `~19–37 CUs`).
2. Run cells in order — the notebook prints `nvidia-smi`, optionally mounts Drive for atomic resume (`--resume`), runs the **5-min `body_frozen` vs. `head_frozen` pre-check** first, then Track A (`exp_lop.py`) and Track B (`exp_llm.py`).
3. Inspect the generated `results_summary/` DuckDB scorecard and the 4 figures from `analyze.py`.

---

## 6. License

Code is released under the **Apache License 2.0** (see [LICENSE](LICENSE) and [NOTICE](NOTICE)). Zero telemetry, zero external APIs, and 100% reproducible configs under `configs/kill_test.json`.
