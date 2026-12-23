# E000009 — Quaternion vs real layers, parameter-matched, on CIFAR-10

<!-- BEGIN:index-row (copied from the index of the experimentsAI project) -->
This repository is one experiment of the [experimentsAI](https://github.com/TheVini/experimentsAI-core-public) project; its entry in the project index:

| Field | Value |
|---|---|
| Experiment | E000009 |
| Techniques | quaternion neural networks, Hamilton product, parameter-matched comparison |
| References | [1], [2], [3], [4], [5], [6], [7] |
| Pros / cons | + Quaternion layers equal a parameter-matched real network (+0.07 pp) with a quarter of the parameters per layer at equal width / − No accuracy benefit at matched size; Same-width quaternion loses 3.79 pp; Double-width quaternion is 0.5 pp below real and 2.5x slower to train |
| Potential benefits | Parameter reduction by weight sharing, not accuracy |
| Processing time | 01:28:05 |
| Conclusion | At matched parameters quaternion layers are equivalent to real layers (+0.07 pp); at equal width they lose 3.8 pp |
| Concluded on | 2026-12-20 |
| Fields that may benefit | image classification, hypercomplex networks |
| Relevance at conclusion | 2.05 |
| Relevance at last commit | 2.00 |
| DOI (Zenodo) | [10.5281/zenodo.25572978](https://doi.org/10.5281/zenodo.25572978) (all versions); v1.0.0: [10.5281/zenodo.25572979](https://doi.org/10.5281/zenodo.25572979) |
| Hugging Face dataset | [Vigomba/experimentsAI-E000009](https://huggingface.co/datasets/Vigomba/experimentsAI-E000009) |
<!-- END:index-row -->

Author: Vinicius Gomes de Barros ([ORCID 0009-0008-5124-9603](https://orcid.org/0009-0008-5124-9603), [LinkedIn](https://www.linkedin.com/in/vinicius-g-9364885a/)).

Browse all published experiments on the Hugging Face Space: [Vigomba/experimentsAI](https://huggingface.co/spaces/Vigomba/experimentsAI).

Status: **concluded** · Concluded on: 2026-12-20 · ERS at conclusion: 2.05 · ERS at last commit: 2.00 · Total processing time: 01:28:05 (all runs in `logs/runs.jsonl`, smoke tests included)

## 1. Intention and hypothesis

Quaternion layers (Hamilton-product weight sharing) use one quarter of the parameters of a real layer of the same width and are reported to match or beat real networks, but many comparisons match width, not parameters, which favours the quaternion model, and the benefit may come from the weight-sharing structure rather than from quaternion algebra (see References).
This experiment compares quaternion layers with real layers at **matched parameter count**, under equal tuning and 10 seeds, in the same small CNN used in E000001-E000007.

- **Primary question (H1):** the mean CIFAR-10 test accuracy of `quat` (quaternion layers, same widths as the real baseline, about 1/4 of the parameters in the swapped layers) differs from that of `real_half` (real layers at half width, the **parameter-matched** real network) by at least **1.0 pp** (two-sided).
- **H0 (equivalence version):** |difference| ≥ 1.0 pp rejected only if TOST at α = 0.05 (margin ±1.0 pp) shows equivalence; otherwise "inconclusive".
- **Confirmatory family (Holm, 3 comparisons, treatment minus reference):** (1) `quat` vs `real_half` (primary, matched parameters); (2) `quat_w2` vs `real` (quaternion at double width, parameter count close to the real baseline); (3) `quat` vs `real` (same width, 1/4 of the parameters).
- **Pre-registered on 2026-12-20**, by the git commit whose message starts with `E000009 pre-registration`, before any run (a one-epoch smoke test per arm may follow it; logged, counted, results unused).

## 2. Methodology

### 2.1 Data
CIFAR-10, torchvision download (about 163 MB), 50k train / 10k test; standardization; random crop (reflect-pad 4) + horizontal flip on GPU. Tuning on a fixed 45k/5k split (permutation seed 12345); final runs on the full 50k train, evaluated once on the 10k test set after the last epoch.

### 2.2 Model and arms
CNN of E000001-E000007: conv 64-64-128-128 (3×3, BN, ReLU, max-pool after blocks 2-4) → global average pool → Linear(128,256)+BN+ReLU → Linear(256,256)+BN+ReLU → Linear(256,10). **Swapped layers:** convs 2-4 and the two head layers. The first conv (3 input channels) and the final classifier are real in every arm; BatchNorm is the ordinary real BatchNorm in every arm; no quaternion-specific normalization or initialization beyond variance-matched Gaussian weights.

| Arm | Swapped layers | Widths (convs; head) | Role |
|---|---|---|---|
| `real` | real | 64-64-128-128; 256 | baseline |
| `quat` | quaternion (Hamilton block weight; channels ordered [real, i, j, k]) | 64-64-128-128; 256 | same width, ≈ ¼ of the parameters in swapped layers |
| `real_half` | real | 32-32-64-64; 128 | **parameter-matched control** for `quat` |
| `quat_w2` | quaternion | 128-128-256-256; 512 | parameter count close to `real` |

Exact parameter counts are reported in the results. Quaternion layers are implemented as ordinary convolutions/linear maps with a Hamilton block weight built from the four component tensors on every forward pass; this is **slower in eager PyTorch** than a hand-written kernel would be, so no speed claim is made.

**Parameter counts** (whole network / the swapped layers only): `real` 362 954 / 356 864; `quat` 95 690 / 89 600; `real_half` 92 394 / 89 344; `quat_w2` 369 546 / 357 376. `quat` and `real_half` differ by 3.6% in total parameters; `quat_w2` and `real` by 1.8%.
**Implementation note (before any run):** the model is not converted to channels-last memory format in any arm (5-D quaternion weight tensors cannot be); inputs stay channels-last. This was found by the smoke test and applies equally to all arms.

### 2.3 Training and tuning
AdamW + one-cycle (15% warm-up), batch 256, bf16, channels-last. Tuning: 12 random-search trials per arm (lr log-U[3e-4, 1e-2], weight decay log-U[1e-5, 1e-1], head init multiplier log-U[0.1, 3]), trial *i* identical across arms, 15 epochs, one tuning seed (1000), selection by validation accuracy. Final: 30 epochs, seeds 0-9, best configuration per arm.

### 2.4 Metrics
**Primary (one):** test accuracy (%) after the last epoch. **Secondary:** parameter counts, seconds per run, divergences.

### 2.5 Procedure
Tune 4 arms (48 trials) → 10 final seeds per arm → `scripts/analyze.py`. Diverged runs are scored at chance (10%) and counted; no run is discarded; every run is in `logs/runs.jsonl`.

### 2.6 Statistics
Per arm: mean ± std, 95% t-interval. Each comparison of the family: Welch two-sample t-test (two-sided), difference with 95% CI, Cohen's d (pooled SD), Holm over the 3 comparisons, TOST margin ±1.0 pp. Interpretation fixed in advance: Holm-significant and |Δ| ≥ 1.0 pp → difference; TOST significant → equivalent; neither → inconclusive.

### 2.7 Reproduce
```bash
cd experiments/E000009-quaternion-layers
uv sync --frozen && bash scripts/reproduce.sh
```

### 2.8 Environment
Windows 11 26H2 (build 26300.10253); WSL2 2.4.11.0, kernel 5.15.167.4-microsoft-standard-WSL2; Ubuntu 24.04.1 LTS; NVIDIA driver 621.01; RTX 3060 12 GB; uv 0.14.0; Python 3.12; torch 2.16.0, torchvision 0.29.2 (see `uv.lock`). Not bit-deterministic.

## 3. Results

Numbers from `scripts/analyze.py` (`results/summary.md`), following the pre-registered plan without deviations (the channels-last fix in section 2.2 was made before any run). Test accuracy after the last epoch, 10 seeds per arm, best configuration per arm from 12 tuning trials.

### 3.1 Main result

| Arm | Parameters (whole / swapped layers) | n | Test acc. mean ± std (%) | 95% CI | Train s / run | Diverged | Tuning: best val / median val |
|---|---|---|---|---|---|---|---|
| real (baseline) | 362 954 / 356 864 | 10 | 89.68 ± 0.25 | [89.50, 89.85] | 67 | 0 | 88.18 / 84.74 |
| quat | 95 690 / 89 600 | 10 | 85.89 ± 0.23 | [85.72, 86.05] | 72 | 0 | 83.04 / 77.78 |
| real_half | 92 394 / 89 344 | 10 | 85.82 ± 0.32 | [85.59, 86.05] | 33 | 0 | 83.74 / 79.95 |
| quat_w2 | 369 546 / 357 376 | 10 | 89.18 ± 0.28 | [88.98, 89.39] | 169 | 0 | 86.98 / 83.43 |

Pairwise differences, treatment minus reference (Welch two-sided; Holm over the 3 pre-registered comparisons; TOST margin ±1.0 pp):

| Comparison | Δ (pp) | 95% CI | Cohen's d | p (Holm) | p (TOST) | Verdict |
|---|---|---|---|---|---|---|
| **quat vs real_half (primary, matched parameters)** | +0.07 | [−0.20, +0.33] | +0.24 | 0.60 | 5.3e−7 | **equivalent** within ±1.0 pp |
| quat_w2 vs real (matched parameters, large) | −0.50 | [−0.75, −0.25] | −1.86 | 0.0012 | 2.6e−4 | **equivalent** within ±1.0 pp (statistically slightly below real) |
| quat vs real (same width, ¼ of the parameters) | −3.79 | [−4.01, −3.57] | −16.07 | 1.2e−17 | 1.0 | difference (real better) |

**Verdict under the pre-registered rules:** at matched parameter count, quaternion layers are equivalent to real layers (Δ = +0.07 pp at 92-96k parameters; −0.50 pp at about 365k parameters). Their only visible advantage is the one built into the design: they need a quarter of the parameters of a real layer of the same width, but a quaternion network of the same width as a real one is 3.8 pp less accurate, and the matched-size quaternion models are slower to train in this implementation (72 s vs 33 s for `quat` vs `real_half`; 169 s vs 67 s for `quat_w2` vs `real`).

### 3.2 Exploratory
- `quat` and `real_half` selected different tuned draws (`real_half` has its own: lr 0.0088, weight decay 3.5e−4); the other three arms share the same draw (lr 0.0083, weight decay 0.033).
- The validation accuracy of the best tuning trial agrees with the final ordering (quat 83.0 vs real_half 83.7; quat_w2 87.0 vs real 88.2).

### 3.3 Negative and unexpected findings
- No sign of a "quaternion algebra" benefit beyond parameter reduction: the matched-size comparison is a tie.
- The larger quaternion network is statistically below its real counterpart by 0.5 pp, so the claim "quaternion matches real with a quarter of the parameters" holds only when the quaternion network is made wider, at 2.5× the training time here.

### 3.4 Threats to validity
1. One small CNN on CIFAR-10, 30 epochs; quaternion benefits are mostly reported on colour or multi-channel inputs where channels are correlated (e.g. RGB-as-quaternion at the input); the first layer here is real, so such an input-level benefit is not tested.
2. Ordinary real BatchNorm and variance-matched Gaussian initialization are used; quaternion-specific initialization and whitening-style normalization (reported to matter in the literature) were not tried.
3. Parameter matching is approximate (3.6% for the primary pair, 1.8% for the large pair), and compute is not matched: quaternion layers at the same parameter count use about four times the multiply-adds of real layers per parameter.
4. 12 tuning trials, one tuning seed; `real_half` selected a different draw from the others.
5. Eager implementation builds the Hamilton block weight on each forward pass; the time numbers are for this implementation only.
6. Not bit-deterministic; single machine.

### 3.5 Findings registered
- **F-024 (null, equivalence shown):** quaternion layers vs a parameter-matched real network (half width), CIFAR-10 CNN, 92-96k parameters: Δ = +0.07 pp (95% CI [−0.20, +0.33], n = 10 seeds per arm, d = +0.24, Holm p = 0.60; TOST ±1 pp p = 5e−7).
- **F-025 (equivalence, small loss):** quaternion network at double width (369k parameters) vs real baseline (363k): Δ = −0.50 pp (95% CI [−0.75, −0.25], d = −1.86, Holm p = 0.0012; TOST ±1 pp p = 2.6e−4); 2.5× training time.
- **F-026 (negative):** quaternion layers at the same width as the real baseline (¼ of the parameters in the swapped layers): Δ = −3.79 pp (95% CI [−4.01, −3.57], d = −16.07, Holm p = 1e−17).

## 4. Paper draft

**Abstract.** Quaternion neural networks are reported to match real networks with about a quarter of the parameters, but many comparisons match width instead of parameter count. In a small CIFAR-10 CNN we compare quaternion (Hamilton-product) layers with real layers at matched parameters, with equal tuning (12 trials per arm), 10 seeds and pre-registered tests. A quaternion network is equivalent to a half-width real network with the same parameter count (Δ = +0.07 pp, TOST p = 5e−7), and a double-width quaternion network is equivalent to the real baseline (Δ = −0.50 pp) at 2.5× the training time. At equal width the quaternion network loses 3.8 pp. In this setting the quaternion structure behaves like parameter sharing without a measurable accuracy advantage.

**Introduction.** Quaternion CNNs reduce parameters by sharing weights through the Hamilton product [1-4, 6]. Claims of superior accuracy often compare networks with the same structure rather than the same parameter count [1, 3], and recent work suggests the benefit may come from the weight structure rather than the algebra [5].

**Related work.** [1] quaternion CNNs; [2] AlgebraNets (quaternion CIFAR networks with about 4× fewer parameters at slightly lower accuracy; savings not carried to ImageNet); [3] pruning with quaternions; [4] component analysis; [5] speech applications.

**Methods / Results.** See sections 2-3.

**Discussion.** Our matched-parameter tie is consistent with [2], where quaternion CIFAR models trade a small accuracy loss for a large parameter reduction. We did not test quaternion-specific initialization, whitening or colour-aware input layers, where gains are more plausible.

**Conclusion.** For a small CNN on CIFAR-10, use quaternion layers only for the parameter reduction, not for accuracy; at matched size they tie with real layers and cost more training time. Next steps: quaternion-specific initialization and normalization, quaternion input encoding of colour, and other architectures.

## 5. Relevance score

Both dates: 2026-12-20. ERS = **2.05** (N 0.5, E 4.0, R 2.5, TRL 3 → T 1.25, A 1.5, C 2.0).

| Criterion | Score | Justification |
|---|---|---|
| N novelty | 0.5 | Quaternion-vs-real comparisons at matched parameters exist [1-5]; this is a re-test with 10 seeds and equal tuning. 2 web queries, abstract-level reading. |
| E evidence | 4.0 | 10 seeds per arm. Quaternion layers are equivalent to a parameter-matched real network (+0.07 pp, CI -0.20 to +0.33, TOST +-1 pp p = 5e-7) and, at double width, equivalent within 1 pp (-0.50 pp, TOST p = 2.6e-4); at the same width as the real baseline they lose 3.79 pp (d = -16.07, Holm p = 1e-17). Two tight equivalences and one very large confirmed loss; one dataset and architecture and a generic initialisation keep it at 4. |
| R reproducibility | 2.5 | Code, pinned `uv.lock`, public dataset, logs; not run from a fresh clone, not bit-deterministic. |
| T readiness | TRL 3 (T = 1.25) | Experimental proof of concept. |
| A applicability | 1.5 | Practical message is "no accuracy benefit at matched size"; the parameter saving is real but known. |
| C timeliness | 2.0 | Hypercomplex networks are a steady niche, with little current attention. |

Search queries: "quaternion neural networks convolutional parameter reduction vs real-valued baseline CIFAR-10 Gaudet Maida Zhu quaternion CNN comparison"; "quaternion networks fair comparison real-valued networks same parameter count do quaternions help Hamilton product".

## 6. References

Ordered from most to least relevant. Seen as search results (titles, abstracts or snippets), not read in full.

1. Zhu et al., *Quaternion Convolutional Neural Networks*, arXiv:1903.00658 — CIFAR-10; reports quaternion CNNs better than same-structure real CNNs.
2. *AlgebraNets*, arXiv:2006.07360 — quaternion CIFAR ResNet about 0.94M parameters at 93.4% vs real 3.64M at 94.2%; savings did not carry over to ImageNet.
3. *Neural Networks at a Fraction with Pruned Quaternions*, arXiv:2308.06780.
4. *Statistical Analysis of the Impact of Quaternion Components in Convolutional Neural Networks*, arXiv:2409.00140.
5. *Quaternion Convolutional Neural Networks for End-to-End Automatic Speech Recognition*, arXiv:1806.07789 — 0.87M vs 3.3M parameters; and *Speech recognition with quaternion neural networks*, arXiv:1811.09678.
6. Gaudet, Maida, *Deep Quaternion Networks*, 2018 — background knowledge, not retrieved.
7. A. Krizhevsky, *Learning Multiple Layers of Features from Tiny Images*, 2009 — CIFAR-10.
