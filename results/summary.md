| Arm | n | Test acc. mean ± std (%) | 95% CI | Train s / run | Diverged | Tuning: best val / median val (12 trials) |
|---|---|---|---|---|---|---|
| quat | 10 | 85.89 ± 0.23 | [85.72, 86.05] | 72 | 0 | 83.04 / 77.78 |
| quat_w2 | 10 | 89.18 ± 0.28 | [88.98, 89.39] | 169 | 0 | 86.98 / 83.43 |
| real | 10 | 89.68 ± 0.25 | [89.50, 89.85] | 67 | 0 | 88.18 / 84.74 |
| real_half | 10 | 85.82 ± 0.32 | [85.59, 86.05] | 33 | 0 | 83.74 / 79.95 |

Pairwise differences, treatment minus reference (accuracy points; Welch; Holm over 3 comparisons; TOST margin ±1.0 pp)

| Comparison | Δ (pp) | 95% CI | Cohen's d | p (raw) | p (Holm) | p (TOST) | Equivalent? |
|---|---|---|---|---|---|---|---|
| quat_vs_real_half | +0.07 | [-0.20, +0.33] | +0.24 | 0.6005 | 0.6005 | 0.0000 | yes |
| quat_w2_vs_real | -0.50 | [-0.75, -0.25] | -1.86 | 0.0006 | 0.0012 | 0.0003 | yes |
| quat_vs_real | -3.79 | [-4.01, -3.57] | -16.07 | 0.0000 | 0.0000 | 1.0000 | no |
