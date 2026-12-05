Train rows: 2654; cal rows: 2163 (base rate 0.53).

| Scorer | AUC | Brier | ECE |
|---|---:|---:|---:|
| Fusion + isotonic (ours) | 0.867 | 0.148 | 0.034 |
| Fusion, uncalibrated | 0.868 | 0.147 | 0.036 |
| Estimator prior alone | 0.833 | 0.166 | 0.037 |
| Raw prob_mean alone (where present) (n=1176) | 0.756 | 0.449 | 0.476 |
| Raw verifier_score alone (where present) (n=62) | 0.526 | 0.306 | 0.306 |
| Raw claim_support_ratio alone (where present) (n=62) | 0.539 | 0.556 | 0.548 |
| Raw top1_score alone (where present) (n=124) | 0.664 | 0.204 | 0.169 |

| Template | n | Base rate | AUC | ECE |
|---|---:|---:|---:|---:|
| T1 | 298 | 0.43 | 0.825 | 0.069 |
| T1d | 298 | 0.44 | 0.816 | 0.080 |
| T1db | 298 | 0.52 | 0.825 | 0.073 |
| T2 | 282 | 0.43 | 0.844 | 0.069 |
| T3 | 291 | 0.56 | 0.944 | 0.080 |
| T4 | 62 | 0.74 | 0.787 | 0.112 |
| T5 | 290 | 0.59 | 0.925 | 0.097 |
| T7 | 282 | 0.65 | 0.880 | 0.067 |
| T8 | 62 | 0.69 | 0.606 | 0.144 |

Largest fused weights (standardised): prior_p +1.27, empty -0.72, logprob_mean +0.62, prob_mean +0.60, log_answer_len -0.38, truncated -0.30, logprob_min -0.29, top1_score +0.19
