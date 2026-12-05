| Template | n (cal) | Base rate | AUC | AUC kNN only | Brier | ECE | Head |
|---|---:|---:|---:|---:|---:|---:|---|
| T1 | 298 | 0.43 | 0.785 | 0.761 | 0.190 | 0.060 | LightGBM + isotonic |
| T1d | 298 | 0.44 | 0.785 | 0.731 | 0.194 | 0.099 | LightGBM + isotonic |
| T1db | 298 | 0.52 | 0.787 | 0.744 | 0.192 | 0.077 | LightGBM + isotonic |
| T2 | 282 | 0.43 | 0.828 | 0.793 | 0.169 | 0.078 | LightGBM + isotonic |
| T3 | 291 | 0.56 | 0.869 | 0.879 | 0.145 | 0.060 | LightGBM + isotonic |
| T4 | 62 | 0.74 | 0.754 | 0.735 | 0.178 | 0.122 | LightGBM + isotonic |
| T5 | 290 | 0.59 | 0.873 | 0.889 | 0.141 | 0.055 | LightGBM + isotonic |
| T7 | 282 | 0.65 | 0.887 | 0.900 | 0.119 | 0.072 | LightGBM + isotonic |
| T8 | 62 | 0.69 | 0.520 | 0.646 | 0.213 | 0.074 | LightGBM + isotonic |

Weighted mean AUC: 0.819

| Latency | p50 (ms) | p95 (ms) |
|---|---:|---:|
| Estimator (embedding given) | 0.79 | 1.05 |
| Estimator + MiniLM embedding | 4.32 | 7.12 |
