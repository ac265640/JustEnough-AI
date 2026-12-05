Policy: `economy`. Items scored: 279 of 300 cal items (labelled templates: T1, T1d, T1db, T2, T3, T4, T5, T7, T8).

| Policy | Success | Cost per 1k requests ($) | Mean latency (s) | p95 latency (s) |
|---|---:|---:|---:|---:|
| Fixed-S (T2) | 43.0% | 0.0000 | 1.03 | 3.19 |
| Fixed-M (T3) | 55.2% | 0.0580 | 8.74 | 22.57 |
| Fixed-M-think (T5) | 57.7% | 0.0668 | 9.95 | 34.28 |
| RAG-M (T4 / T3) | 67.0% | 0.0594 | 8.66 | 22.54 |
| Fixed-L (T7) | 64.9% | 0.0960 | 0.54 | 0.83 |
| Max: RAG-L + verify (T8 / T7) | 76.0% | 0.7009 | 1.74 | 8.15 |
| Heuristic router | 71.0% | 0.0417 | 6.28 | 22.50 |
| JustEnough optimizer | 65.6% | 0.0361 | 0.79 | 2.38 |
| Oracle (upper bound) | 93.5% | 0.0449 | 2.97 | 12.68 |

Optimizer route mix: {'T2': 133, 'T7': 85, 'T1db': 31, 'T1': 18, 'T1d': 12}
Planner latency: p50 0.09 ms, p95 0.14 ms
