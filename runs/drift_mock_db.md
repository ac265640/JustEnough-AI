New domain: `mock_db` (33 cal requests, held out of training). Window = 10 requests.

| Window | Success (no learning) | Success (learning) | Cost per 1k, no learning ($) | Cost per 1k, learning ($) | Latency, no learning (s) | Latency, learning (s) |
|---:|---:|---:|---:|---:|---:|---:|
| 0-9 | 10% | 40% | 0.0062 | 0.0128 | 0.36 | 0.37 |
| 10-19 | 40% | 70% | 0.0062 | 0.0132 | 0.50 | 0.56 |
| 20-29 | 0% | 70% | 0.0179 | 0.0063 | 0.42 | 0.49 |
| 30-39 | 0% | 67% | 0.0000 | 0.0000 | 0.36 | 0.42 |

without learning: success 15.2%, cost per 1k $0.0092, routes {'T2': 23, 'T7': 5, 'T1db': 5}

with learning: success 60.6%, cost per 1k $0.0098, routes {'T2': 8, 'T7': 5, 'T1db': 20}
