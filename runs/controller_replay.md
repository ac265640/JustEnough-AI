Replayed on cal oracle rows (labelled routes: T1, T1d, T1db, T2, T3, T4, T5, T7, T8). Gate fitted on cal-A (n=141), measured on held-out cal-B (n=141). delta = 0.1.

| alpha | tau | Certified | Held-out error among accepted | Coverage | Accepted and correct | Cost per 1k ($) | Mean latency (s) |
|---:|---:|---|---:|---:|---:|---:|---:|
| 0.05 | 1.000 | no | nan | 0.0% | 0.0% | 0.4328 | 1.50 |
| 0.1 | 0.900 | yes | 0.038 | 36.9% | 35.5% | 0.4328 | 1.50 |
| 0.2 | 0.625 | yes | 0.138 | 92.2% | 79.4% | 0.4328 | 1.50 |

Repair vs tier-only escalation on cal-B (each with its own LTT gate):

| alpha | Controller | Coverage | Error among accepted | Accepted and correct | Cost per 1k ($) | Mean latency (s) | Mean repair steps |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0.05 | diagnosis-driven repair | 0.0% | nan | 0.0% | 0.4328 | 1.50 | 0.05 |
| 0.05 | tier-only escalation | 0.0% | nan | 0.0% | 0.4710 | 3.25 | 0.33 |
| 0.1 | diagnosis-driven repair | 36.9% | 0.038 | 35.5% | 0.4328 | 1.50 | 0.05 |
| 0.1 | tier-only escalation | 39.0% | 0.036 | 37.6% | 0.4681 | 2.75 | 0.21 |
| 0.2 | diagnosis-driven repair | 92.2% | 0.138 | 79.4% | 0.4328 | 1.50 | 0.05 |
| 0.2 | tier-only escalation | 92.9% | 0.130 | 80.9% | 0.4496 | 2.03 | 0.09 |

No controller (planner's single route, no gate) on cal-B: success 80.1%, cost per 1k $0.3559, mean latency 1.30 s.

Production gates (fitted on all of cal): alpha 0.05: tau 1.000 (not certified), alpha 0.1: tau 1.000 (not certified), alpha 0.2: tau 0.625
