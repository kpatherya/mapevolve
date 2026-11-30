# Five-policy landmark and factual benchmark

500/500 strategy results graded. Complete.

Best = Jev Accuracy; Adaptive = Jev Balanced; Cheap = Jev Economy; Best overall = fixed GPT-5.1; Cheapest overall = fixed Gemma 3 4B.

Frozen prior scores, references, prompts and classifications are unchanged. Best mode selects GPT-5.1 on all 100 cases, so it shares the Best Overall answers. Economy’s quality floor is a predicted normalized score, not a guarantee of measured accuracy.

**Historical extension:** matching November 15 answers and grades are reused; missing case/model pairs are newly collected. Date/provider variability limits latency comparisons. Draft references await human review, GPT-5.1 self-judges, and 34 test cases reuse earlier images.

## Overall

| Policy | N | Strict 4/4 | Score ≥3 | Mean /4 | VLM $/query | Mean API s | Median API s | p95 API s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Best — Jev Accuracy | 100 | 55.0% | 64.0% | 3.170 | 0.002845 | 3.08 | 3.11 | 3.83 |
| Adaptive — Jev Balanced | 100 | 48.0% | 58.0% | 2.760 | 0.000102 | 6.06 | 5.67 | 11.65 |
| Cheap — Jev Economy | 100 | 36.0% | 54.0% | 2.530 | 0.000077 | 4.93 | 4.48 | 8.64 |
| Best overall — GPT-5.1 | 100 | 55.0% | 64.0% | 3.170 | 0.002845 | 3.08 | 3.11 | 3.83 |
| Cheapest overall — Gemma 3 4B | 100 | 32.0% | 51.0% | 2.450 | 0.000048 | 3.41 | 3.19 | 5.40 |

## Landmark Identification

| Policy | N | Strict 4/4 | Score ≥3 | Mean /4 | VLM $/query | Mean API s | Median API s | p95 API s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Best — Jev Accuracy | 50 | 24.0% | 28.0% | 2.480 | 0.002886 | 3.09 | 3.12 | 3.88 |
| Adaptive — Jev Balanced | 50 | 12.0% | 16.0% | 1.680 | 0.000093 | 5.63 | 5.61 | 8.53 |
| Cheap — Jev Economy | 50 | 12.0% | 16.0% | 1.620 | 0.000083 | 5.06 | 5.16 | 7.96 |
| Best overall — GPT-5.1 | 50 | 24.0% | 28.0% | 2.480 | 0.002886 | 3.09 | 3.12 | 3.88 |
| Cheapest overall — Gemma 3 4B | 50 | 12.0% | 16.0% | 1.660 | 0.000046 | 3.16 | 3.05 | 4.51 |

## Factual Retrieval

| Policy | N | Strict 4/4 | Score ≥3 | Mean /4 | VLM $/query | Mean API s | Median API s | p95 API s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Best — Jev Accuracy | 50 | 86.0% | 100.0% | 3.860 | 0.002803 | 3.08 | 3.11 | 3.81 |
| Adaptive — Jev Balanced | 50 | 84.0% | 100.0% | 3.840 | 0.000110 | 6.49 | 5.75 | 13.99 |
| Cheap — Jev Economy | 50 | 60.0% | 92.0% | 3.440 | 0.000070 | 4.80 | 4.00 | 9.68 |
| Best overall — GPT-5.1 | 50 | 86.0% | 100.0% | 3.860 | 0.002803 | 3.08 | 3.11 | 3.81 |
| Cheapest overall — Gemma 3 4B | 50 | 52.0% | 86.0% | 3.240 | 0.000051 | 3.67 | 3.40 | 6.25 |

New known VLM + judge cost: $0.0256; TypeSafe checking is additional/unreported. Strategy costs overlap through answer reuse; use cost_ledger.json for unique calls.

All SDK requests, responses, checks and grades for new calls are stored under cases/. reuse.json references original artifacts with hashes. No source benchmark files are overwritten and no test grades are used for training or score refitting.
