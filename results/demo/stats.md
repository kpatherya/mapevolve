# Demo statistics

Machine: Darwin arm64, Python 3.12.16. No API calls; Jev and VLM times are from saved runs.

## Latency per step (seconds)

| step | median | p90 | n |
|---|---|---|---|
| Pair features (local) | 0.167 | 0.290 | 37 |
| Jev call | 0.151 | 0.306 | 53 |
| VLM call (balanced pick) | 5.555 | 16.822 | 53 |
| Action rule + router (local) | 0.000082 | – | 3180 |

End-to-end median estimate: **5.87 s** per query.

## Throughput

- Routing decisions (action + router, local): **12,160/s**
- Pair features: **6.0 pairs/s**
- End-to-end, one query at a time: **10.2 queries/min**
- VLM calls are network-bound; with N parallel requests end-to-end throughput scales up to roughly N times (not measured).

## Jev confidence

| head | accuracy | top-1 conf. when right | when wrong | mass on other classes |
|---|---|---|---|---|
| query_type | 1.0 | 0.973 | None | 0.027 |
| difficulty | 0.642 | 0.791 | 0.655 | 0.258 |

## Models: mean judge score (0–4) by difficulty

| model | easy | moderate | hard | all | median latency s | output tok/s |
|---|---|---|---|---|---|---|
| OPENAI_FRONTIER_VISION | 3.64 | 3.75 | 3.28 | 3.53 | 4.96 | 45.2 |
| GEMINI | 3.79 | 3.5 | 2.96 | 3.34 | 16.943 | 84.8 |
| QWEN | 3.79 | 3.55 | 2.76 | 3.27 | 6.625 | 34.5 |
| GLM_4_6V | 3.33 | 3.67 | 2.83 | 3.23 | 17.718 | 29.4 |
| NEMOTRON_VL | 3.42 | 3.56 | 2.83 | 3.21 | 5.045 | 197.7 |
| GEMMA | 3.57 | 3.7 | 2.56 | 3.19 | 6.818 | 26.1 |
| GEMMA4_31B | 3.58 | 3.56 | 2.7 | 3.19 | 4.008 | 28.0 |
| LLAMA | 3.5 | 3.65 | 2.48 | 3.12 | 4.389 | 28.5 |
| QWEN3_VL_8B | 3.25 | 3.67 | 2.39 | 3.02 | 3.29 | 51.3 |
| QWEN25_VL_72B | 3.33 | 3.11 | 2.3 | 2.81 | 4.534 | 29.6 |
| QWEN3_VL_30B | 3.08 | 3.11 | 2.26 | 2.74 | 8.225 | 21.7 |
| MINISTRAL_3B | 3.17 | 2.72 | 2.3 | 2.64 | 3.192 | 73.0 |
| GEMMA3_4B | 3.42 | 2.67 | 1.91 | 2.51 | 3.244 | 62.0 |
| MISTRAL | 3.07 | 2.15 | 1.76 | 2.2 | 4.259 | 31.3 |

## Routing vs the frontier model (GPT-5.1), leave-one-case-out

| strategy | mean score | full marks | mean cost $ | latency s | score vs GPT-5.1 | cost vs GPT-5.1 |
|---|---|---|---|---|---|---|
| Jev · economy | 2.849 | 49% | 0.00137 | 7.75 | 80% | 30.7% |
| Jev · balanced | 2.943 | 47% | 0.00012 | 7.03 | 82% | 2.7% |
| Jev · accuracy | 3.34 | 68% | 0.00419 | 6.35 | 93% | 93.8% |
| Always GPT-5.1 (frontier) | 3.585 | 76% | 0.00447 | 5.01 | 100% | 100.0% |
| Always cheapest (Gemma 3 4B) | 2.509 | 36% | 0.00005 | 3.85 | 70% | 1.2% |
| Fixed model per task | 3.434 | 68% | 0.00593 | 7.38 | 96% | 132.6% |
| Oracle (hindsight best) | 3.868 | 91% | 0.00160 | 7.01 | 108% | 35.8% |

Per case against GPT-5.1 (win / tie / loss):

- Jev · economy: 3 / 29 / 21
- Jev · balanced: 4 / 29 / 20
- Jev · accuracy: 1 / 45 / 7
