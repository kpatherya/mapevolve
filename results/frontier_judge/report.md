# Jev vs GPT-5.1 as the router's judge (53 cases)

Same input state, same seven questions, same action thresholds and the same leave-one-case-out router; only the judge differs.

## Judging the query

| judge | query type | difficulty exact | difficulty ±1 | action | median latency s | cost per call $ |
|---|---|---|---|---|---|---|
| Jev (jev-1.14, image-aware) | 100% | 64% | 98% | 94% | 0.151 | 0.000183 |
| GPT-5.1 as judge | 98% | 45% | 89% | 92% | 2.397 | 0.005013 |

Agreement Jev vs GPT-5.1: query_type 52/53, difficulty 18/53, action 50/53.

GPT-5.1 difficulty (label -> predicted): easy->easy 11, easy->moderate 1, hard->easy 6, hard->hard 9, hard->moderate 8, moderate->easy 13, moderate->hard 1, moderate->moderate 4

## What the router does with each judge's output

| judge · mode | mean score /4 | full marks | answer cost $ | cost incl. judge $ | latency incl. judge s | regret |
|---|---|---|---|---|---|---|
| Jev · economy | 2.85 | 49% | 0.00137 | 0.00155 | 7.9 | 1.02 |
| Jev · balanced | 2.94 | 47% | 0.00012 | 0.00030 | 7.18 | 0.92 |
| Jev · accuracy | 3.34 | 68% | 0.00419 | 0.00438 | 6.5 | 0.53 |
| GPT-5.1 judge · economy | 2.96 | 55% | 0.00011 | 0.00512 | 9.67 | 0.91 |
| GPT-5.1 judge · balanced | 2.92 | 51% | 0.00011 | 0.00513 | 8.12 | 0.94 |
| GPT-5.1 judge · accuracy | 3.51 | 75% | 0.00712 | 0.01214 | 9.22 | 0.36 |

Per case, GPT-5.1 judge vs Jev judge (better / worse / same; mean score difference, bootstrap 95% CI):

- economy: 10 / 6 / 37; +0.11 [-0.13, +0.38]
- balanced: 6 / 6 / 41; -0.02 [-0.30, +0.24]
- accuracy: 8 / 5 / 40; +0.17 [-0.07, +0.45]

Total GPT-5.1 judging spend: $0.2657.
Jev cost per call uses the listed $0.042 per million input tokens. The action thresholds were calibrated on Jev's validation outputs, which may favour Jev on the action column.
