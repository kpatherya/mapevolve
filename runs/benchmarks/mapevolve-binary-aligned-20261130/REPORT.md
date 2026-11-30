# Aligned binary comparison

Pinned pair benchmark: https://github.com/kpatherya/mapevolve/tree/eaa16aaa86ae4c867adc343863fa08c35ae55711/policy_benchmark

192 scored cases per policy: 50 cross-view, 42 time comparison, 50 landmark, 50 factual. Five additional temporal examples stay excluded.

Each case contributes 0 or 1. Answerable cases require the requested task answer; missing/uncertain answers are wrong. Unanswerable cases reward appropriate abstention. MEI multi-part questions require all requested facts. Extra explanation/style is left to the preserved 0–4 rubric.

MEI answers were re-adjudicated from saved text by Claude Sonnet 5.5 without model/policy names or old scores. Unlike the pair reader, this adjudicator sees references to check free-text facts. This aligns the unit and decision rule, not an identical extraction algorithm. AI-drafted MEI labels still need human review.

Factual retrieval comprises 30 supplied building-record tasks, 12 supplied EXIF tasks and 8 missing-evidence controls. High accuracy measures use of supplied evidence and appropriate abstention; it is not historical fact recovery from pixels alone.

| Policy | Cross-view /50 | Time /42 | Landmark /50 | Factual /50 | Micro /192 | Macro |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Best · Jev Accuracy | 94.0% | 64.3% | 32.0% | 100.0% | 72.9% | 72.6% |
| Adaptive · Jev Balanced | 84.0% | 61.9% | 18.0% | 98.0% | 65.6% | 65.5% |
| Cheap · Jev Economy | 72.0% | 57.1% | 20.0% | 92.0% | 60.4% | 60.3% |
| Best overall · GPT-5.1 | 94.0% | 64.3% | 32.0% | 100.0% | 72.9% | 72.6% |
| Cheapest overall · Gemma 3 4B | 58.0% | 35.7% | 20.0% | 86.0% | 50.5% | 49.9% |

Micro = correct cases /192. Macro = unweighted mean of the four task accuracies. Bootstrap 95% intervals use 2,000 case resamples with seed 20261115, matching the pair benchmark; shared images/buildings mean these are exploratory intervals, not independent-building intervals.

Costs are VLM-only USD/request; judge and TypeSafe costs are excluded. Pair GPT-5.1 uses estimated direct-OpenAI cost; MEI uses OpenRouter-reported cost. Pair task summaries retain the published full-precision summary estimates; pooled costs/timings use the per-case export, rounded to six decimal USD and three decimal seconds. Known new adjudication charges are saved separately in evaluation_cost_ledger.json.

Latency: median/p95 of classifier wall time plus successful VLM SDK time for Jev policies, VLM time for fixed baselines. Artificial request pacing, answer checking and evaluation are excluded. Pair failover adds attempted calls; MEI did not use failover. Historical call dates, prompts and providers differ, so pooled timing is descriptive.

The branch final_split.csv supplies dev/heldout labels for all 197 manifest cases. Five pair examples are excluded, leaving 109 dev and 83 heldout scored cases. The MEI assignment is retrospective; 34 MEI cases overlap earlier images. Do not call this a new untouched holdout or use these same outcomes for tuning and final evaluation.

Most-expensive and oracle are omitted from the shared comparison: MEI only sampled models chosen by these five policies, whereas the pair benchmark evaluated the full pool. A limited-pool oracle would not be comparable.

Original references, responses, 0–4 grades, frozen inputs and dashboards are unchanged. per_case.csv contains binary outcomes and old MEI rubric scores; scoring_changes.csv lists every changed policy row. Per-answer adjudications include complete requests/replies, point matches and reasons. The HTML report links these distinctions to cases.
