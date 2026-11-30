# Interactive benchmark report

Slide figures are in `slide-visuals/`: six 16:9 figures as 3200×1800 PNGs,
vector SVGs and PDFs, plus a PowerPoint deck with speaker notes and a contact
sheet (`preview.png`). `mapevolve-slide-visuals.zip` bundles all formats and
source summaries. Rebuild with `.venv/bin/python -m scripts.build_benchmark_slides`
(additional local dependencies: `matplotlib` and `python-pptx`).

The combined binary explorer is **`mapevolve-aligned-binary-results.html`**.
It contains 192 scored cases × five shared policies across cross-view, time
comparison, landmark identification and factual retrieval. All images and
answers are embedded; it works offline. Its filters include the branch's
building splits, task, binary/rubric disagreements and micro/macro aggregation.

Pair verdicts come from `policy-benchmark` at commit
`eaa16aaa86ae4c867adc343863fa08c35ae55711`. Landmark/factual scores use a new
independent, reference-based binary adjudication of the saved answers, not a
threshold on the original rubric. The original 0–4 grades remain available in
each case. MEI references are AI drafted and still need human review.

Binary task summaries, per-case CSV/JSON, all new adjudication requests/replies,
evaluation usage/costs, changed-score rows, source snapshots and methodology are
under `runs/benchmarks/mapevolve-binary-aligned-20261130/`. Pair per-task summary
cost/timing estimates retain source precision; pooled estimates use the rounded
per-case export. Providers, prompts, dates and failover differ between the runs;
the combined view is descriptive, not a controlled new head-to-head trial.

Model-choice analysis is in `policy-model-comparison/`: `summary.csv` separates
model agreement from binary-outcome agreement by task and split;
`different_models.csv` includes every differing model pair and both answers.
The binary explorer also has Best/Cheap model-comparison cards and case filters.
Rebuild these analysis exports with `.venv/bin/python -m scripts.analyze_policy_choices`.
This uses existing scores and makes no API calls.

Rebuild without API calls:

```bash
.venv/bin/python -m scripts.align_binary_benchmarks --report-only
.venv/bin/python -m scripts.build_binary_dashboard
.venv/bin/python -m scripts.check_binary_dashboard
.venv/bin/python -m scripts.finalize_binary_alignment
```

Only `scripts.align_binary_benchmarks --execute` uses an API. It resumes missing
text adjudications, caps known evaluation charges at $5, and never reruns vision
answers or classification. A changed scoring prompt/reference/settings requires
a versioned run; existing successful adjudications are validated before reuse.

The expanded five-policy comparison is `mapevolve-five-policy-results.html`:
Best (Jev Accuracy), Adaptive (Balanced), Cheap (Economy), fixed Best Overall,
and fixed Cheapest Overall. It contains 500 graded policy results. Matching
November 15 samples are reused; 19 missing Economy answers were collected on
November 28. Best and Best Overall select GPT-5.1 for every case and share answers.

Its report, mean/median/p95 latency exports, provenance and new raw API outputs
are under `runs/benchmarks/mapevolve-five-policy-20261128/`. The original run
and report below are preserved. Build and check the expanded report with:

```bash
.venv/bin/python -m scripts.build_expanded_dashboard
.venv/bin/python -m scripts.check_expanded_dashboard
```

Open `mapevolve-results.html` in a browser. It is a single offline file with
100 cases, 300 strategy results, and all 51 benchmark images embedded.

The overview charts drill into the case explorer. Filters, score thresholds,
side-by-side answers, reference evidence, grading explanations, Jev signals,
image enlargement, dark/light themes, and CSV/JSON exports work locally.

Rebuild from the completed run:

```bash
.venv/bin/python -m scripts.build_results_dashboard
```

`dashboard-template.html` is the editable source. `dashboard-qa.json` records
browser checks; the PNG files are desktop and mobile previews. QA uses
Playwright and the installed Google Chrome browser:

```bash
.venv/bin/python -m scripts.check_results_dashboard
```

The source benchmark outputs and frozen configuration are unchanged. No model
calls are made to build or view this report.
