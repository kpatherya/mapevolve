# mapevolve

Georgia Tech campus change exploration with geotagged imagery, multimodal retrieval and
evidence-based query planning. The main code on this branch is a prototype router: TypeSafe
**Jev** classifies a visual query, then deterministic code decides what to do (answer, verify,
use a tool, decline) and which vision-language model (VLM) to call, weighing task-specific
quality, cost and latency.

- [Main repository](https://github.com/kpatherya/mapevolve)
- [Interactive dashboard](https://github.com/kpatherya/mapevolve/blob/benchmarking-factual-landmarking/reports/mapevolve-aligned-binary-results.html)
  (on the `benchmarking-factual-landmarking` branch; download the raw HTML file and open it in a browser)

## MapEvolve image benchmark

The campus images have a 100-case benchmark and answer key: 50 landmark identification
queries and 50 factual retrieval queries across easy, moderate and hard difficulty. These
files are on the `benchmarking-factual-landmarking` branch, not on `main`:
[benchmark README](https://github.com/kpatherya/mapevolve/blob/benchmarking-factual-landmarking/data/mapevolve_queries/README.md),
[questions with images](https://github.com/kpatherya/mapevolve/blob/benchmarking-factual-landmarking/data/mapevolve_queries/queries_and_answers.md),
[CSV answer key](https://github.com/kpatherya/mapevolve/blob/benchmarking-factual-landmarking/data/mapevolve_queries/answer_key.csv).
Labels are AI-drafted and await human review. Factual retrieval includes supplied building
records, capture metadata and image-only unanswerable controls; report results separately for
these tracks. The runnable dataset is `mapevolve_images`.

## How the router works

```
question + 1-2 images (+ optional supplied evidence)
      |
      +- pair features (SIFT alignment, appearance similarity, archival flag)
      v
JevQueryClassifier --(fails / no key)--> heuristic fallback (labelled)
  one TypeSafeClassifier.invoke, 7 typed questions:
  query_type, difficulty, visual_expertise, needs_image_retrieval,
  needs_pair_verification, needs_external_tools, answerable_from_inputs
      v
decide_action      answer | verify_then_answer | retrieve_then_answer | use_tools | decline
  (coordinate calculator runs when coordinates are supplied)
      v
RoutingPolicy      filters -> expected quality (registry table, or learned
                   predictor once trained on >= 30 cases) -> economy | balanced | accuracy
      v
VLMExecutor        same system prompt + task block for Jev's query type,
                   JSON output, temperature 0, timeout, failover
      v
AnswerChecker      image-aware Jev check (heuristic without a key)
  +- optional cascade: escalate once to the accuracy pick if risk >= 0.4
      v
trace (runs/routing_traces/) + thumbs up/down feedback (runs/feedback/)
```

Models are called through `ChatOpenRouter` or `ChatOpenAI`.

## Install

Python 3.12 or newer (`numpy==2.5.4` needs 3.12).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Verified on Linux x86_64, Python 3.12.3: installs in under a minute (about 640 MB).

API keys are optional for everything in "Minimal run" and "Reproducing results". For live runs,
`cp .env.example .env` and fill in `TYPESAFE_API_KEY`, `OPENROUTER_API_KEY` and
`OPENAI_API_KEY` (`.env` is git-ignored). Each missing key degrades one stage:

- No TypeSafe key: classification and answer checks use the labelled heuristic.
- No VLM keys: the app still classifies, picks an action and routes, but skips the answer.

## Minimal run

No keys, no network calls:

```bash
python -m pytest                                              # 107 tests, about 1 min on 4 CPUs
python -m scripts.explain_case W-C-co-day-night --mode balanced  # one routing decision, step by step
streamlit run app.py                                          # demo app; pick a demo case or upload images
```

`explain_case` prints the inputs, Jev's seven questions and probabilities (from the cached
answers), the action rule, the router's table of every model, its pick, and what each model
scored on that case. `--list` shows every case ID.

## Reproducing results

All committed numbers come from cached data in the repository: Jev classifications in
`results/classifications/`, graded model answers in `results/graded/` and
`benchmark/artifacts/`. Pass `--classifier jev --image-aware` to use the cached Jev answers;
without a TypeSafe key the default (`auto`) falls back to the heuristic and gives different
numbers.

| Command | Writes | Checked in this audit |
| --- | --- | --- |
| `python -m scripts.build_gatech_manifest && python -m scripts.build_demo_manifest` | `datasets/*.json` | identical to committed |
| `python -m scripts.coverage_report` | `results/coverage.*` | identical |
| `python -m scripts.evaluate_classifier --classifier jev --image-aware` | `results/classifier_eval_jev_img.*` | identical |
| `python -m scripts.evaluate_offline --classifier jev --image-aware` | `results/offline_eval_*` | identical except timestamp |
| `python -m scripts.pareto_report --classifier jev --image-aware` | `results/pareto/` | frontier identical; router curve differs from the committed one |
| `python -m scripts.evaluate_classifier --classifier heuristic` | `results/classifier_eval_heuristic.*` | action accuracy differs (committed file predates threshold calibration) |
| `python -m scripts.train_quality_model` | `config/quality_model.json`, `results/quality_model_eval.*` | about 12 min on CPU; overwrites the committed 6-case predictor with a 53-case one, which changes later routing results |
| `python -m scripts.tune_router` / `--evaluate-test` | `results/tuning/`, `config/routing.tuned.yaml` | not run |
| `python -m scripts.evaluate_retrieval --top-k 5` | `runs/retrieval/` | runs, about 4 min on CPU; see [docs/RETRIEVAL.md](docs/RETRIEVAL.md) |

Seeds: bootstrap and sampling code uses fixed seeds (`pareto.py`, `quality_model.py`,
`grade_responses.py`); VLM calls use temperature 0.

Live runs cost money and need the three keys. They are not verified here:

```bash
python -m scripts.build_registry                                  # current OpenRouter prices and availability
python -m scripts.run_live_benchmark --dataset demo_world --dry-run  # cost estimate; drop --dry-run to call the APIs, capped by --max-cost
python -m scripts.grade_responses judge results/live_runs/<run>.jsonl --model gpt-5.1
python -m scripts.grade_responses export results/live_runs/<run>.jsonl
python -m scripts.grade_responses import results/review/<run>.csv   # after filling human_score
```

Graded rows in `results/graded/` feed `build_registry`, `train_quality_model`,
`evaluate_offline`, `pareto_report` and `tune_router`; human grades override judge grades. A
full demo-world run on all 7 listed models is estimated at about $1.70, or $0.11 for Gemma,
Mistral, Qwen and Llama. The full procedure (keys, spending caps, label review, judge and human
grading) is in [docs/RUNBOOK.md](docs/RUNBOOK.md). Use a tuned overlay with
`JEV_ROUTING_OVERLAY=config/routing.tuned.yaml`.

### Smoke benchmark

`benchmark/smoke_runner.py` has no dependencies beyond the standard library and uses four
cases from `benchmark/smoke_cases.json`. Validate images and request payloads without network
calls:

```bash
OPENROUTER_MODELS=provider/model-a,provider/model-b python3 benchmark/smoke_runner.py --dry-run
```

For live requests, export `OPENROUTER_API_KEY` and exact OpenRouter model IDs in
`OPENROUTER_MODELS`, then run `python3 benchmark/smoke_runner.py`. Responses go to `runs/`
(git-ignored); the key is never written. `--max-tokens` (default 1200) includes provider
reasoning tokens; raise it for models that return `finish_reason: "length"`, or pass
`--reasoning-effort low`. Truncated responses are recorded as `status: "truncated_output"`.

## Results

Round 1 (2026-11-14): 14 models x 53 cases (742 answers, $2.10), graded by a GPT-5.1 judge
against references that are mostly unreviewed drafts (41 of 53). Held out, leave-one-case-out,
default settings:

| Strategy | Score /4 | Cost/answer |
| --- | --- | --- |
| Always GPT-5.1 | 3.58 | $0.0045 |
| Jev Accuracy | 3.34 | $0.0042 |
| Jev Balanced | 2.94 | $0.00012 |
| Always cheapest (Gemma 3 4B) | 2.51 | $0.00005 |
| Best possible per case (oracle) | 3.87 | $0.0016 |

On the test split every tuned mode is beaten by some single model; with 2-9 cases per query
type x difficulty cell, the router fits dev-set noise. The full analysis (tuning, Jev
classifier accuracy and calibration, Pareto frontiers, heuristic baseline, model registry and
the round 1 model pool) is in [docs/RESULTS.md](docs/RESULTS.md).

## Data

| Manifest | Cases | Labels | Source |
| --- | --- | --- | --- |
| `datasets/gatech_pilot.json` | 12 (6 graded pairs, 4 smoke, 2 adversarial cross-view) | team-written, reviewed | `benchmark` branch artifacts |
| `datasets/demo_world.json` | 41 world landmarks, all 5 query types | drafted by Claude, unreviewed | 51 Wikimedia Commons images |

All manifests use one schema (`jev_router/dataset.py`). Each case records `query_type`,
`difficulty`, `answerable`, `expected_action`, a reference answer with required points and
claims to avoid, the label author and review status. Dev/test splits are assigned per
location, and the validator rejects any location or image that appears in both splits. Only
the question, images and supplied evidence are routing inputs (`routing_inputs()`); everything
else is label data.

The demo images (39 MB, CC0 / public domain / CC BY / CC BY-SA, no NC/ND) come from
`data/demo_world/sources.yaml`; author, license, source page and SHA-256 for each file are in
`data/demo_world/attribution.json`. One Commons file titled "Casa Milà" actually shows Casa
Batlló (its signage reads "CASA BATLLÓ", no. 43); it is relabelled and kept as a test case.
Campus images named `commons-*.jpg` are from Wikimedia Commons, with attribution in
`data/gatech_retrieval_attribution.json`. Review the drafted references before quoting results.

`python -m scripts.coverage_report` prints the query type x difficulty x split grid
(`results/coverage.md`). Most cells hold fewer than 3 cases per split.

## Not implemented yet

Image retrieval for routing, full pair verification, and record or search tools are not built.
The router already chooses `retrieve_then_answer`, `verify_then_answer` and `use_tools`, marks
them `implemented: false` and tells the VLM to state the limitation, so each component can be
added to `jev_router/actions.py` without changing the policy. The SIFT check is only an
alignment signal, not verification. An experimental single-image retrieval toggle exists in the
app ([docs/RETRIEVAL.md](docs/RETRIEVAL.md)).

## Repository layout

| Path | Purpose |
| --- | --- |
| `app.py` | Streamlit demo |
| `config/models.yaml`, `config/routing.yaml` | Model config; policy, actions, cascade and predictor settings |
| `config/prompts/` | `vlm_system_v2.txt` (JSON output), `tasks/<query_type>.txt`, `judge_v2.txt`; `vlm_system_v1.txt` kept for benchmark parity |
| `jev_router/classifier.py` | Jev questions, heuristic fallback, leakage guard |
| `jev_router/pair_features.py` | SIFT alignment, similarity, brightness and archival features |
| `jev_router/actions.py` | Action choice and coordinate calculator |
| `jev_router/policy.py`, `registry.py`, `quality_model.py` | Model selection, registry, learned predictor |
| `jev_router/vlm.py`, `answer_check.py`, `pipeline.py` | Execution, answer check, cascade, traces |
| `jev_router/dataset.py`, `graded.py`, `classify_cache.py` | Manifest schema, graded-response store, cached classifications |
| `jev_router/pareto.py`, `offline.py` | Pareto frontiers with bootstrap membership; leave-one-case-out replay |
| `jev_router/retrieval.py` | Experimental SIFT image retrieval |
| `scripts/` | Registry, manifests, coverage, evaluations, Pareto report, tuning, live runs, grading |
| `benchmark/` | Smoke runner, smoke cases, round 1 artifacts |
| `data/` | Campus images by landmark, demo-world images |
| `results/` | Committed evaluation outputs |
| `docs/` | Runbook, results, retrieval notes |

## License

No license file is included.
