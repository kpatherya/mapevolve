# Policy benchmark

Compares routing **policies** on Georgia Tech image pairs: the Jev router as it
is configured today against simple baselines. Two query types for now:

1. **Cross-view matching**: "Do these two photos show the same building?"
2. **Time comparison**: "What changed between these two images?" Scored in two
   steps: (1) did the answer treat the photos as the same building, (2) if so,
   did it get changed / unchanged right. Step-1 errors are reported separately
   so they don't contaminate step 2.

The router code and config are **not modified**. The benchmark calls
`jev_router` exactly as `config/routing.yaml` and `config/model_registry.json`
define it.

## Policies

| Policy | What it does |
| --- | --- |
| `jev_economy` (**headline**, chosen before any results) | Jev classifies the query → action → `RoutingPolicy.route(mode="economy")` with the default 0.70 floor and default budget → failover chain. May decline without calling a model. |
| `jev_balanced`, `jev_accuracy` | Same router, other modes (secondary) |
| `cheap_only` | `RoutingPolicy.cheapest_eligible()` for every query (Gemma 3 4B) |
| `best_single` | `RoutingPolicy.strongest()`: highest overall score in the current registry, for every query (GPT-5.1). Also the frontier baseline. |
| `most_expensive` | Highest estimated price per query in the pool (Gemini 3.1 Pro) |
| `oracle` | Per case, the cheapest model whose answer was right. Upper bound; not deployable. |

Every model in the pool answers every case with **the exact prompt the router
would send** (same system prompt, task block for Jev's query type, action
note). Policies then only choose among those cached answers, so they are compared
on identical inputs. Baselines never decline.

## Setup

Python ≥ 3.11. Put the virtual environment **outside Google Drive** (thousands of
files sync badly):

```bash
uv venv --python 3.12 ~/.venvs/mapevolve
```

```bash
source ~/.venvs/mapevolve/bin/activate
```

```bash
uv pip install -r requirements.txt
```

Keys go in `.env` at the repo root (git-ignored): `TYPESAFE_API_KEY`,
`OPENROUTER_API_KEY`, `OPENAI_API_KEY`. Only `collect` and `read` need them.

Images are **not in git**. Point the benchmark at your local copy of the Box
folder `MapEvolve_Images` (Box Drive sync or a download):

```bash
export MAPEVOLVE_IMAGES_DIR="$HOME/Library/CloudStorage/Box-Box/MapEvolve_Images"
```

or create `policy_benchmark/config.local.yaml` (git-ignored) with
`images_dir: /path/to/MapEvolve_Images`.

## Run

Every step is cached, so rerunning costs nothing and gives the same numbers.

| Step | Command | Needs |
| --- | --- | --- |
| Check the manifest and image hashes | `python -m policy_benchmark validate` | images |
| Make upright, GPS-free copies | `python -m policy_benchmark prepare` | images |
| Plan and estimated cost, no calls | `python -m policy_benchmark collect --dry-run` | images |
| Classify with Jev + run all models (about $5) | `python -m policy_benchmark collect` | images, keys |
| Read time-comparison answers (about $1) | `python -m policy_benchmark read` | key |
| Score and write results | `python -m policy_benchmark report` | nothing |
| Export answers to check by hand | `python -m policy_benchmark handcheck` | nothing |
| Tests | `python -m pytest policy_benchmark/tests` | images for the end-to-end test |

`collect` stops at `max_cost_usd` (config.yaml) and resumes where it left off;
failed calls are retried on the next run. `--cases`, `--models` and `--split`
narrow a run.

**Teammates without Box or keys** can still run `report` and `handcheck`: they
read only the committed caches in `policy_benchmark/cache/`.

## Outputs (`policy_benchmark/results/`)

* `report.md`: tables for the presentation, router behaviour, change examples, hand-check results, limitations
* `summary.csv`: every metric, per policy × query type × split (`all`, `dev`, `heldout`)
* `per_case.csv`: what each policy picked per case, verdict, correct, cost, latency
* `paired.csv`: headline minus each other policy on the same cases, with 95% intervals
* `run_meta.json`: pool, baselines, config/registry hashes, classifier source counts

## Metrics

Computed only on cases with `in_metrics = true`.

| Metric | Definition |
| --- | --- |
| Accuracy | Correct / all cases. An unanswered answerable case counts as wrong. 95% interval: case bootstrap, fixed seed. |
| Coverage | Answered / cases that should be answered |
| Accuracy when answering | Correct / answered (answerable cases only) |
| Correct abstention | Cases that should be abstained on where the policy abstained ("Uncertain", "cannot determine", or a router decline) |
| Over-refusal | Answerable cases left unanswered |
| Precision / recall / F1 | Cross-view, positive class = "same building", answered cases only |
| False match on hard negatives | Cross-view look-alike pairs answered "same" |
| Step 1 matching accuracy | Time comparison: same/different decision vs. label |
| Different building noticed | Time comparison on different-building pairs: answer said "different" |
| Step 2 change accuracy | Changed/unchanged vs. label, only on truly-same pairs the answer treated as same |
| False-change rate | Unchanged pairs where the answer claimed a lasting change (hallucinated change) |
| Change detection | Changed pairs detected. Reported only when n ≥ 5; currently **not measurable** |
| Cost per request | VLM cost. OpenRouter-reported where available; GPT-5.1 (direct OpenAI) is tokens × listed price, marked `*` |
| Latency median / p95 | Router: Jev classification wall time + model call(s). Baselines: model call. |

### How verdicts are read

* **Cross-view:** the router's prompt makes answers start with Yes / No / Uncertain; a regex reads that word.
* **Time comparison:** a fixed **reader** model (`anthropic/claude-sonnet-5.5`,
  not in the pool, not a baseline) fills in `same_place` (yes / no / uncertain /
  not_stated) and `changed` (yes / no / uncertain / not_applicable). It sees only
  the answer text: no images, no labels, no model name. It does not grade; the
  labels do. Prompt: `READER_PROMPT_V1` in `extract.py`.
* **Rule:** `not_stated` counts as "same", because the router's prompt presupposes the
  same place. On a different-building pair that is a miss.
* **Hand checks** (`handcheck`): a person fills in 20 sampled answers (reader
  agreement) and every answer picked on a changed pair (did it name the *real*
  change?). `report` then includes the results.

## Reproducibility

* Response cache key = model ID + backend + settings + full system prompt +
  question + action note + SHA-256 of each original image. Any change to a prompt,
  a model setting or an image file triggers new calls; nothing stale is reused.
* Jev classifications are cached the same way (`cache/classifications.jsonl`).
* Bootstrap and hand-check sampling use `seed` in `config.yaml`.
* Splits are fixed per building in `manifest/building_splits.csv` and were set
  before any result was seen. `validate` rejects a building or image in both splits.
* `manifest/final_split.csv` is the one split for tuning the router: these 97
  image-pair cases plus the 100 frozen landmark / factual cases (`MEI-*`), 197 in
  all (112 dev, 85 held-out). The MEI cases follow the same building split; a case
  whose photo is already in the other split follows the photo instead (one case,
  `MEI-LI-031`). Tune on `dev` only. `python -m policy_benchmark split` checks it;
  `--build --mei <cases.json>` rebuilds it.
* `PB_WORKDIR=/tmp/x` redirects caches and results (and reads
  `/tmp/x/config.override.yaml`) for experiments that should not touch the committed caches.

## Data

See [CONTRIBUTING_DATA.md](CONTRIBUTING_DATA.md). In short: images go to Box,
`manifest/images.csv` records each file's building, source and SHA-256, and
`manifest/cases.csv` holds the cases and labels. `manifest/review_round1.csv` is
the record of the first label review; no code reads it. `manifest/dropped_cases.csv`
lists the 2 pairs left out because their buildings fall in different splits.

## Adding a query type (e.g. proximity)

1. Add it to `QUERY_TYPES`, `QUESTIONS` and `LABEL_COLUMNS` in `common.py`, and its label columns to `cases.csv`.
2. Add its validation rules to `validate()` and its verdict reading to `model_answers()` (`policies.py`).
3. Add its scorer branch to `score_answer()` and its type-specific metrics to `metrics.py`.

Runner, caches, policies and the report loop already iterate over query types.

## Known limitations

Listed at the end of every `report.md`. The main ones:
* about 50 cases per type, so intervals are wide;
* only one changed pair has a known source, so change detection is shown as examples;
* the reader can misread an answer, and its error rate comes from the hand check;
* a right changed/unchanged verdict can name the wrong change;
* GPT-5.1 cost is estimated;
* Jev's TypeSafe cost is not included;
* the router ignores EXIF orientation, which this benchmark corrects in `prepare`.
