# Jev-Routing VLM Workshop Source (CS 6220)

**Target format:** 15-minute talk + 3-minute Q&A (18 minutes total)  
**Repository scanned:** `kpatherya/mapevolve`, branch `main`  
**Snapshot basis:** local repo state and `git` history inspected on 2026-11-14

Early-stage framing: this workshop source emphasizes architecture, decision logic, and preliminary observations over final benchmark claims.

---

## 1) Project Overview & Core Idea

### Problem statement and motivation

MapEvolve handles heterogeneous visual tasks (landmark ID, cross-view matching, temporal change, spatial reasoning, factual retrieval) where one fixed VLM is often either too expensive or insufficiently robust for all cases (`jev_router/classifier.py:QUERY_TYPE_CRITERIA`, `datasets/demo_world.json`, `datasets/gatech_pilot.json`).

### High-level Jev-routing pipeline

The pipeline separates **what action to take** from **which VLM to call**:

1. Build answer-free query state from question, 1-2 images, optional evidence, and pair features (`jev_router/classifier.py:build_state`, `jev_router/pair_features.py:pair_features`).
2. Classify query with TypeSafe Jev (or deterministic fallback) over seven typed questions (`jev_router/classifier.py:build_questions`, `JevQueryClassifier.classify`).
3. Decide action (`answer`, `verify_then_answer`, `retrieve_then_answer`, `use_tools`, `decline`) via thresholded policy (`jev_router/actions.py:decide_action`, `config/routing.yaml:actions`).
4. Route model under mode/budget using expected quality, unsupported-risk penalty, cost, latency, image capability, and listing constraints (`jev_router/policy.py:RoutingPolicy.route`, `RoutingPolicy.score_candidates`).
5. Execute selected VLM with shared system prompt + task block, structured output parsing, and failover (`jev_router/vlm.py:VLMExecutor.run`, `run_with_failover`, `config/routing.yaml:generation`).
6. Run answer-risk check and optionally escalate once (currently disabled by default) (`jev_router/answer_check.py:AnswerChecker.check`, `jev_router/pipeline.py:AdaptiveRouter._escalate`, `config/routing.yaml:cascade`).
7. Persist full trace (`classification`, `action`, `routing`, `attempts`, `answer_check`) (`jev_router/pipeline.py:AdaptiveRouter.save_trace`).

### Routing mechanism and decision criteria

- **Classifier output used by router:** probability distributions over query type and difficulty, not only top-1 labels (`jev_router/policy.py:score_candidates`).
- **Quality term:** shrunk per-model task/difficulty estimate from registry (`jev_router/registry.py:ModelRegistry.score`, `config/routing.yaml:registry.shrinkage_k`).
- **Cost term:** estimated from current registry pricing x token assumptions or historical observed cost (`jev_router/registry.py:ModelRegistry.estimate_cost`).
- **Latency term:** mean latency from registry (`jev_router/registry.py:ModelRegistry.latency`).
- **Mode logic:** `economy` floor+relaxation, `balanced` weighted utility, `accuracy` tie-broken by risk/cost (`jev_router/policy.py:_rank_economy`, `_rank_balanced`, `_rank_accuracy`; `config/routing.yaml:modes`).
- **Budget logic:** default budget key `default_budget_usd_per_query` or per-query override (`jev_router/policy.py:route`, `config/routing.yaml:default_budget_usd_per_query`).
- **Fallback/escalation paths:** classifier fallback to heuristic when Jev unavailable, model failover chain, optional cascade escalation to `accuracy` pick (`jev_router/classifier.py:heuristic_classify`, `jev_router/pipeline.py:answer`, `_escalate`).

---

## 2) Novelty in the Context of Existing Literature

### Code-grounded novelty claims

1. **Typed query decomposition before routing.**  
   One Jev call jointly predicts query type, difficulty, expertise, retrieval need, verification need, tools need, and answerability (`jev_router/classifier.py:build_questions`), producing a richer routing state than a single confidence scalar.

2. **Action routing and model routing are explicitly separated.**  
   `decide_action()` first decides whether to answer/decline/use tools/retrieve/verify, then `RoutingPolicy.route()` chooses a model (`jev_router/actions.py:decide_action`, `jev_router/policy.py:RoutingPolicy.route`).

3. **Distribution-aware expected quality with sparse-data safeguards.**  
   Candidate quality marginalizes over type and difficulty probabilities and uses Bayesian-like shrinkage (`jev_router/policy.py:score_candidates`, `jev_router/registry.py:ModelRegistry.score`), with learned predictor gated behind minimum data (`config/routing.yaml:quality_model.min_cases`).

4. **Built-in unsupported-claim risk channel.**  
   Candidate scoring applies unsupported-claim penalties, then answer-level risk checking can trigger a second model attempt (`config/routing.yaml:modes.*.unsupported_penalty`, `jev_router/answer_check.py`, `jev_router/pipeline.py:_escalate`).

5. **Explicit handling of not-yet-implemented capabilities.**  
   Retrieval/tool actions are represented in policy vocabulary even where implementation is incomplete, and prompt notes instruct limitation-aware behavior (`jev_router/actions.py:decide_action`, `README.md` "Not implemented yet").

### Contrast table (placeholder for literature references)

| Approach / Paper | How It Works | Limitation | How Jev-Routing Differs |
| --- | --- | --- | --- |
| Single-VLM inference | One model handles all query types. | No per-query cost/latency/quality adaptation. | Action + model split; per-query routing with explicit budget/mode (`actions.py`, `policy.py`). |
| Naive small-to-large cascade | Start cheap, escalate on low confidence. | Confidence alone misses task type and unsupported-claim risk. | Uses typed Jev state + unsupported-risk-aware scoring (`classifier.py`, `policy.py`, `answer_check.py`). |
| Static task-to-model mapping | Fixed table of task -> model. | Ignores uncertainty and per-case complexity. | Marginalizes over probability distributions and pair features (`policy.py:score_candidates`, `pair_features.py`). |
| [TODO: Add real reference] | [TODO] | [TODO] | [TODO] |
| [TODO: Add real reference] | [TODO] | [TODO] | [TODO] |

[TODO: Add 3-5 key literature references to contrast against]

---

## 3) System Architecture & Division of Labor

### Functional architecture

```mermaid
flowchart TD
    A[Question + Images + Optional Evidence] --> B[State Builder]
    B --> C[JevQueryClassifier]
    C -->|Jev unavailable/error| C2[Heuristic Fallback]
    C --> D[Action Decision]
    C2 --> D
    D --> E[RoutingPolicy]
    E --> F[VLMExecutor]
    F --> G[AnswerChecker]
    G -->|risk >= threshold and cascade enabled| H[Escalate Once]
    H --> I[Final Result]
    G --> I[Final Result]
    I --> J[Trace + Feedback Artifacts]
```

Key components and symbols:
- Query classification: `jev_router/classifier.py:JevQueryClassifier`
- Pair complexity features: `jev_router/pair_features.py:pair_features`
- Action policy: `jev_router/actions.py:decide_action`
- Model routing policy: `jev_router/policy.py:RoutingPolicy`
- Model metadata/pricing/scores: `jev_router/registry.py:ModelRegistry`
- VLM execution layer: `jev_router/vlm.py:VLMExecutor`
- Risk checker: `jev_router/answer_check.py:AnswerChecker`
- Orchestration/trace: `jev_router/pipeline.py:AdaptiveRouter`

### Division of labor (inferred from git history)

Evidence used:
- `git shortlog -sn --all`: `kpath1999` (51), `Samil Namli` (6), `Kausar Patherya` (1), `samilnamli` (1)
- Branches: `main`, `benchmark`, `archive-jev-routing`, `jev-adaptive-routing` (`git branch -a`)
- Recent commits: `2d146c9`, `afb3e43`, `517552b`, `422ec37`, `7713fee`, `81eebd1` (`git log --oneline --decorate -n 25`)

| Component area | Primary evidence paths | Inferred owner(s) | Confidence |
| --- | --- | --- | --- |
| Core routing architecture (`classifier`, `actions`, `policy`, `pipeline`, `vlm`, `registry`) | `jev_router/*.py`, `config/routing.yaml`, `config/models.yaml` | Samil Namli + kpath1999 | Medium |
| Benchmarking and evaluation loop (`run_live_benchmark`, grading, tuning, Pareto) | `scripts/run_live_benchmark.py`, `scripts/grade_responses.py`, `scripts/evaluate_offline.py`, `scripts/tune_router.py`, `scripts/pareto_report.py` | Samil Namli + kpath1999 | Medium-high |
| Dataset/bootstrap assets and initial repo scaffolding | `benchmark/`, initial commits | kpath1999 / Kausar Patherya | Medium |
| Documentation synthesis and runbook iteration | `README.md`, `docs/RUNBOOK.md` | Samil Namli + kpath1999 + Kausar Patherya | Medium |

[TODO: Confirm each member's official team name and ownership boundaries.]  
[TODO: Resolve whether `kpath1999` and `Kausar Patherya` are the same person (likely alias variation).]  
[TODO: If PR metadata is needed, gather from GitHub UI/API; local git history does not include PR objects directly.]

---

## 4) Individual Member Contributions

> These subsections are inferred from commit/file ownership signals and need team confirmation.

### Member: Kausar Patherya / `kpath1999` [TODO: confirm alias mapping]

**Design**  
- Early repository scaffolding and benchmark/data structure (`benchmark/`, initial and early commits).  
- Participation in core config + docs surfaces (`README.md`, `config/`, `datasets/` via `git shortlog -sn --all -- <path>`).

**Novelty (their part)**  
- Helped shape the benchmark-driven framing where routing is evaluated as a system, not only as single-model quality (`scripts/evaluate_offline.py`, `README.md` evaluation sections).

**Lessons Learned**  
- [TODO: Add personal reflection on trade-off between fast prototyping and evaluation rigor.]  
- [TODO: Add one bottleneck they encountered (data curation, benchmarking infra, or routing calibration).]

**Contribution to overall pipeline**  
- Provided repository foundation and benchmark/data context that enables the Jev-routing orchestration loop.

### Member: Samil Namli

**Design**  
- Major contribution to Jev-adaptive router implementation and iteration across `jev_router/` and `scripts/` (path-level shortlog dominance in these directories).  
- Added/updated evaluation and tuning workflow commits (`2d146c9`, `afb3e43`, `517552b`, `422ec37`, `7713fee`, `81eebd1`).

**Novelty (their part)**  
- Operationalized a practical adaptive-routing stack combining typed classification, deterministic actioning, probabilistic model scoring, and post-answer escalation hooks (`classifier.py`, `actions.py`, `policy.py`, `pipeline.py`).

**Lessons Learned**  
- Sparse per-cell data can make routing unstable; shrinkage and guarded activation thresholds are required (`config/routing.yaml:registry.shrinkage_k`, `quality_model.min_cases`).  
- Verify/cascade logic can regress quality when checker risk is weak; defaulting cascade off is safer in early stage (`config/routing.yaml:cascade.enabled: false`, `README.md` cascade notes).  
- [TODO: Add personal reflection from live benchmark round and threshold calibration.]

**Contribution to overall pipeline**  
- Drove the end-to-end implementation from query state to routed inference to evaluation artifacts.

### Member: [TODO: Additional team member, if any]

**Design**  
- [TODO]

**Novelty**  
- [TODO]

**Lessons Learned**  
- [TODO]

**Contribution to overall pipeline**  
- [TODO]

---

## 5) Open-Source Code & Dataset Statistics

### Open-source codebases/frameworks/models used

| Name | URL | Version / ID in repo | Role in pipeline | License |
| --- | --- | --- | --- | --- |
| langchain-typesafe | https://pypi.org/project/langchain-typesafe/ | `0.1.0` (`requirements.txt`) | Typed Jev classifier/checker client surface (`classifier.py`, `answer_check.py`) | MIT (PyPI metadata) |
| langchain-core | https://pypi.org/project/langchain-core/ | `1.8.0` | Message abstractions in VLM execution (`vlm.py`) | MIT (PyPI metadata) |
| langchain-openai | https://pypi.org/project/langchain-openai/ | `1.7.4` | Direct OpenAI backend (`vlm.py:default_chat_factory`) | MIT (PyPI metadata) |
| langchain-openrouter | https://pypi.org/project/langchain-openrouter/ | `0.2.9` | OpenRouter backend (`vlm.py:default_chat_factory`) | MIT (PyPI metadata) |
| streamlit | https://pypi.org/project/streamlit/ | `1.67.0` | Interactive app (`app.py`) | [TODO: Verify exact license from upstream source] |
| pandas | https://pypi.org/project/pandas/ | `3.1.1` | Evaluation/report scripts | [TODO: Verify exact license from upstream source] |
| pillow | https://pypi.org/project/pillow/ | `13.0.0` | Image I/O/resize (`vlm.py`, `pair_features.py`) | [TODO: Verify exact license from upstream source] |
| numpy | https://pypi.org/project/numpy/ | `2.5.4` | Feature vectors and model fitting (`pair_features.py`, `quality_model.py`) | [TODO: Verify exact license from upstream source] |
| opencv-python-headless | https://pypi.org/project/opencv-python-headless/ | `5.0.0.93` | SIFT/RANSAC pair features (`pair_features.py`) | Apache-2.0 (PyPI metadata) |
| PyYAML | https://pyyaml.org/ | `6.0.3` | Config parsing (`registry.py`, scripts) | MIT (PyPI metadata) |
| OpenRouter models API | https://openrouter.ai/api/v1/models | runtime metadata source (`scripts/build_registry.py:OPENROUTER_MODELS_URL`) | pricing/modality/availability registry enrichment | Service metadata source; model licenses vary by provider |
| OpenRouter model pool | https://openrouter.ai/models | IDs in `config/models.yaml` (e.g., `google/gemma-3-27b-it`, `qwen/qwen3-vl-235b-a22b-instruct`) | routed VLM candidates | [TODO: Verify per-model licenses/terms] |
| OpenAI API model | https://openai.com/ | `gpt-5.1` (resolved snapshot tracked in artifacts) | direct OpenAI backend candidate | [TODO: Verify usage terms/license framing] |

### Dataset statistics (computed from local manifests + image metadata)

Source files:
- `datasets/gatech_pilot.json`
- `datasets/demo_world.json`
- `data/demo_world/attribution.json`
- Schema semantics in `jev_router/dataset.py` (`SPLITS`, `Case`, `coverage`, `validate`)

| Dataset | URL | Train Split Stats | Test Split Stats | Key Characteristics |
| --- | --- | --- | --- | --- |
| `gatech_pilot` | [TODO: External canonical dataset URL not found in repo] | No `train` split in schema. `dev`: 8 cases (66.7%), query types: temporal 3 / cross-view 3 / factual 1 / spatial 1; difficulty: easy 1 / moderate 2 / hard 5; answerable 6 / unanswerable 2. | `test`: 4 cases (33.3%), query types: temporal 3 / cross-view 1; difficulty: easy 2 / moderate 1 / hard 1; answerable 4 / unanswerable 0. | 12 total cases, 22 unique referenced images, image resolution range among referenced files: width 969-8025, height 624-6048; labels reviewed for all cases (`labels.reviewed=true`). |
| `demo_world` | Per-image URLs in `data/demo_world/attribution.json:source_page` (Wikimedia Commons) | No `train` split in schema. `dev`: 23 cases (56.1%), query types: temporal 8 / cross-view 4 / landmark 5 / spatial 3 / factual 3; difficulty: easy 5 / moderate 10 / hard 8; answerable 20 / unanswerable 3. | `test`: 18 cases (43.9%), query types: temporal 4 / cross-view 6 / landmark 4 / spatial 2 / factual 2; difficulty: easy 4 / moderate 5 / hard 9; answerable 15 / unanswerable 3. | 41 total cases, 51 unique referenced images, resolution range: width 1024-1920, height 759-3553; all labels currently unreviewed (`labels.author=draft_by_claude`, `labels.reviewed=false`). |

Additional dataset/license facts:
- `demo_world` attribution license distribution (51 images):  
  CC BY-SA 4.0 (32), CC BY-SA 3.0 (7), Public domain (5), CC0 (4), CC BY 2.0 (2), CC BY-SA 2.0 (1) (`data/demo_world/attribution.json`).
- Location-level split isolation is enforced (`scripts/build_demo_manifest.py:TEST_LOCATIONS`, `scripts/build_gatech_manifest.py:TEST_LOCATIONS`, `jev_router/dataset.py:validate`).
- [TODO: Verify split counts again after any manifest rebuild before final slides.]

---

## 6) Suggested 15-Minute Slide Pacing

| Slide | Time | Section | Goal |
| --- | --- | --- | --- |
| 1 | 0:00-1:00 | Project Overview & Core Idea | Motivate why heterogeneous visual questions need adaptive routing. |
| 2 | 1:00-2:30 | Pipeline Walkthrough | Show end-to-end Jev -> action -> model -> check -> trace loop. |
| 3 | 2:30-4:00 | Routing Mechanics | Explain mode logic (economy/balanced/accuracy), budget, and failover. |
| 4 | 4:00-5:30 | Novelty Claims | Position design against single-model and naive cascades. |
| 5 | 5:30-7:30 | Architecture Diagram | Walk component boundaries and data flow contracts. |
| 6 | 7:30-9:00 | Dataset Design | Describe `gatech_pilot` + `demo_world`, split strategy, and label status. |
| 7 | 9:00-10:30 | Preliminary Findings | Present early observations with explicit caveats (sparse cells, unreviewed labels). |
| 8 | 10:30-12:00 | Division of Labor | Map inferred ownership from git history to system modules. |
| 9 | 12:00-13:30 | Individual Contributions | Highlight per-member design/novelty/lessons learned placeholders. |
| 10 | 13:30-15:00 | Risks + Next Steps | Retrieval/tools implementation, data expansion, literature grounding, calibration iteration. |

**Q&A:** 3:00 reserved (15:00-18:00)

---

## Presentation Prep TODOs

- [TODO: Add 3-5 literature citations with verified bibliographic metadata.]
- [TODO: Confirm official team roster and alias mapping from git identities.]
- [TODO: Add each member's personal lessons learned/reflections.]
- [TODO: Verify unresolved dependency/model licenses from primary upstream sources.]
- [TODO: Recompute dataset stats if manifests change before presentation day.]
