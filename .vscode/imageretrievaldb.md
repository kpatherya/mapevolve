Currently there is a feature in MapEvolve where if a pair of images are added as an input, we are conducting local image feature matching between them (SIFT) to ensure they are the same.

I would like another feature added, Polaris retrieval, rich after single image input, where similar images from the DB are retrieved and then, as an example, added to the input query in order to provide the VLM router more context as to which landmark we are dealing with.

The latter part we will not valuate (whether additional context actually helps in this setting), but I want to see whether such images can be retrieved cheaply from the db. Could the polaris project (`/Users/kausar/Documents/research/retrieval/polaris`) be helpful in this context, as a cheap method to ensure the right evidence is provided to the VLM.

Plus we can assess the performance of our retrieval pipeline as the ground-truth labels are embedded in the folder structure within `mapevolve/data`.

How can we get this done efficiently?

---

# Local landmark retrieval for the MapEvolve VLM router

## Summary

We implemented a small, local image-retrieval experiment inspired by the
geometric matching baseline in Polaris. Given one query image, it searches the
campus image collection for geometrically similar photographs and can abstain
when the evidence is weak. In the Streamlit demo, the user can inspect the
results and opt in to adding the first candidate as a second image.

The preliminary Tech Tower experiment found **no folder-label false positives
among three returned candidates**, but returned a candidate for only **3 of 18
queries**. This demonstrates that a conservative local filter can produce
promising candidate matches in a small corpus; it does **not** establish a
zero-false-positive guarantee, high recall, large-scale performance, or an
improvement in VLM answers.

## Where retrieval fits in the system

```mermaid
flowchart LR
    Q["Question + one query image"] --> R["Optional local retrieval"]
    DB["Campus image folders"] --> R
    R --> P["Preview ranked candidates"]
    P -->|User opts in| C["Query image + first candidate"]
    P -->|No match or no opt-in| O["Original image only"]
    C --> J["Jev classification + action"]
    O --> J
    J --> M["Model routing"]
    M --> V["Optional VLM answer + answer check"]
```

[PNG: Retrieval in the MapEvolve system](./diagram-images/01-system-integration.png)

**Current integration:** retrieval is a manual, opt-in step in
[`app.py`](../app.py), before classification and routing. The second image is
described in the question as an *unverified candidate that may be a different
location*. Adding it changes the router's image inputs, which can change pair
features, classification, eligible models and costs; it is not merely an
invisible evidence lookup. If no candidate passes the filter, no image is
added. The existing Jev `retrieve_then_answer` action is **not wired to this
retriever** and still reports that automatic retrieval is unimplemented.

The existing two-image pair features provide geometric alignment signals, not
proof that two images depict the same landmark. The new retrieval component
reuses the same SIFT/RANSAC matching logic across a database instead of
checking only a supplied pair.

## Retrieval method

```mermaid
flowchart LR
    I["One query image"] --> S["Resize + SIFT features"]
    D["Precomputed database features"] --> B["Match each candidate"]
    S --> B
    B --> G["Ratio test + RANSAC homography"]
    G --> T{"At least 40 inliers<br/>and 0.70 inlier ratio?"}
    T -->|Yes| K["Rank by inliers; return up to 5"]
    T -->|No| A["Reject candidate"]
```

[PNG: Local retrieval method](./diagram-images/02-local-retrieval.png)

- [`jev_router/retrieval.py`](../jev_router/retrieval.py) builds an in-memory
  index from images directly inside `data/<landmark>/`. Database SIFT
  descriptors are computed once; each query is matched against the entire
  index. [`pair_features.py`](../jev_router/pair_features.py) supplies the
  shared matching and homography logic.
- Candidate matches must pass the **40-inlier / 0.70 inlier-ratio** threshold.
  Returned matches are ordered by inlier count, then inlier ratio and match
  count. The threshold is deliberately conservative, but was selected after
  inspecting preliminary Tech Tower results; it is not independently
  calibrated or a guarantee of correct identity.
- The query path and all **byte-identical** images are excluded, including
  identical copies in other folders. Resized, recompressed or otherwise
  modified copies may still leak into results. SIFT can also be fooled by
  repeated structures and can miss the same place across large viewpoint,
  lighting or seasonal changes.
- Retrieval runs locally without a VLM/API call. “Local” does not mean zero
  compute cost: the prototype performs a brute-force scan and holds features
  in memory. It is not yet a scalable database index.

Polaris is useful **as an architectural inspiration**: its geometric baseline
also uses keypoints and RANSAC. MapEvolve does not invoke Polaris directly.
The Polaris full workflow additionally uses detections, depth and FastVLM, so
it is not a drop-in replacement for this lightweight, folder-based search.

## Data and evaluation protocol

The current campus index contains **66 images in nine landmark folders**,
including 18 Tech Tower images. Fourteen additional Commons photos were added
across the campus folders; source, creator, license, modifications and hashes
are recorded in
[`data/gatech_retrieval_attribution.json`](../data/gatech_retrieval_attribution.json).
The nested `demo_world` dataset is excluded. Folder assignments come from source
descriptions and should be reviewed; the Scheller Tower addition is a wider
view with multiple buildings.

```mermaid
flowchart LR
    T["Each Tech Tower photo as query"] --> H["Hold out query and exact copies"]
    H --> S["Search all campus folders"]
    S --> F["Conservative filter + rank"]
    F --> E["Score returned labels against query folder"]
    E --> R["Review identity and alignment separately"]
```

[PNG: Tech Tower evaluation protocol](./diagram-images/03-evaluation-protocol.png)

The Tech Tower folder determines **which images are queries**, not which
candidates may be returned. All nine folders remain in the search pool, so
other landmarks can produce false positives. Folder labels are used only for
evaluation, not for matching or ranking. Each eligible query must have a
distinct same-folder positive; all 18 Tech Tower images met that condition.
No-result queries count as misses for top-1 accuracy and top-5 hit rate.

### Preliminary result

The recorded run searched the full 66-image index, with `top-k = 5`:

| Measure | Result | Interpretation |
| --- | ---: | --- |
| Top-1 correct / eligible queries | 3 / 18 = **16.7%** | Includes abstentions as misses |
| Top-5 hit rate | 3 / 18 = **16.7%** | At least one same-folder result |
| Coverage | 3 / 18 = **16.7%** | 15 queries returned nothing |
| Candidate precision | 3 / 3 = **100%** | Same-folder labels, only three candidates |
| False-positive candidates | **0 / 3** | Observed, not a guarantee |
| Index construction | **10.34 s** | One-time feature extraction for this run |
| Mean query matching time | **1.87 s** | Warm, precomputed query and database features |

These are **folder-label**, not human-reviewed, results. The three returned
directed matches include a reciprocal pair, so they are not three independent
image pairs. The low coverage is the central trade-off: the filter avoids
weak matches here but misses most queries. Timing is a small local run, not a
large-scale or end-to-end uploaded-image benchmark; the measured query time
excludes query-image decoding and feature extraction. Threshold selection and
evaluation used the same small corpus, so the results are exploratory.

Detailed rankings are in the local
[Tech Tower report](../runs/retrieval/tech-tower.json), with a
[review sheet](../runs/retrieval/tech-tower-review.csv). These generated
`runs/` files are ignored by Git and are snapshots, not a portable benchmark.
The earlier all-landmark run used a different corpus and a looser filter; its
percentages are not directly comparable to this result.

The [match-flow visualization](./tech-tower-match-flow.html) shows the three
directed retrievals and sampled inlier lines. It also exposes a geometric
failure in the third result: 59 of its 62 reported inliers map to one
candidate keypoint. The current matcher admits this degenerate result, so its
inlier count is not reliable evidence of alignment even though both images
have the same folder label. This issue has not yet been fixed.

```mermaid
flowchart LR
    A["Third returned pair"] --> B["62 reported RANSAC inliers"]
    B --> C["59 inliers share one candidate keypoint"]
    C --> D["Degenerate homography can pass the current threshold"]
    D --> E["Alignment evidence is unreliable"]
    E --> F["Human review and matcher fix needed"]
```

[PNG: Observed geometric failure mode](./diagram-images/04-geometric-failure.png)

For review, annotate each returned pair's identity (`yes`/`no`) and viewpoint
alignment (`aligned`, `partially_aligned`, `unaligned`, or `unreviewable`).
Same landmark and geometric alignment are different properties. Review accepted
and sampled rejected pairs: inspecting only returned pairs cannot measure
missed positives. The review score reports its denominators and excludes
unreviewed labels from reviewed-pair precision.

## Does retrieval improve VLM in-context learning?

**Plausible, but not demonstrated here.** A genuinely relevant reference image
could expose distinctive landmark details or an overlapping viewpoint that the
query alone does not show. It might help a VLM compare scenes or avoid
misidentifying a building. Conversely, a wrong or ambiguous candidate can
contaminate an answer, and even a correct landmark match may show a different
time, viewpoint or nearby building. The VLM may ignore the reference, confuse
image roles, or infer unsupported changes. A geometrically aligned image is not
independently verified evidence of a landmark name or historical fact.

The current demo supplies an additional **unlabeled candidate image** and a
cautionary instruction; it does not supply a labeled image-answer example.
It is therefore more precise to call this *retrieval-augmented visual context*
than to claim demonstrated few-shot in-context learning. Multimodal few-shot
learning is possible in models designed for it (for example,
[Flamingo](https://arxiv.org/abs/2204.14198)), but that result does not prove
that this router or its available VLMs benefit from these retrieved images.
More context can also cost more and need not be used reliably; see the
language-model context study
[Lost in the Middle](https://arxiv.org/abs/2307.03172) for a related, not
directly equivalent, caution.

A future **separate** VLM experiment could compare the same held-out queries
with: (1) the original image only, (2) a human-verified reference, and
(3) the retriever's candidate, including its abstentions. Keep the model and
question fixed for a controlled comparison, then separately measure any
router-induced model changes. Blindly grade landmark accuracy, unsupported
claims, answer quality, latency and cost; record the reference's identity and
viewpoint. Include negative or mismatched references to quantify contamination.
That experiment has **not** been run.

## Path toward larger image collections

```mermaid
flowchart LR
    Q["Query image"] --> C["Coarse candidate index<br/>(future)"]
    C --> S["SIFT/RANSAC verification<br/>on shortlisted images"]
    S --> A{"Evidence sufficient?"}
    A -->|No| N["Abstain"]
    A -->|Yes| V["Unverified candidate for review / VLM"]
```

[PNG: Proposed large-scale retrieval](./diagram-images/05-proposed-scale.png)

For scale, evaluate a compact coarse index, such as a visual-word inverted
index or approximate-nearest-neighbor image descriptors, followed by the
existing geometric check on a shortlist. This is a proposed design, not
implemented or benchmarked; its shortlist can miss true matches and must be
measured against the full-scan baseline. Depending on the descriptor, its
compute cost may be substantially different from SIFT.

Before claiming production-quality or near-zero false positives:

1. Build independently reviewed identity and alignment labels, including
   visually similar buildings, repeated facades, different seasons and
   **no-positive/open-set** queries.
2. Separate threshold development from a held-out test, preferably grouping
   photographs by capture session or source to reduce near-duplicate leakage.
3. Measure false-positive rate on negative queries, precision of accepted
   candidates, recall/coverage, abstention, and uncertainty alongside
   top-k results. A zero count on three candidates is not a reliability bound.
4. Compare the full scan and shortlist at increasing database sizes, recording
   index build time, memory/storage, recall, CPU use and end-to-end latency.
5. Only then assess whether verified references improve VLM answers enough to
   justify added image tokens, latency and routing effects.

## Reproduce the local experiment

From the `mapevolve` directory, with the project dependencies installed:

```bash
python -m scripts.evaluate_retrieval --query-landmark tech-tower --top-k 5 \
  --output runs/retrieval/tech-tower.json \
  --review runs/retrieval/tech-tower-review.csv
```

Use fresh output paths to preserve existing annotations, or explicitly pass
`--overwrite` to replace both files. After completing the review sheet:

```bash
python -m scripts.score_retrieval_review \
  --report runs/retrieval/tech-tower.json \
  --review runs/retrieval/tech-tower-review.csv
```

Start the demo with `streamlit run app.py`; use a single image and select
**Find similar images**. The user must explicitly opt in to adding the first
candidate. Restart the app after changing the image folders to rebuild its
cached index.