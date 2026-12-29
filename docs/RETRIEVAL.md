# Experimental local landmark retrieval

This section was in the README until commit 82d842f and is restored here because
`jev_router/retrieval.py`, the app toggle and `scripts/evaluate_retrieval.py` are still on main.

The demo can search for images similar to a **single** uploaded or demo image.
Click **Find similar images** to inspect suggestions; optionally add the first
result to the query. This is off by default, changes the router's image inputs,
and does not establish that the additional context improves VLM answers. A
retrieved image is explicitly described to the VLM as an unverified candidate.
Restart the app to rebuild its in-memory index after changing the image folders.

This CPU baseline precomputes SIFT descriptors for images directly inside
`data/<landmark>/`, then ranks candidates by SIFT ratio-test matches and RANSAC
homography inliers, using the existing pair-feature implementation. It excludes
the query file itself and byte-identical images. Only candidates with at least
40 RANSAC inliers and an inlier ratio of at least 0.70 are returned; otherwise
the system abstains. These conservative thresholds were chosen after inspecting
preliminary Tech Tower results, not calibrated or independently validated, and
do not guarantee correctness. Re-encoded or resized copies of a query are not
reliably detected as duplicates. Folder names are **not** used to rank matches.
The nested `data/demo_world/images/`
is not a landmark-labelled folder and is excluded. No cloud calls are needed for
retrieval. This follows the geometric idea in Polaris's keypoint baseline;
Polaris's full workflow additionally uses detections, depth and FastVLM, so it
is not a direct drop-in image database retriever.

Additional campus images named `commons-*.jpg` come from Wikimedia Commons;
their sources, creators, licenses, modifications and SHA-256 hashes are in
`data/gatech_retrieval_attribution.json`. Folder assignments are based on
source descriptions and need human review. In particular, the added
Scheller Tower image is a wider view containing more than one building.

Run the folder-label evaluation and create a review sheet:

```bash
python -m scripts.evaluate_retrieval --top-k 5
```

For Tech Tower queries against **all** landmark folders:

```bash
python -m scripts.evaluate_retrieval --query-landmark tech-tower --top-k 5 \
  --output runs/retrieval/tech-tower.json --review runs/retrieval/tech-tower-review.csv
```

By default this writes `runs/retrieval/evaluation.json` and
`runs/retrieval/review.csv`; use `--data`, `--output` and `--review` to change
paths. It indexes once, then queries each image against the others, excluding
the query itself and all byte-identical copies. Queries with no distinct same-folder positive are
listed separately and excluded from the denominator. Top-1 accuracy and
top-k hit rate are percentages of eligible queries; no-result queries count as
misses. Coverage and top-1 accuracy conditional on a result, index time, and
mean query time are also reported. The report counts top-1 false positives,
false-positive candidates and queries with any false positive, and reports
candidate precision. Folder labels are only used to select evaluation queries
and score results, never to filter the candidate pool or rank results. Inspect
the JSON for individual rankings. Older reports are snapshots and must be
rerun after changing images or thresholds.

The CSV provides each retrieved pair, its folder-derived same-landmark label,
inliers, provisional automatic alignment label, and blank columns for human
same-landmark and alignment review. Fill `reviewed_same_landmark` with `yes` or
`no` and `reviewed_alignment` with `aligned`, `partially_aligned`, `unaligned`,
or `unreviewable`, then score the annotations separately:

```bash
python -m scripts.score_retrieval_review
```

For the Tech Tower example, pass `--report runs/retrieval/tech-tower.json
--review runs/retrieval/tech-tower-review.csv`.

The review score reports its denominators: top-1 includes reviewed first results
and no-result queries; top-k includes only fully reviewed result lists and
no-result queries. Alignment agreement compares automatic and reviewed
alignment per reviewed pair, excluding unreviewable pairs. Incomplete review
can bias these numbers. Evaluation refuses to replace existing output or review
files unless `--overwrite` is passed; use different `--output` and `--review`
paths to preserve annotations.
Same landmark is not the same as geometric alignment: folder
labels may be wrong, and SIFT can fail for different viewpoints, seasons or
texture. Alignment labels are heuristic, not human ground truth. Review the
images and labels before reporting conclusions. This leave-one-image-out
experiment can contain near-duplicates and is not an independent held-out
benchmark; single-image landmarks and byte-identical-only positives cannot be
evaluated under this protocol.
