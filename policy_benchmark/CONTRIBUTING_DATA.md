# Adding photos and cases

Images live in the shared Box folder **`MapEvolve_Images`**, never in git. The
repo holds only the manifest: `policy_benchmark/manifest/images.csv` (one row
per image) and `policy_benchmark/manifest/cases.csv` (one row per case).

## 1. Add photos to Box

| Folder | What goes there |
| --- | --- |
| `<Building_Name>/` (e.g. `Clough/`, `Tech_Tower/`) | Georgia Tech archive photos, original filenames |
| `Test Sample/` | Team phone photos from the first round (keep as is) |
| `Pilot_Pairs/` | Resized copies from the earlier pilot (source unknown; examples only) |
| `Own_Photos/<building-id>/` | **New team photos**: `YYYY-MM-DD_<initials>_<nn>.jpg`, e.g. `2026-11-20_AH_01.jpg` |

Rules:
* **Upload originals unchanged.** No renaming of existing files, no edits, no re-export or HEIC→JPEG conversion
  after the hash is recorded. A changed file breaks its SHA-256 and `validate` will flag it.
* Phone photos usually contain **GPS**. That's fine in Box (team only). The benchmark strips it before any
  model sees an image.
* Record where every image came from. An image with an unknown source can be shown as an example but not
  counted in the metrics.
* Changed pairs are the scarcest data. **Rephotography** helps most: stand where an archive photo was taken
  and shoot the same view today.

## 2. Add the image rows (`images.csv`)

| Column | Example |
| --- | --- |
| `path` | `Own_Photos/clough/2026-11-20_AH_01.jpg` (relative to `MapEvolve_Images`) |
| `building_id` | `clough` (lowercase, hyphens; reuse existing IDs) |
| `source` | `own_photo`, `gt_archive`, or `pilot_copy` |
| `capture_date` | `2026-11-20` |
| `sha256` | `shasum -a 256 "<file>"`, first column |
| `provenance` | who or what it came from (photographer, archive, URL and licence) |
| `view`, `notes` | optional: `exterior-front`, `interior`, visible text |

## 3. Add the cases (`cases.csv`)

One row per pair. Leave the `question` exactly as the other cases of the same type have it.

| Column | Values |
| --- | --- |
| `case_id` | `CV-…` for cross-view, `TC-…` for time comparison; unique |
| `query_type` | `cross_view_matching` or `temporal_comparison` |
| `split` | the split of the building(s), from `building_splits.csv` |
| `img_a`, `img_b` | image paths. For time comparison, **A is the earlier photo** |
| `expected_behavior` | `answer`, or `abstain` when the two images share too little to answer |
| `same_building` | `yes` / `no` |
| `changed` | time comparison, same building, answerable: `yes` / `no` |
| `true_change` | if `changed = yes`: one line naming the real change |
| `difficulty` | `easy` / `moderate` / `hard` |
| `in_metrics` | `true`, or `false` for examples (e.g. unknown image source) |
| `buildings` | building IDs in the pair, `|`-separated, e.g. `clough|klaus` |
| `hard_negative` | cross-view: `true` for deliberate look-alike traps |
| `confounders`, `rationale` | what makes it tricky; why the label is what it is |
| `label_status` | `draft` until a second person checks it, then `human_reviewed` |

### What counts as a change

* **Change:** lasting, deliberate physical change: construction, demolition, renovation, restoration,
  new or removed structures, artwork or signage, and **deliberate landscaping** (new or removed beds,
  paths, plantings).
* **Not a change:** lighting, weather, season, blooming or dried plants, people, vehicles, framing,
  viewpoint, image quality, temporary objects (scaffolding during a shoot, a maintenance gondola),
  a fountain switched off, colour or tone of an old print.
* **Abstain** (`expected_behavior = abstain`): the same building, but the views share too little to
  compare, for example interior vs. exterior, no overlapping region, or a building hidden by foliage.

## 4. Splits

Every building is fixed to `dev` or `heldout` in `manifest/building_splits.csv`. A case may only use
buildings from one split, so related photos never leak across splits.

* **Existing building:** use its split.
* **New building:** add a row **before running anything** on its cases. Pick the split that keeps
  roughly 60% of each query type in dev, and agree on it with the team.
* **Never move a building** after results exist, and don't look at held-out results while tuning.

## 5. Check

```bash
python -m policy_benchmark validate
```

It checks values, labels, splits (no building or image in both), that every file exists, and that every
hash matches. Then a second teammate reviews the new labels and sets `label_status = human_reviewed`.
