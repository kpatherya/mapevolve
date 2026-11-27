"""One dev / held-out split for every benchmark case: the image-pair cases
(cross-view, time comparison) and the frozen single-image cases (landmark
identification, factual retrieval, `MEI-*`).

Rules, in order:

1. A case goes to the split of its building (building_splits.csv), so the
   router is tuned on dev buildings and judged on buildings it never saw.
2. Both datasets draw on the same photo pool, so an image may appear in only
   one split. If a single-image case uses a photo that an image-pair case
   already placed, the case follows that photo (rule 2 wins over rule 1).
   Such cases are marked `assigned_by=image` with the reason in `note`.

The frozen MEI files are not edited (their checksums are locked); this file
only records which split each case belongs to.

    python -m policy_benchmark split            # check the committed final_split.csv
    python -m policy_benchmark split --build    # rebuild it (needs the MEI cases.json)
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from policy_benchmark.common import PKG, ROOT, SPLITS, load_cases, load_config, read_csv

MANIFEST = PKG / "manifest"
OUT = MANIFEST / "final_split.csv"
FIELDS = ["case_id", "dataset", "query_type", "split", "buildings", "images", "assigned_by", "note"]
MEI_CASES = ROOT / "benchmark" / "frozen" / "mapevolve_v1" / "cases.json"

# MEI location ids that differ from the building ids used in building_splits.csv.
MEI_LOCATION_ALIASES = {
    "campanile": "kessler-campanile",
    "george": "scheller-george",
    "scheller-tower": "scheller-george",
}
# Cases the building rule cannot place on its own.
MANUAL = {
    # Close-up of a GT logo on Scheller Tower; the label is "unknown" on purpose
    # (the question is whether the logo alone identifies the building).
    "MEI-LI-037": ("scheller-george", "location_id is 'unknown-tower'; image is Scheller_Tower/26-R10410-P58-009.jpg"),
}


def norm_image(path: str) -> str:
    p = path.replace("\\", "/").strip()
    if p.startswith("MapEvolve_Images/"):
        p = p[len("MapEvolve_Images/"):]
    return p.lower()


def _mei_rows(mei_path: Path) -> list[dict]:
    data = json.loads(mei_path.read_text(encoding="utf-8"))
    cases = data["cases"] if isinstance(data, dict) and "cases" in data else data
    cases = list(cases.values()) if isinstance(cases, dict) else cases
    rows = []
    for c in cases:
        labels = c.get("labels") or {}
        src = labels.get("source_image") or labels.get("source") or ""
        building, note = MANUAL.get(c["case_id"], (MEI_LOCATION_ALIASES.get(c["location_id"], c["location_id"]), ""))
        rows.append({"case_id": c["case_id"], "dataset": "mei_frozen_v1", "query_type": c["query_type"],
                     "buildings": building, "images": src.replace("MapEvolve_Images/", ""), "note": note})
    return rows


def build(mei_path: Path = MEI_CASES) -> list[dict]:
    cfg = load_config()
    building_split = {r["building_id"]: r["split"] for r in read_csv(MANIFEST / "building_splits.csv")}
    rows: list[dict] = []
    image_split: dict[str, str] = {}
    for c in load_cases(cfg):  # image-pair cases: split already fixed in cases.csv
        imgs = [p for p in c.images if p]
        rows.append({"case_id": c.case_id, "dataset": "pairs", "query_type": c.query_type, "split": c.split,
                     "buildings": "|".join(c.buildings), "images": "|".join(imgs),
                     "assigned_by": "building", "note": ""})
        for p in imgs:
            image_split[norm_image(p)] = c.split
    for r in _mei_rows(mei_path):
        by_building = building_split.get(r["buildings"])
        by_image = image_split.get(norm_image(r["images"]))
        if by_image and by_image != by_building:
            r.update(split=by_image, assigned_by="image",
                     note="; ".join(x for x in (r["note"], f"image already in {by_image} via the pair cases; "
                                                f"building {r['buildings']} alone would give {by_building}") if x))
        elif by_building:
            r.update(split=by_building, assigned_by="building")
        else:
            raise SystemExit(f"{r['case_id']}: building {r['buildings']!r} has no split; add it to building_splits.csv")
        rows.append(r)
    return rows


def check(rows: list[dict]) -> list[str]:
    errs = []
    seen = Counter(r["case_id"] for r in rows)
    errs += [f"duplicate case_id {k}" for k, n in seen.items() if n > 1]
    by_image, by_building = defaultdict(set), defaultdict(set)
    for r in rows:
        if r["split"] not in SPLITS:
            errs.append(f"{r['case_id']}: split {r['split']!r} not in {SPLITS}")
        for p in filter(None, r["images"].split("|")):
            by_image[norm_image(p)].add(r["split"])
        if r["assigned_by"] == "building":
            for b in filter(None, r["buildings"].split("|")):
                by_building[b].add(r["split"])
    errs += [f"image {p} is in both splits" for p, s in by_image.items() if len(s) > 1]
    errs += [f"building {b} is in both splits (building-assigned cases)" for b, s in by_building.items() if len(s) > 1]
    pairs = {c.case_id: c.split for c in load_cases(load_config())}
    for r in rows:
        if r["dataset"] == "pairs" and pairs.get(r["case_id"]) != r["split"]:
            errs.append(f"{r['case_id']}: split {r['split']} disagrees with cases.csv ({pairs.get(r['case_id'])})")
    missing = set(pairs) - {r["case_id"] for r in rows}
    errs += [f"{cid}: in cases.csv but not in final_split.csv" for cid in sorted(missing)]
    return errs


def load() -> list[dict]:
    return read_csv(OUT)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m policy_benchmark split")
    ap.add_argument("--build", action="store_true", help="rebuild final_split.csv from both datasets")
    ap.add_argument("--mei", type=Path, default=MEI_CASES, help="frozen MEI cases.json (default: %(default)s)")
    args = ap.parse_args(argv)
    if args.build:
        if not args.mei.exists():
            raise SystemExit(f"{args.mei} not found. It is on the benchmarking-factual-landmarking branch:\n"
                             f"  git show origin/benchmarking-factual-landmarking:benchmark/frozen/mapevolve_v1/cases.json > mei_cases.json\n"
                             f"  python -m policy_benchmark split --build --mei mei_cases.json")
        rows = build(args.mei)
        with OUT.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {OUT.relative_to(ROOT)}")
    rows = load()
    for (ds, qt, sp), n in sorted(Counter((r["dataset"], r["query_type"], r["split"]) for r in rows).items()):
        print(f"  {ds:<14} {qt:<24} {sp:<8} {n}")
    moved = [r for r in rows if r["assigned_by"] == "image"]
    for r in moved:
        print(f"  placed by image: {r['case_id']} -> {r['split']} ({r['note']})")
    errs = check(rows)
    if errs:
        print(f"\n{len(errs)} problem(s):")
        for e in errs:
            print("  -", e)
        return 1
    print(f"\nOK: {len(rows)} cases, no building or image in both splits")
    return 0
