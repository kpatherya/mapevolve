"""Check the manifest. Run after every edit to cases.csv or images.csv."""

from __future__ import annotations

import argparse
from collections import Counter

from policy_benchmark.common import images_dir, load_cases, load_config, load_images, read_csv


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m policy_benchmark validate")
    ap.add_argument("--no-files", action="store_true", help="skip checks that need the image folder")
    args = ap.parse_args(argv)
    cfg = load_config()
    cases, images = load_cases(cfg), load_images(cfg)
    img_dir = None if args.no_files else images_dir(cfg)
    from policy_benchmark.common import validate
    errs = validate(cases, images, img_dir, check_hashes=img_dir is not None)
    splits = {r["building_id"]: r["split"] for r in read_csv(cfg["manifest"]["cases"].parent / "building_splits.csv")}
    for c in cases:
        for b in c.buildings:
            if b not in splits:
                errs.append(f"{c.case_id}: building {b} has no split in building_splits.csv (add it there first)")
            elif splits[b] != c.split:
                errs.append(f"{c.case_id}: split {c.split} but building {b} is fixed to {splits[b]}")
    counts = Counter((c.query_type, c.split, "metrics" if c.in_metrics else "example") for c in cases)
    for k, n in sorted(counts.items()):
        print(f"  {k[0]:<22} {k[1]:<8} {k[2]:<8} {n}")
    if errs:
        print(f"\n{len(errs)} problem(s):")
        for e in errs:
            print("  -", e)
        return 1
    print(f"\nOK: {len(cases)} cases, {len(images)} images" + ("" if img_dir is None else ", files and hashes match"))
    return 0
