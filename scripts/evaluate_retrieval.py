"""Evaluate local image retrieval and export candidates for human review."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

from jev_router.dataset import ROOT
from jev_router.retrieval import build_index, evaluate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--query-landmark", help="Evaluate only queries from this folder; search the full database")
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "retrieval" / "evaluation.json")
    parser.add_argument("--review", type=Path, default=ROOT / "runs" / "retrieval" / "review.csv")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing output and review files")
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be positive")
    if args.output.resolve() == args.review.resolve():
        parser.error("--output and --review must be different files")
    if not args.overwrite and (args.output.exists() or args.review.exists()):
        parser.error("Output or review file already exists; choose new paths or pass --overwrite")

    start = time.perf_counter()
    index = build_index(args.data)
    index_seconds = time.perf_counter() - start
    report = evaluate(index, args.top_k, query_landmark=args.query_landmark)
    report["index_seconds"] = index_seconds
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.review.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    fields = [
        "query", "query_landmark", "rank", "candidate", "candidate_landmark",
        "same_folder", "inliers", "inlier_ratio", "automatic_alignment",
        "reviewed_same_landmark", "reviewed_alignment", "review_notes",
    ]
    with args.review.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in report["queries"]:
            for rank, match in enumerate(row["matches"], 1):
                writer.writerow({
                    "query": row["query"], "query_landmark": row["landmark"],
                    "rank": rank, "candidate": match["path"], "candidate_landmark": match["landmark"],
                    "same_folder": match["same_landmark"], "inliers": match["inliers"],
                    "inlier_ratio": match["inlier_ratio"], "automatic_alignment": match["alignment"],
                })
    summary = {key: value for key, value in report.items() if key != "queries"}
    print(json.dumps(summary, indent=2))
    print(f"Detailed results: {args.output}\nReview sheet: {args.review}")


if __name__ == "__main__":
    main()
