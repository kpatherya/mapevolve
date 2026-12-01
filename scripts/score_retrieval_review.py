"""Score manually reviewed retrieval pairs against an evaluation report."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from jev_router.dataset import ROOT


def score_review(report: dict[str, Any], review_path: Path) -> dict[str, Any]:
    expected = {
        (row["query"], rank, match["path"]): match
        for row in report["queries"]
        for rank, match in enumerate(row["matches"], 1)
    }
    annotations: dict[tuple[str, int, str], tuple[bool | None, str]] = {}
    with review_path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        required = {"query", "rank", "candidate", "reviewed_same_landmark", "reviewed_alignment"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Review CSV must have columns: {', '.join(sorted(required))}")
        for line, row in enumerate(reader, 2):
            try:
                key = (row["query"], int(row["rank"]), row["candidate"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid rank on review CSV line {line}") from exc
            if key not in expected or key in annotations:
                raise ValueError(f"Unexpected or duplicate pair on review CSV line {line}: {key}")
            same = row["reviewed_same_landmark"].strip().lower()
            alignment = row["reviewed_alignment"].strip().lower()
            if same not in ("", "yes", "no"):
                raise ValueError(f"Expected yes, no, or blank for same landmark on line {line}")
            if alignment not in ("", "aligned", "partially_aligned", "unaligned", "unreviewable"):
                raise ValueError(f"Invalid reviewed alignment on line {line}: {alignment}")
            annotations[key] = ({"yes": True, "no": False}.get(same), alignment)
    if set(annotations) != set(expected):
        raise ValueError("Review CSV is missing pairs from the evaluation report")

    top1_total = top1_correct = top1_false = topk_total = topk_correct = 0
    for row in report["queries"]:
        labels = [annotations[(row["query"], rank, match["path"])][0]
                  for rank, match in enumerate(row["matches"], 1)]
        if not labels or labels[0] is not None:
            top1_total += 1
            top1_correct += bool(labels and labels[0])
            top1_false += bool(labels and labels[0] is False)
        if all(label is not None for label in labels):
            topk_total += 1
            topk_correct += any(labels)
    alignment_pairs = [
        (expected[key]["alignment"], annotation[1])
        for key, annotation in annotations.items()
        if annotation[1] and annotation[1] != "unreviewable"
    ]
    alignment_correct = sum(automatic == reviewed for automatic, reviewed in alignment_pairs)
    reviewed_labels = [same for same, _ in annotations.values() if same is not None]
    reviewed_false = sum(not same for same in reviewed_labels)
    return {
        "eligible_queries": len(report["queries"]),
        "top_k": report["top_k"],
        "top1_scored_queries": top1_total,
        "top1_correct": top1_correct,
        "top1_false_positives": top1_false,
        "top1_accuracy_percent": 100 * top1_correct / top1_total if top1_total else None,
        "topk_fully_reviewed_queries": topk_total,
        "topk_hit_count": topk_correct,
        "topk_hit_rate_percent": 100 * topk_correct / topk_total if topk_total else None,
        "reviewed_candidates": len(reviewed_labels),
        "reviewed_false_positive_candidates": reviewed_false,
        "reviewed_candidate_precision_percent": (
            100 * (len(reviewed_labels) - reviewed_false) / len(reviewed_labels) if reviewed_labels else None
        ),
        "alignment_reviewed_pairs": len(alignment_pairs),
        "alignment_agreements": alignment_correct,
        "alignment_agreement_percent": 100 * alignment_correct / len(alignment_pairs) if alignment_pairs else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=ROOT / "runs" / "retrieval" / "evaluation.json")
    parser.add_argument("--review", type=Path, default=ROOT / "runs" / "retrieval" / "review.csv")
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    print(json.dumps(score_review(report, args.review), indent=2))


if __name__ == "__main__":
    main()
