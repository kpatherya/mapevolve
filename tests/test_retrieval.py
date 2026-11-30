from __future__ import annotations

import csv
import json
import subprocess
import sys

import cv2
import numpy as np
import pytest
from PIL import Image

from jev_router.retrieval import IndexedImage, build_index, evaluate, retrieve, retrieve_features
from scripts.score_retrieval_review import score_review


@pytest.fixture
def image_database(tmp_path):
    root = tmp_path / "data"
    for folder in ("alpha", "beta", "singleton", "demo_world/images"):
        (root / folder).mkdir(parents=True)
    rng = np.random.default_rng(42)
    image = rng.integers(0, 256, (240, 240, 3), dtype=np.uint8)
    Image.fromarray(image).save(root / "alpha" / "a.png")
    moved = cv2.warpAffine(image, np.float32([[1, 0, 8], [0, 1, 5]]), (240, 240))
    Image.fromarray(moved).save(root / "alpha" / "b.png")
    # A byte-identical copy in another folder must not appear as a candidate.
    (root / "beta" / "copy.png").write_bytes((root / "alpha" / "a.png").read_bytes())
    Image.fromarray(np.zeros((240, 240, 3), dtype=np.uint8)).save(root / "singleton" / "blank.png")
    Image.fromarray(image).save(root / "demo_world" / "images" / "nested.png")
    return root


def test_retrieval_geometry_and_duplicate_exclusion(image_database):
    index = build_index(image_database)
    assert len(index) == 4
    results = retrieve(image_database / "alpha" / "a.png", index)
    assert len(results) == 1
    assert results[0].image.path.name == "b.png"
    assert results[0].inliers >= 20
    assert results[0].alignment == "aligned"
    assert [m.image.path for m in retrieve((image_database / "alpha" / "a.png").read_bytes(), index)] == [
        results[0].image.path
    ]
    assert retrieve(image_database / "singleton" / "blank.png", index) == []


def test_query_path_is_excluded_even_if_index_is_stale(image_database):
    index = build_index(image_database)
    query = image_database / "alpha" / "a.png"
    # Keep visual features identical but change the file's byte hash.
    with query.open("ab") as file:
        file.write(b"changed")
    assert query not in [match.image.path for match in retrieve(query, index)]


def test_conservative_threshold_uses_exact_ratio_and_inlier_count(tmp_path, monkeypatch):
    images = [
        IndexedImage(tmp_path / name, "any", name, name, None)
        for name in ("below-count", "below-ratio", "at-threshold")
    ]
    stats = {
        "below-count": (39, 50),
        "below-ratio": (6999, 10000),
        "at-threshold": (42, 60),
    }

    def fake_alignment(_ka, _da, kb, _db):
        inliers, good = stats[kb]
        return {"inliers": inliers, "good_matches": good, "inlier_ratio": round(inliers / good, 3)}

    monkeypatch.setattr("jev_router.retrieval.keypoint_alignment_from_descriptors", fake_alignment)
    matches = retrieve_features([], None, "query", images)
    assert [m.image.path.name for m in matches] == ["at-threshold"]
    assert matches[0].inlier_ratio == 0.7


def test_query_filter_still_searches_all_landmarks(image_database, monkeypatch):
    index = build_index(image_database)
    monkeypatch.setattr(
        "jev_router.retrieval.keypoint_alignment_from_descriptors",
        lambda *_: {"inliers": 70, "good_matches": 100, "inlier_ratio": 0.7},
    )
    report = evaluate(index, top_k=10, query_landmark="alpha")
    assert {row["landmark"] for row in report["queries"]} == {"alpha"}
    assert any(not match["same_landmark"] for row in report["queries"] for match in row["matches"])
    assert report["false_positive_candidates"] > 0
    with pytest.raises(ValueError, match="No indexed images"):
        evaluate(index, query_landmark="unknown")


def test_evaluation_denominator_and_abstention(image_database):
    index = build_index(image_database)
    report = evaluate(index, top_k=2)
    assert report["eligible_queries"] == 2
    assert len(report["excluded_queries_no_distinct_positive"]) == 2
    assert report["top1_accuracy_percent"] == 100
    assert report["topk_hit_rate_percent"] == 100
    assert report["coverage_percent"] == 100
    assert all(row["matches"][0]["same_landmark"] for row in report["queries"])
    assert all(match["path"] != row["query"] for row in report["queries"] for match in row["matches"])


def test_no_matches_count_as_incorrect(tmp_path):
    folder = tmp_path / "place"
    folder.mkdir()
    Image.fromarray(np.zeros((50, 50, 3), dtype=np.uint8)).save(folder / "a.png")
    Image.fromarray(np.full((50, 50, 3), 255, dtype=np.uint8)).save(folder / "b.png")
    report = evaluate(build_index(tmp_path))
    assert report["eligible_queries"] == 2
    assert report["top1_accuracy_percent"] == report["topk_hit_rate_percent"] == 0
    assert report["coverage_percent"] == 0
    assert report["top1_accuracy_when_returned_percent"] is None
    review = tmp_path / "review.csv"
    review.write_text("query,rank,candidate,reviewed_same_landmark,reviewed_alignment\n")
    scores = score_review(report, review)
    assert scores["top1_scored_queries"] == scores["topk_fully_reviewed_queries"] == 2
    assert scores["top1_accuracy_percent"] == scores["topk_hit_rate_percent"] == 0


def test_invalid_inputs_are_explicit(image_database):
    index = build_index(image_database)
    with pytest.raises(ValueError, match="top_k"):
        retrieve(image_database / "alpha" / "a.png", index, 0)
    (image_database / "alpha" / "broken.jpg").write_bytes(b"not an image")
    with pytest.raises(ValueError, match="broken.jpg"):
        build_index(image_database)


def test_cli_writes_review_and_detailed_results(image_database, tmp_path):
    output, review = tmp_path / "report.json", tmp_path / "review.csv"
    subprocess.run(
        [sys.executable, "-m", "scripts.evaluate_retrieval", "--data", str(image_database),
         "--top-k", "2", "--output", str(output), "--review", str(review)],
        check=True, capture_output=True, text=True,
    )
    report = json.loads(output.read_text())
    with review.open(newline="") as file:
        rows = list(csv.DictReader(file))
    assert report["eligible_queries"] == 2
    assert len(rows) == sum(len(query["matches"]) for query in report["queries"])
    assert rows[0]["reviewed_alignment"] == ""
    rows[0]["reviewed_same_landmark"] = "yes"
    rows[0]["reviewed_alignment"] = rows[0]["automatic_alignment"]
    with review.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    scores = score_review(report, review)
    assert scores["top1_scored_queries"] == 1
    assert scores["top1_accuracy_percent"] == 100
    assert scores["alignment_agreement_percent"] == 100
    rows[0]["reviewed_same_landmark"] = "maybe"
    with review.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="Expected yes, no"):
        score_review(report, review)
    result = subprocess.run(
        [sys.executable, "-m", "scripts.evaluate_retrieval", "--data", str(image_database),
         "--output", str(output), "--review", str(review)],
        capture_output=True, text=True,
    )
    assert result.returncode != 0
    assert "--overwrite" in result.stderr
