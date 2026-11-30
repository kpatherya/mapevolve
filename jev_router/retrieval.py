"""Local landmark image retrieval using precomputed SIFT and geometric verification."""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from jev_router.image_meta import ImageSource
from jev_router.pair_features import (
    _load_gray_and_bgr,
    alignment_label,
    keypoint_alignment_from_descriptors,
)

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
MIN_INLIERS = 40
MIN_INLIER_RATIO = 0.70


@dataclass
class IndexedImage:
    path: Path
    landmark: str
    sha256: str
    keypoints: Any
    descriptors: np.ndarray | None


@dataclass
class RetrievalMatch:
    image: IndexedImage
    good_matches: int
    inliers: int
    inlier_ratio: float
    alignment: str


def image_hash(source: ImageSource) -> str:
    data = Path(source).read_bytes() if isinstance(source, (str, Path)) else source
    return hashlib.sha256(data).hexdigest()


def _features(source: ImageSource) -> tuple[Any, np.ndarray | None]:
    gray, _ = _load_gray_and_bgr(source)
    return cv2.SIFT_create(nfeatures=3000).detectAndCompute(gray, None)


def build_index(root: Path) -> list[IndexedImage]:
    """Index images immediately inside landmark folders, not nested datasets."""
    if not root.is_dir():
        raise ValueError(f"Image database is not a directory: {root}")
    paths = sorted(
        p for folder in root.iterdir() if folder.is_dir()
        for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    )
    if not paths:
        raise ValueError(f"No images found directly inside landmark folders in {root}")
    index = []
    for path in paths:
        try:
            keypoints, descriptors = _features(path)
            index.append(IndexedImage(path, path.parent.name, image_hash(path), keypoints, descriptors))
        except (OSError, ValueError, cv2.error) as exc:
            raise ValueError(f"Could not index image {path}: {exc}") from exc
    return index


def retrieve_features(
    keypoints: Any,
    descriptors: np.ndarray | None,
    sha256: str,
    index: list[IndexedImage],
    top_k: int = 5,
    query_path: Path | None = None,
) -> list[RetrievalMatch]:
    """Rank without labels; exclude the query path and byte-identical copies."""
    if top_k < 1:
        raise ValueError("top_k must be positive")
    matches = []
    for image in index:
        if image.sha256 == sha256 or (query_path is not None and image.path.resolve() == query_path.resolve()):
            continue
        stats = keypoint_alignment_from_descriptors(keypoints, descriptors, image.keypoints, image.descriptors)
        ratio = stats["inliers"] / stats["good_matches"] if stats["good_matches"] else 0.0
        if stats["inliers"] < MIN_INLIERS or ratio < MIN_INLIER_RATIO:
            continue
        matches.append(RetrievalMatch(
            image=image,
            good_matches=stats["good_matches"],
            inliers=stats["inliers"],
            inlier_ratio=ratio,
            alignment=alignment_label(stats["inliers"], ratio),
        ))
    matches.sort(key=lambda m: (-m.inliers, -m.inlier_ratio, -m.good_matches, str(m.image.path)))
    return matches[:top_k]


def retrieve(source: ImageSource, index: list[IndexedImage], top_k: int = 5) -> list[RetrievalMatch]:
    keypoints, descriptors = _features(source)
    query_path = Path(source) if isinstance(source, (str, Path)) else None
    return retrieve_features(keypoints, descriptors, image_hash(source), index, top_k, query_path)


def evaluate(index: list[IndexedImage], top_k: int = 5, query_landmark: str | None = None) -> dict[str, Any]:
    """Leave-one-image-out evaluation against the entire index."""
    if top_k < 1:
        raise ValueError("top_k must be positive")
    if query_landmark is not None and not any(item.landmark == query_landmark for item in index):
        raise ValueError(f"No indexed images for query landmark: {query_landmark}")
    rows = []
    excluded = []
    for query in index:
        if query_landmark is not None and query.landmark != query_landmark:
            continue
        if not any(item.landmark == query.landmark and item.sha256 != query.sha256 for item in index):
            excluded.append(str(query.path))
            continue
        start = time.perf_counter()
        matches = retrieve_features(query.keypoints, query.descriptors, query.sha256, index, top_k, query.path)
        elapsed = time.perf_counter() - start
        rows.append({
            "query": str(query.path),
            "landmark": query.landmark,
            "latency_seconds": elapsed,
            "matches": [{
                "path": str(m.image.path), "landmark": m.image.landmark,
                "same_landmark": m.image.landmark == query.landmark,
                "inliers": m.inliers, "inlier_ratio": m.inlier_ratio,
                "good_matches": m.good_matches, "alignment": m.alignment,
            } for m in matches],
        })
    n = len(rows)
    returned = sum(bool(row["matches"]) for row in rows)
    top1 = sum(bool(row["matches"]) and row["matches"][0]["same_landmark"] for row in rows)
    topk = sum(any(m["same_landmark"] for m in row["matches"]) for row in rows)
    candidates = sum(len(row["matches"]) for row in rows)
    false_candidates = sum(not m["same_landmark"] for row in rows for m in row["matches"])
    false_queries = sum(any(not m["same_landmark"] for m in row["matches"]) for row in rows)
    return {
        "protocol": "leave-one-image-out; search entire index; exclude query path and byte-identical images",
        "query_landmark_filter": query_landmark,
        "minimum_inliers": MIN_INLIERS,
        "minimum_inlier_ratio": MIN_INLIER_RATIO,
        "top_k": top_k,
        "indexed_images": len(index),
        "eligible_queries": n,
        "excluded_queries_no_distinct_positive": excluded,
        "queries_with_results": returned,
        "queries_without_results": n - returned,
        "top1_correct": top1,
        "top1_false_positives": returned - top1,
        "topk_hit_count": topk,
        "returned_candidates": candidates,
        "false_positive_candidates": false_candidates,
        "queries_with_any_false_positive": false_queries,
        "candidate_precision_percent": 100 * (candidates - false_candidates) / candidates if candidates else None,
        "top1_accuracy_percent": 100 * top1 / n if n else None,
        "topk_hit_rate_percent": 100 * topk / n if n else None,
        "coverage_percent": 100 * returned / n if n else None,
        "top1_accuracy_when_returned_percent": 100 * top1 / returned if returned else None,
        "mean_query_seconds": sum(row["latency_seconds"] for row in rows) / n if n else None,
        "queries": rows,
    }
