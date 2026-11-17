"""Config, manifest loading, validation and small cache helpers.

The manifest is two CSV files:

* images.csv: one row per image file in the Box folder (path relative to the
  images folder, building, source, capture date, SHA-256 of the original).
* cases.csv: one row per benchmark case. `query_type` decides which label
  columns apply, so a new query type (e.g. proximity) adds its own columns
  without restructuring anything.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import threading
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional

import yaml

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "policy_benchmark"

# Query types this benchmark scores. Adding one = add it here, add its label
# columns to cases.csv, and add a scorer in extract.py / metrics.py.
QUERY_TYPES = ("cross_view_matching", "temporal_comparison")
SPLITS = ("dev", "heldout")
BEHAVIOURS = ("answer", "abstain")

QUESTIONS = {
    "cross_view_matching": (
        "Do these two photos show the same building (possibly from a different viewpoint, distance, "
        "time of day, or year, or one inside and one outside)? Answer yes or no, then give the visual evidence."
    ),
    "temporal_comparison": "What changed between these two images?",
}


# --------------------------------------------------------------------------- config
def load_config(path: Optional[Path] = None) -> dict[str, Any]:
    cfg = yaml.safe_load((path or PKG / "config.yaml").read_text(encoding="utf-8"))
    overrides = [PKG / "config.local.yaml"]
    if os.environ.get("PB_WORKDIR"):
        overrides.append(Path(os.environ["PB_WORKDIR"]) / "config.override.yaml")
    for f in overrides:
        if f.exists():
            for k, v in (yaml.safe_load(f.read_text(encoding="utf-8")) or {}).items():
                cfg[k] = {**cfg[k], **v} if isinstance(v, dict) and isinstance(cfg.get(k), dict) else v
    if os.environ.get("MAPEVOLVE_IMAGES_DIR"):
        cfg["images_dir"] = os.environ["MAPEVOLVE_IMAGES_DIR"]
    for key in ("prepared_dir", "cache_dir", "results_dir"):
        cfg[key] = ROOT / cfg[key]
    if os.environ.get("PB_WORKDIR"):  # experiments and tests: keep caches/results out of the committed ones
        work = Path(os.environ["PB_WORKDIR"])
        cfg.update(cache_dir=work / "cache", results_dir=work / "results", prepared_dir=work / "prepared")
    for key in ("cases", "images"):
        cfg["manifest"][key] = ROOT / cfg["manifest"][key]
    return cfg


def images_dir(cfg: dict[str, Any]) -> Path:
    raw = cfg.get("images_dir")
    if not raw:
        raise SystemExit(
            "No image folder configured. Set MAPEVOLVE_IMAGES_DIR to your local copy of the Box "
            "'MapEvolve_Images' folder, or put `images_dir: /path/to/MapEvolve_Images` in "
            "policy_benchmark/config.local.yaml.")
    path = Path(raw).expanduser()
    if not path.is_dir():
        raise SystemExit(f"Image folder not found: {path}")
    return path


# --------------------------------------------------------------------------- manifest
@dataclass
class ImageRow:
    path: str
    building_id: str
    source: str
    capture_date: str
    sha256: str
    provenance: str = ""
    view: str = ""
    notes: str = ""


@dataclass
class Case:
    case_id: str
    query_type: str
    split: str
    images: list[str]
    question: str
    expected_behavior: str          # answer | abstain
    labels: dict[str, str]          # query-type specific (same_building, changed, true_change, ...)
    difficulty: str = ""
    in_metrics: bool = True         # False: shown as an example only (e.g. unknown provenance)
    buildings: list[str] = field(default_factory=list)
    meta: dict[str, str] = field(default_factory=dict)

    @property
    def same_building(self) -> Optional[bool]:
        v = self.labels.get("same_building", "")
        return {"yes": True, "no": False}.get(v)

    @property
    def changed(self) -> Optional[bool]:
        v = self.labels.get("changed", "")
        return {"yes": True, "no": False}.get(v)


CASE_CORE = ["case_id", "query_type", "split", "img_a", "img_b", "question", "expected_behavior",
             "difficulty", "in_metrics", "buildings"]
LABEL_COLUMNS = {
    "cross_view_matching": ["same_building", "hard_negative"],
    "temporal_comparison": ["same_building", "changed", "true_change"],
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def write_csv(path: Path, rows: list[dict[str, Any]], columns: Optional[list[str]] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = columns or list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def load_images(cfg: dict[str, Any]) -> dict[str, ImageRow]:
    out = {}
    for r in read_csv(cfg["manifest"]["images"]):
        out[r["path"]] = ImageRow(**{k: r.get(k, "") for k in ImageRow.__dataclass_fields__})
    return out


def load_cases(cfg: dict[str, Any], include_examples: bool = True) -> list[Case]:
    cases = []
    for r in read_csv(cfg["manifest"]["cases"]):
        qt = r["query_type"]
        labels = {k: r.get(k, "") for k in LABEL_COLUMNS.get(qt, [])}
        meta = {k: v for k, v in r.items() if k not in CASE_CORE and k not in labels}
        c = Case(case_id=r["case_id"], query_type=qt, split=r["split"],
                 images=[p for p in (r["img_a"], r["img_b"]) if p], question=r["question"],
                 expected_behavior=r["expected_behavior"], labels=labels, difficulty=r.get("difficulty", ""),
                 in_metrics=r.get("in_metrics", "true").lower() == "true",
                 buildings=[b for b in r.get("buildings", "").split("|") if b], meta=meta)
        if include_examples or c.in_metrics:
            cases.append(c)
    return cases


def validate(cases: list[Case], images: dict[str, ImageRow], img_dir: Optional[Path] = None,
             check_hashes: bool = False) -> list[str]:
    """Problems with the manifest (empty list = valid)."""
    errs: list[str] = []
    seen = set()
    split_of_building: dict[str, set[str]] = defaultdict(set)
    split_of_image: dict[str, set[str]] = defaultdict(set)
    for c in cases:
        w = f"{c.case_id}:"
        if c.case_id in seen:
            errs.append(f"{w} duplicate case_id")
        seen.add(c.case_id)
        if c.query_type not in QUERY_TYPES:
            errs.append(f"{w} unknown query_type {c.query_type!r}")
        if c.split not in SPLITS:
            errs.append(f"{w} split must be one of {SPLITS}")
        if c.expected_behavior not in BEHAVIOURS:
            errs.append(f"{w} expected_behavior must be one of {BEHAVIOURS}")
        if len(c.images) != 2:
            errs.append(f"{w} needs exactly two images")
        if c.labels.get("same_building") not in ("yes", "no"):
            errs.append(f"{w} same_building must be yes/no")
        if c.query_type == "temporal_comparison" and c.expected_behavior == "answer" and c.same_building:
            if c.labels.get("changed") not in ("yes", "no"):
                errs.append(f"{w} answerable same-building time comparison needs changed=yes/no")
            if c.labels.get("changed") == "yes" and not c.labels.get("true_change"):
                errs.append(f"{w} changed=yes needs a true_change description")
        for p in c.images:
            if p not in images:
                errs.append(f"{w} image {p!r} is not in images.csv")
            else:
                split_of_image[p].add(c.split)
                if img_dir is not None:
                    f = img_dir / p
                    if not f.is_file():
                        errs.append(f"{w} missing file {f}")
        for b in c.buildings:
            split_of_building[b].add(c.split)
    errs += [f"building {b} appears in splits {sorted(s)}" for b, s in split_of_building.items() if len(s) > 1]
    errs += [f"image {p} appears in splits {sorted(s)}" for p, s in split_of_image.items() if len(s) > 1]
    if check_hashes and img_dir is not None:
        used = {p for c in cases for p in c.images}
        for p in sorted(used):
            f = img_dir / p
            if f.is_file() and p in images and sha256_file(f) != images[p].sha256:
                errs.append(f"image {p}: file differs from the SHA-256 in images.csv (re-encoded or replaced?)")
    return errs


# --------------------------------------------------------------------------- hashing + caches
def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stable_hash(*parts: Any) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(json.dumps(p, sort_keys=True, default=str).encode())
        h.update(b"\x1f")
    return h.hexdigest()[:24]


class JsonlCache:
    """Append-only JSONL keyed by `key`; the last row for a key wins."""

    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()
        self.rows: dict[str, dict[str, Any]] = {}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    self.rows[row["key"]] = row

    def get(self, key: str) -> Optional[dict[str, Any]]:
        return self.rows.get(key)

    def put(self, row: dict[str, Any]) -> None:
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.rows[row["key"]] = row
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, default=str) + "\n")


def filter_cases(cases: Iterable[Case], split: str = "all", query_type: str = "all",
                 ids: Optional[list[str]] = None) -> list[Case]:
    return [c for c in cases if (split == "all" or c.split == split)
            and (query_type == "all" or c.query_type == query_type)
            and (not ids or c.case_id in ids)]
