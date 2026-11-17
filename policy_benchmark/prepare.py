"""Make the copies of each image that the benchmark actually sends.

For every image used by a case:
  * apply the EXIF orientation (the router does not, so phone photos could
    otherwise reach models sideways),
  * shrink to a 2048 px long edge (the router's own limit, so models see the
    same pixels they would in production),
  * drop all metadata except the capture date (GPS must not reach any model;
    Jev reads the photo year, so the date is kept).

Copies are named by the SHA-256 of the original, so a changed file in Box gets
a new copy, and the cache keys of every response change with it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import ExifTags, Image, ImageOps

from policy_benchmark.common import images_dir, load_cases, load_config, load_images, sha256_file

MAX_EDGE = 2048
_DATE_TAGS = {k for k, v in ExifTags.TAGS.items() if v in ("DateTimeOriginal", "DateTime")}


def _date_only_exif(img: Image.Image) -> Image.Exif:
    src = img.getexif()
    out = Image.Exif()
    try:
        sub = src.get_ifd(0x8769)
    except Exception:
        sub = {}
    date = next((v for k, v in sub.items() if k in _DATE_TAGS), None) or next(
        (v for k, v in src.items() if k in _DATE_TAGS), None)
    if date:
        out[306] = date  # DateTime: image_meta reads DateTimeOriginal or DateTime
    return out


def prepare_one(src: Path, dest: Path) -> None:
    with Image.open(src) as img:
        exif = _date_only_exif(img)
        rgb = ImageOps.exif_transpose(img).convert("RGB")
        rgb.thumbnail((MAX_EDGE, MAX_EDGE))
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".tmp")
        rgb.save(tmp, format="JPEG", quality=95, exif=exif.tobytes())
        tmp.replace(dest)


def prepared_paths(cfg: dict[str, Any], check_hashes: bool = True) -> dict[str, Path]:
    """Manifest path -> prepared copy, creating any copy that is missing."""
    img_dir = images_dir(cfg)
    images = load_images(cfg)
    used = sorted({p for c in load_cases(cfg) for p in c.images})
    out: dict[str, Path] = {}
    for p in used:
        src = img_dir / p
        if not src.is_file():
            raise SystemExit(f"missing image {src}")
        digest = sha256_file(src) if check_hashes else images[p].sha256
        if check_hashes and digest != images[p].sha256:
            raise SystemExit(f"{p}: file differs from images.csv (sha256). Was it re-encoded or replaced in Box?")
        dest = cfg["prepared_dir"] / f"{digest}.jpg"
        if not dest.exists():
            prepare_one(src, dest)
        out[p] = dest
    return out


def main(argv: list[str] | None = None) -> int:
    cfg = load_config()
    paths = prepared_paths(cfg)
    print(f"{len(paths)} images ready in {cfg['prepared_dir']}")
    return 0
