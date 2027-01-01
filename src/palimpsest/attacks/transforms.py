"""JPEG, WebP, crop, resize, lossless PNG/TIFF round-trip attacks."""

from __future__ import annotations

import io
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
from PIL import Image

from palimpsest.types import FRAME_HEIGHT, FRAME_WIDTH


def _to_pil(image: np.ndarray) -> Image.Image:
    arr = np.clip(image, 0, 255).astype(np.uint8)
    mode = "RGBA" if (arr.ndim == 3 and arr.shape[2] == 4) else "RGB"
    return Image.fromarray(arr, mode=mode)


def _from_pil(img: Image.Image, *, preserve_alpha: bool) -> np.ndarray:
    target_mode = "RGBA" if preserve_alpha else "RGB"
    arr = np.asarray(img.convert(target_mode), dtype=np.uint8)
    expected_c = 4 if preserve_alpha else 3
    if arr.shape != (FRAME_HEIGHT, FRAME_WIDTH, expected_c):
        raise ValueError(
            f"Expected {(FRAME_HEIGHT, FRAME_WIDTH, expected_c)}, got {arr.shape}"
        )
    return np.ascontiguousarray(arr)


def attack_png_lossless(image: np.ndarray) -> np.ndarray:
    has_alpha = image.ndim == 3 and image.shape[2] == 4
    buf = io.BytesIO()
    _to_pil(image).save(buf, format="PNG")
    buf.seek(0)
    with Image.open(buf) as im:
        return _from_pil(im, preserve_alpha=has_alpha)


def attack_tiff_lossless(image: np.ndarray) -> np.ndarray:
    has_alpha = image.ndim == 3 and image.shape[2] == 4
    buf = io.BytesIO()
    _to_pil(image).save(buf, format="TIFF", compression="tiff_deflate")
    buf.seek(0)
    with Image.open(buf) as im:
        return _from_pil(im, preserve_alpha=has_alpha)


def attack_jpeg(image: np.ndarray, quality: int) -> np.ndarray:
    # JPEG discards alpha; always output RGB.
    buf = io.BytesIO()
    _to_pil(image).convert("RGB").save(
        buf, format="JPEG", quality=int(quality), subsampling=0
    )
    buf.seek(0)
    with Image.open(buf) as im:
        return _from_pil(im, preserve_alpha=False)


def attack_webp(image: np.ndarray, quality: int = 85) -> np.ndarray:
    has_alpha = image.ndim == 3 and image.shape[2] == 4
    buf = io.BytesIO()
    _to_pil(image).save(buf, format="WEBP", quality=int(quality))
    buf.seek(0)
    with Image.open(buf) as im:
        return _from_pil(im, preserve_alpha=has_alpha)


def attack_crop_pad(image: np.ndarray, fraction: float) -> np.ndarray:
    if not (0.0 <= fraction < 1.0):
        raise ValueError(f"fraction must be in [0, 1), got {fraction}")
    arr = np.asarray(image, dtype=np.uint8)
    h, w = arr.shape[:2]
    dy = int(round(h * fraction / 2.0))
    dx = int(round(w * fraction / 2.0))
    out = np.zeros_like(arr)
    out[dy : h - dy, dx : w - dx] = arr[dy : h - dy, dx : w - dx]
    return out


def attack_crop_resize(image: np.ndarray, fraction: float) -> np.ndarray:
    if not (0.0 <= fraction < 1.0):
        raise ValueError(f"fraction must be in [0, 1), got {fraction}")
    has_alpha = image.ndim == 3 and image.shape[2] == 4
    pil = _to_pil(image)
    w, h = pil.size
    dx = int(round(w * fraction / 2.0))
    dy = int(round(h * fraction / 2.0))
    cropped = pil.crop((dx, dy, w - dx, h - dy))
    resized = cropped.resize((FRAME_WIDTH, FRAME_HEIGHT), resample=Image.Resampling.BICUBIC)
    return _from_pil(resized, preserve_alpha=has_alpha)


def attack_resize_roundtrip(image: np.ndarray, intermediate: int = 256) -> np.ndarray:
    has_alpha = image.ndim == 3 and image.shape[2] == 4
    pil = _to_pil(image)
    down = pil.resize((intermediate, intermediate), resample=Image.Resampling.BICUBIC)
    up = down.resize((FRAME_WIDTH, FRAME_HEIGHT), resample=Image.Resampling.BICUBIC)
    return _from_pil(up, preserve_alpha=has_alpha)


ATTACK_REGISTRY: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "none": attack_png_lossless,
    "tiff_lossless": attack_tiff_lossless,
    "jpeg_q95": lambda img: attack_jpeg(img, 95),
    "jpeg_q85": lambda img: attack_jpeg(img, 85),
    "jpeg_q75": lambda img: attack_jpeg(img, 75),
    "jpeg_q60": lambda img: attack_jpeg(img, 60),
    "webp_q85": lambda img: attack_webp(img, 85),
    "crop_5": lambda img: attack_crop_pad(img, 0.05),
    "crop_10": lambda img: attack_crop_pad(img, 0.10),
    "crop_resize_5": lambda img: attack_crop_resize(img, 0.05),
    "crop_resize_10": lambda img: attack_crop_resize(img, 0.10),
    "resize_256_512": lambda img: attack_resize_roundtrip(img, 256),
}


def apply_attack(image: np.ndarray, name: str) -> np.ndarray:
    try:
        fn = ATTACK_REGISTRY[name]
    except KeyError as exc:
        valid = ", ".join(sorted(ATTACK_REGISTRY))
        raise ValueError(f"Unknown attack '{name}'. Valid: {valid}") from exc
    return fn(image)


def load_attack_names(matrix_path: Path | str) -> list[str]:
    """Load ordered attack names from ``configs/distortion_matrix.json``."""
    data = json.loads(Path(matrix_path).read_text(encoding="utf-8"))
    return [str(entry["name"]) for entry in data.get("attacks", [])]
