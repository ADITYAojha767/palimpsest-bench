"""Abstract CarrierAdapter Protocol and shared key/image validation helpers."""

from __future__ import annotations

import hashlib
from typing import Protocol, runtime_checkable

import numpy as np

from palimpsest.types import CarrierMode, EmbedResult, ExtractResult, FRAME_HEIGHT, FRAME_WIDTH


def derive_key_seed(key: str | bytes, purpose: str = "palimpsest") -> int:
    """Derive a deterministic 64-bit seed from ``key`` and ``purpose``."""
    key_bytes = key.encode("utf-8") if isinstance(key, str) else bytes(key)
    digest = hashlib.sha256(purpose.encode("utf-8") + b"\x00" + key_bytes).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False)


def derive_bit_signs(n_slots: int, key: str | bytes, purpose: str) -> np.ndarray:
    """Return deterministic ``+1.0`` / ``-1.0`` whitening signs."""
    rng = np.random.default_rng(derive_key_seed(key, purpose=f"{purpose}:signs"))
    return np.where(rng.integers(0, 2, size=n_slots) == 0, 1.0, -1.0)


def validate_frame_image(image: np.ndarray) -> np.ndarray:
    """Validate and return a contiguous ``(512, 512, 3)`` uint8 RGB copy."""
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[..., :3]
    if arr.ndim != 3 or arr.shape != (FRAME_HEIGHT, FRAME_WIDTH, 3):
        raise ValueError(
            f"Expected 512x512 RGB/RGBA frame, got shape {arr.shape}"
        )
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr.copy())


def validate_frame_rgba(image: np.ndarray) -> np.ndarray:
    """Validate and return a contiguous ``(512, 512, 4)`` uint8 RGBA copy."""
    arr = np.asarray(image)
    if arr.ndim == 2:
        rgb = np.stack([arr, arr, arr], axis=-1)
        alpha = np.full((FRAME_HEIGHT, FRAME_WIDTH, 1), 255, dtype=np.uint8)
        arr = np.concatenate([rgb, alpha], axis=-1)
    elif arr.ndim == 3 and arr.shape[2] == 3:
        alpha = np.full((arr.shape[0], arr.shape[1], 1), 255, dtype=np.uint8)
        arr = np.concatenate([arr, alpha], axis=-1)
    if arr.ndim != 3 or arr.shape != (FRAME_HEIGHT, FRAME_WIDTH, 4):
        raise ValueError(f"Expected 512x512 RGBA frame, got shape {arr.shape}")
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr.copy())


@runtime_checkable
class CarrierAdapter(Protocol):
    """Abstract Protocol implemented by all v1.2 carrier adapters."""

    mode: CarrierMode

    def embed(
        self,
        image: np.ndarray,
        frame_bytes: bytes,
        *,
        key: str | bytes,
    ) -> EmbedResult:
        """Embed ``frame_bytes`` into a 512x512 raster frame."""

    def extract(
        self,
        image: np.ndarray,
        n_bytes: int,
        *,
        key: str | bytes,
    ) -> ExtractResult:
        """Extract ``n_bytes`` plus per-byte confidence scores."""
