"""Baseline (a): lossless PNG/ICO alpha-LSB carrier (contrast baseline only)."""

from __future__ import annotations

import io
import time

import numpy as np
from PIL import Image

from palimpsest.carriers.base import (
    derive_bit_signs,
    derive_key_seed,
    validate_frame_rgba,
)
from palimpsest.framing.codec import bits_to_bytes_with_confidence, bytes_to_bits
from palimpsest.framing.ecc import flag_erasures
from palimpsest.types import CarrierMode, EmbedResult, ERASURE_TAU, ExtractResult


def roundtrip_ico_lossless(rgba: np.ndarray) -> np.ndarray:
    """Optional lossless PNG-encoded ICO round-trip helper for alpha-LSB checks."""
    buf = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buf, format="ICO", sizes=[(256, 256)])
    buf.seek(0)
    with Image.open(buf) as im:
        return np.asarray(im.convert("RGBA"), dtype=np.uint8)


class PngLsbCarrier:
    """Lossless PNG/ICO alpha-channel LSB baseline (contrast only; fragile to JPEG/WebP)."""

    mode = CarrierMode.PNG_LSB

    def __init__(
        self,
        *,
        redundancy: int = 1,
        use_alpha: bool = True,
        tau: float = ERASURE_TAU,
    ) -> None:
        if redundancy < 1:
            raise ValueError(f"redundancy must be >= 1, got {redundancy}")
        self.redundancy = redundancy
        self.use_alpha = use_alpha
        self.tau = tau

    def _slot_buffer(self, rgba: np.ndarray) -> np.ndarray:
        return rgba[..., 3] if self.use_alpha else rgba[..., :3]

    def embed(
        self,
        image: np.ndarray,
        frame_bytes: bytes,
        *,
        key: str | bytes,
    ) -> EmbedResult:
        t0 = time.perf_counter()
        rgba = validate_frame_rgba(image)
        target = self._slot_buffer(rgba).reshape(-1)
        bits = bytes_to_bits(frame_bytes)
        n_bits = len(bits)
        total_slots = n_bits * self.redundancy
        if total_slots > target.size:
            raise ValueError(
                f"Payload requires {total_slots} LSB slots, carrier has {target.size}"
            )

        rng = np.random.default_rng(derive_key_seed(key, purpose="png_alpha_lsb:perm"))
        positions = rng.choice(target.size, size=total_slots, replace=False)
        signs = derive_bit_signs(total_slots, key=key, purpose="png_alpha_lsb")

        for b_idx, bit in enumerate(bits):
            for r in range(self.redundancy):
                s_idx = b_idx * self.redundancy + r
                mask_bit = 0 if signs[s_idx] > 0 else 1
                pos = positions[s_idx]
                target[pos] = (target[pos] & 0xFE) | (bit ^ mask_bit)

        encode_ms = (time.perf_counter() - t0) * 1000.0
        # Return RGB if caller supplied RGB and alpha wasn't modified; keep RGBA for alpha-LSB.
        out_img = rgba if self.use_alpha else rgba[..., :3].copy()
        return EmbedResult(
            image=out_img,
            carrier=self.mode,
            bits_embedded=n_bits,
            encode_ms=encode_ms,
            extra={
                "use_alpha": self.use_alpha,
                "redundancy": self.redundancy,
                "slots_used": total_slots,
            },
        )

    def extract(
        self,
        image: np.ndarray,
        n_bytes: int,
        *,
        key: str | bytes,
    ) -> ExtractResult:
        t0 = time.perf_counter()
        rgba = validate_frame_rgba(image)
        target = self._slot_buffer(rgba).reshape(-1)
        n_bits = n_bytes * 8
        total_slots = n_bits * self.redundancy
        if total_slots > target.size:
            raise ValueError(
                f"Extraction requires {total_slots} LSB slots, carrier has {target.size}"
            )

        rng = np.random.default_rng(derive_key_seed(key, purpose="png_alpha_lsb:perm"))
        positions = rng.choice(target.size, size=total_slots, replace=False)
        signs = derive_bit_signs(total_slots, key=key, purpose="png_alpha_lsb")

        raw_bits: list[int] = []
        bit_confs: list[float] = []
        for b_idx in range(n_bits):
            acc = 0.0
            for r in range(self.redundancy):
                s_idx = b_idx * self.redundancy + r
                raw_b = int(target[positions[s_idx]] & 1)
                mask_bit = 0 if signs[s_idx] > 0 else 1
                acc += 1.0 if (raw_b ^ mask_bit) == 1 else -1.0
            mean_vote = acc / self.redundancy
            raw_bits.append(1 if mean_vote >= 0.0 else 0)
            bit_confs.append(abs(mean_vote))

        raw_bytes, byte_confs = bits_to_bytes_with_confidence(raw_bits, bit_confs)
        erasures = flag_erasures(byte_confs, tau=self.tau)
        decode_ms = (time.perf_counter() - t0) * 1000.0
        return ExtractResult(
            raw_bytes=raw_bytes,
            confidences=byte_confs,
            erasure_positions=erasures,
            decode_ms=decode_ms,
            carrier=self.mode,
            raw_bits=raw_bits,
            bit_confidences=bit_confs,
            extra={"use_alpha": self.use_alpha, "redundancy": self.redundancy},
        )
