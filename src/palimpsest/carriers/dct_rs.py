"""Baseline (b): deterministic 512x512 YCbCr 8x8 DCT + RS carrier."""

from __future__ import annotations

import time

import numpy as np
from scipy.fft import dctn, idctn

from palimpsest.carriers.base import (
    derive_bit_signs,
    derive_key_seed,
    validate_frame_image,
)
from palimpsest.framing.codec import bits_to_bytes_with_confidence, bytes_to_bits
from palimpsest.framing.ecc import flag_erasures
from palimpsest.types import (
    CarrierMode,
    EmbedResult,
    ERASURE_TAU,
    ExtractResult,
    PATH_A_FRAME_BITS,
    PATH_B_FRAME_BITS,
    STAGED_PATH_A_REDUNDANCY,
    STAGED_PATH_B_REDUNDANCY,
)

_BLOCK_SIZE = 8
_COEFF_A: tuple[int, int] = (2, 3)
_COEFF_B: tuple[int, int] = (3, 2)


def _rgb_to_ycbcr(rgb: np.ndarray) -> np.ndarray:
    x = rgb.astype(np.float64)
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b + 128.0
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b + 128.0
    return np.stack([y, cb, cr], axis=-1)


def _ycbcr_to_rgb(ycbcr: np.ndarray) -> np.ndarray:
    y = ycbcr[..., 0]
    cb = ycbcr[..., 1] - 128.0
    cr = ycbcr[..., 2] - 128.0
    r = y + 1.402 * cr
    g = y - 0.344136 * cb - 0.714136 * cr
    b = y + 1.772 * cb
    return np.clip(np.rint(np.stack([r, g, b], axis=-1)), 0, 255).astype(np.uint8)


def _block_view_8x8(channel: np.ndarray) -> tuple[np.ndarray, int, int]:
    h, w = channel.shape
    if h % _BLOCK_SIZE != 0 or w % _BLOCK_SIZE != 0:
        raise ValueError(f"Channel shape ({h}, {w}) must be divisible by 8")
    bh, bw = h // _BLOCK_SIZE, w // _BLOCK_SIZE
    blocks = (
        channel.reshape(bh, _BLOCK_SIZE, bw, _BLOCK_SIZE)
        .transpose(0, 2, 1, 3)
        .reshape(bh * bw, _BLOCK_SIZE, _BLOCK_SIZE)
    )
    return blocks, bh, bw


def _unblock_8x8(blocks: np.ndarray, bh: int, bw: int) -> np.ndarray:
    return (
        blocks.reshape(bh, bw, _BLOCK_SIZE, _BLOCK_SIZE)
        .transpose(0, 2, 1, 3)
        .reshape(bh * _BLOCK_SIZE, bw * _BLOCK_SIZE)
    )


class DctRsCarrier:
    """Deterministic 512x512 YCbCr 8x8 DCT differential-pair carrier.

    Supports either full-frame allocation (``block_subset="all"``) or disjoint
    staged single-frame partitioning (``"path_a"`` = 2,304 blocks, ``"path_b"``
    = 1,792 blocks, zero cross-talk on a single 512x512 raster frame).
    """

    mode = CarrierMode.BASELINE_DCT

    def __init__(
        self,
        *,
        delta: float = 28.0,
        redundancy: int | None = None,
        coeff_a: tuple[int, int] = _COEFF_A,
        coeff_b: tuple[int, int] = _COEFF_B,
        block_subset: str = "all",
        tau: float = ERASURE_TAU,
    ) -> None:
        if delta <= 0:
            raise ValueError(f"delta must be > 0, got {delta}")
        if block_subset not in ("all", "path_a", "path_b"):
            raise ValueError(f"block_subset must be all/path_a/path_b, got {block_subset!r}")
        if redundancy is not None and redundancy < 1:
            raise ValueError(f"redundancy must be >= 1, got {redundancy}")
        self.delta = float(delta)
        self.redundancy = redundancy
        self.coeff_a = coeff_a
        self.coeff_b = coeff_b
        self.block_subset = block_subset
        self.tau = tau

    def _partition_indices(self, n_blocks: int, key: str | bytes) -> np.ndarray:
        if self.block_subset == "all":
            rng = np.random.default_rng(derive_key_seed(key, purpose="dct_rs:all"))
            return rng.permutation(n_blocks)
        # Disjoint fixed partition (deterministic across independent A/B keys!).
        # Interleaving even/odd-weighted indices via fixed seed spreads both paths
        # uniformly across the entire 512x512 spatial frame so crop_5/10 hurts both equally.
        rng_part = np.random.default_rng(0x4753_0120)
        perm = rng_part.permutation(n_blocks)
        split = PATH_A_FRAME_BITS * STAGED_PATH_A_REDUNDANCY  # 2,304
        if self.block_subset == "path_a":
            pool = perm[:split]
        else:
            pool = perm[split : split + PATH_B_FRAME_BITS * STAGED_PATH_B_REDUNDANCY]
        rng_key = np.random.default_rng(
            derive_key_seed(key, purpose=f"dct_rs:{self.block_subset}")
        )
        return rng_key.permutation(pool)

    def _resolve_redundancy(self, pool_len: int, n_bits: int) -> int:
        max_fit = pool_len // n_bits
        if max_fit < 1:
            raise ValueError(f"Need {n_bits} blocks, pool has {pool_len}")
        if self.redundancy is not None:
            if self.redundancy > max_fit:
                raise ValueError(
                    f"redundancy={self.redundancy} requires {n_bits * self.redundancy}, "
                    f"pool has {pool_len}"
                )
            return self.redundancy
        return max_fit

    def embed(
        self,
        image: np.ndarray,
        frame_bytes: bytes,
        *,
        key: str | bytes,
    ) -> EmbedResult:
        t0 = time.perf_counter()
        rgb = validate_frame_image(image)
        ycbcr = _rgb_to_ycbcr(rgb)
        blocks, bh, bw = _block_view_8x8(ycbcr[..., 0].copy())
        blocks_work = blocks.copy()

        bits = bytes_to_bits(frame_bytes)
        n_bits = len(bits)
        pool = self._partition_indices(blocks_work.shape[0], key)
        redundancy = self._resolve_redundancy(pool.size, n_bits)
        total_slots = n_bits * redundancy
        positions = pool[:total_slots]
        signs = derive_bit_signs(total_slots, key=key, purpose=f"dct_rs:{self.block_subset}")

        u1, v1 = self.coeff_a
        u2, v2 = self.coeff_b

        dct_sel = dctn(blocks_work[positions], axes=(1, 2), norm="ortho")
        bit_arr = np.repeat(np.array(bits, dtype=np.float64), redundancy)
        target_sign = np.where(bit_arr > 0.5, 1.0, -1.0) * signs

        c1 = dct_sel[:, u1, v1]
        c2 = dct_sel[:, u2, v2]
        shortfall = np.maximum(0.0, self.delta - target_sign * (c1 - c2))
        shift = 0.5 * target_sign * shortfall
        dct_sel[:, u1, v1] = c1 + shift
        dct_sel[:, u2, v2] = c2 - shift

        # Add ONLY the zero-mean luminance residual directly onto integer RGB so
        # unmodified pixels and Cb/Cr suffer zero YCbCr<->RGB round-trip bias.
        y_orig_blocks = blocks[positions]
        y_new_blocks = idctn(dct_sel, axes=(1, 2), norm="ortho")
        residual = np.zeros_like(ycbcr[..., 0])
        res_blocks = np.zeros_like(blocks)
        res_blocks[positions] = y_new_blocks - y_orig_blocks
        residual = _unblock_8x8(res_blocks, bh, bw)
        stego = np.clip(
            np.rint(rgb.astype(np.float64) + residual[..., None]), 0, 255
        ).astype(np.uint8)

        encode_ms = (time.perf_counter() - t0) * 1000.0
        return EmbedResult(
            image=stego,
            carrier=self.mode,
            bits_embedded=n_bits,
            encode_ms=encode_ms,
            extra={
                "delta": self.delta,
                "redundancy": redundancy,
                "block_subset": self.block_subset,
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
        rgb = validate_frame_image(image)
        ycbcr = _rgb_to_ycbcr(rgb)
        blocks, _bh, _bw = _block_view_8x8(ycbcr[..., 0])

        n_bits = n_bytes * 8
        pool = self._partition_indices(blocks.shape[0], key)
        redundancy = self._resolve_redundancy(pool.size, n_bits)
        total_slots = n_bits * redundancy
        positions = pool[:total_slots]
        signs = derive_bit_signs(total_slots, key=key, purpose=f"dct_rs:{self.block_subset}")

        u1, v1 = self.coeff_a
        u2, v2 = self.coeff_b

        dct_sel = dctn(blocks[positions], axes=(1, 2), norm="ortho")
        diffs = dct_sel[:, u1, v1] - dct_sel[:, u2, v2]
        soft_scores = (diffs * signs).reshape(n_bits, redundancy).mean(axis=1)

        raw_bits = [1 if float(s) >= 0.0 else 0 for s in soft_scores]
        bit_confs = [float(abs(s) / max(self.delta, 1e-12)) for s in soft_scores]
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
            extra={
                "delta": self.delta,
                "redundancy": redundancy,
                "block_subset": self.block_subset,
                "mean_soft_margin": float(np.mean(np.abs(soft_scores))),
            },
        )
