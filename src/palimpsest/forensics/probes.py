"""Lightweight deterministic gray-box trace diagnostics (synthetic/diagnostic proxies).

NOTE: Output-level stealth metrics (including <= 55.0% naive detector accuracy)
do NOT rule out internal, white-box, or late-layer feature leakage in neural carriers.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.fft import dctn

STEALTH_CAVEAT: str = (
    "Output-level stealth (including <=55.0% naive detector accuracy) does NOT rule "
    "out internal, white-box, or late-layer feature leakage in neural carriers."
)


def _to_luma(img: np.ndarray) -> np.ndarray:
    arr = np.asarray(img, dtype=np.float64)
    if arr.ndim == 2:
        return arr
    rgb = arr[..., :3]
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def _dct_band_energies(residual_y: np.ndarray) -> dict[str, float]:
    h, w = residual_y.shape
    hb = (h // 8) * 8
    wb = (w // 8) * 8
    crop = residual_y[:hb, :wb]
    blocks = (
        crop.reshape(hb // 8, 8, wb // 8, 8)
        .transpose(0, 2, 1, 3)
        .reshape(-1, 8, 8)
    )
    coeffs = dctn(blocks, axes=(1, 2), norm="ortho") ** 2
    mean_spec = np.mean(coeffs, axis=0)

    yy, xx = np.indices((8, 8))
    manh = yy + xx
    low_e = float(np.sum(mean_spec[manh <= 3]))
    mid_e = float(np.sum(mean_spec[(manh >= 4) & (manh <= 7)]))
    high_e = float(np.sum(mean_spec[manh >= 8]))
    total = low_e + mid_e + high_e
    return {
        "low_freq_energy": round(low_e, 6),
        "mid_freq_energy": round(mid_e, 6),
        "high_freq_energy": round(high_e, 6),
        "mid_band_ratio": round(mid_e / total, 6) if total > 0.0 else 0.0,
    }


def _content_complexity(luma: np.ndarray) -> dict[str, float]:
    """Deterministic spatial complexity diagnostics for cover/probe frames."""
    gx = np.diff(luma, axis=1)
    gy = np.diff(luma, axis=0)
    grad_energy = 0.5 * (float(np.mean(np.abs(gx))) + float(np.mean(np.abs(gy))))
    edge_density = 0.5 * (
        float(np.mean(np.abs(gx) > 12.0)) + float(np.mean(np.abs(gy) > 12.0))
    )

    h, w = luma.shape
    hb = (h // 8) * 8
    wb = (w // 8) * 8
    blocks = (
        luma[:hb, :wb]
        .reshape(hb // 8, 8, wb // 8, 8)
        .transpose(0, 2, 1, 3)
        .reshape(-1, 64)
    )
    mean_block_std = float(np.mean(np.std(blocks, axis=1)))

    q = np.clip(np.rint(luma), 0, 255).astype(np.uint8)
    hist, _ = np.histogram(q, bins=256, range=(0, 256))
    probs = hist[hist > 0] / float(q.size)
    entropy_bits = float(-np.sum(probs * np.log2(probs)))

    return {
        "mean_abs_gradient": round(grad_energy, 6),
        "edge_density": round(edge_density, 6),
        "mean_block_std": round(mean_block_std, 6),
        "luma_entropy_bits": round(entropy_bits, 6),
    }


def _grid_boundary_energy_ratio(luma: np.ndarray) -> float:
    """Ratio of absolute horizontal/vertical gradients at 8-pixel borders vs interior."""
    gx = np.abs(np.diff(luma, axis=1))
    gy = np.abs(np.diff(luma, axis=0))
    bx_mask = np.zeros(gx.shape[1], dtype=bool)
    bx_mask[7::8] = True
    by_mask = np.zeros(gy.shape[0], dtype=bool)
    by_mask[7::8] = True

    border_mean = 0.5 * (
        float(np.mean(gx[:, bx_mask])) + float(np.mean(gy[by_mask, :]))
    )
    interior_mean = 0.5 * (
        float(np.mean(gx[:, ~bx_mask])) + float(np.mean(gy[~by_mask, :]))
    )
    if interior_mean == 0.0:
        return 1.0 if border_mean == 0.0 else float("inf")
    return border_mean / interior_mean


def run_probe_summary(
    reference: np.ndarray,
    probe: np.ndarray,
    *,
    model_hook_stats: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute deterministic residual, low/high-freq drift, and complexity diagnostics.

    Explicitly labeled as ``synthetic_proxy`` unless ``model_hook_stats`` from a real
    external ML checkpoint hook is provided.
    """
    ref_y = _to_luma(reference)
    prb_y = _to_luma(probe)
    if ref_y.shape != prb_y.shape:
        raise ValueError(f"Probe shape mismatch: {ref_y.shape} vs {prb_y.shape}")

    residual = prb_y - ref_y
    abs_res = np.abs(residual)
    bands = _dct_band_energies(residual)
    grid_ratio = _grid_boundary_energy_ratio(prb_y)
    complexity = _content_complexity(ref_y)

    low_e = bands["low_freq_energy"]
    high_e = bands["high_freq_energy"]
    low_to_high = (
        round(low_e / high_e, 6)
        if high_e > 0.0
        else ("inf" if low_e > 0.0 else 1.0)
    )
    drift_skew = (
        round((low_e - high_e) / (low_e + high_e), 6)
        if (low_e + high_e) > 0.0
        else 0.0
    )

    mh, mw = abs_res.shape[0] // 2, abs_res.shape[1] // 2
    quads = [
        round(float(np.mean(abs_res[:mh, :mw])), 6),
        round(float(np.mean(abs_res[:mh, mw:])), 6),
        round(float(np.mean(abs_res[mh:, :mw])), 6),
        round(float(np.mean(abs_res[mh:, mw:])), 6),
    ]

    real_hooks = model_hook_stats is not None
    return {
        "diagnostic_mode": "real_model_hooks" if real_hooks else "synthetic_proxy",
        "real_model_hooks": real_hooks,
        "stealth_caveat": STEALTH_CAVEAT,
        "residual_stats": {
            "mean": round(float(np.mean(residual)), 6),
            "std": round(float(np.std(residual)), 6),
            "l1_mean": round(float(np.mean(abs_res)), 6),
            "max_abs": round(float(np.max(abs_res)), 6),
            "zero_ratio": round(float(np.mean(residual == 0.0)), 6),
        },
        "dct_band_energy": bands,
        "low_vs_high_freq_drift": {
            "low_freq_energy": low_e,
            "high_freq_energy": high_e,
            "low_to_high_ratio": low_to_high,
            "drift_skew": drift_skew,
        },
        "content_complexity": complexity,
        "grid_boundary_energy_ratio": (
            round(float(grid_ratio), 6) if math.isfinite(grid_ratio) else "inf"
        ),
        "activation_summary_proxy": {
            "proxy_only": not real_hooks,
            "quadrant_l1": quads,
            "hook_stats": model_hook_stats,
        },
    }
