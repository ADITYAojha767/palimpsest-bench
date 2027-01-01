"""Verify%, net goodput, latency timers, PSNR/SSIM, and naive detector check."""

from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import gaussian_filter


def compute_psnr(reference: np.ndarray, test: np.ndarray) -> float:
    a = np.asarray(reference, dtype=np.float64)
    b = np.asarray(test, dtype=np.float64)
    if a.ndim == 3 and b.ndim == 3 and a.shape[2] != b.shape[2]:
        # Alpha-LSB stego compared against original RGB cover: treat cover alpha as 255.
        if a.shape[2] == 3 and b.shape[2] == 4:
            a = np.concatenate([a, np.full((*a.shape[:2], 1), 255.0)], axis=-1)
        elif a.shape[2] == 4 and b.shape[2] == 3:
            b = np.concatenate([b, np.full((*b.shape[:2], 1), 255.0)], axis=-1)
    if a.shape != b.shape:
        raise ValueError(f"PSNR shape mismatch: {a.shape} vs {b.shape}")
    mse = float(np.mean((a - b) ** 2))
    if mse == 0.0:
        return float("inf")
    return 10.0 * math.log10((255.0 ** 2) / mse)


def _ssim_2d(ref_2d: np.ndarray, test_2d: np.ndarray) -> float:
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    mu_x = gaussian_filter(ref_2d, sigma=1.5, mode="reflect")
    mu_y = gaussian_filter(test_2d, sigma=1.5, mode="reflect")
    mu_x2, mu_y2, mu_xy = mu_x * mu_x, mu_y * mu_y, mu_x * mu_y
    sx2 = gaussian_filter(ref_2d * ref_2d, sigma=1.5, mode="reflect") - mu_x2
    sy2 = gaussian_filter(test_2d * test_2d, sigma=1.5, mode="reflect") - mu_y2
    sxy = gaussian_filter(ref_2d * test_2d, sigma=1.5, mode="reflect") - mu_xy
    return float(np.mean(((2.0 * mu_xy + c1) * (2.0 * sxy + c2)) / ((mu_x2 + mu_y2 + c1) * (sx2 + sy2 + c2))))


def compute_ssim(reference: np.ndarray, test: np.ndarray) -> float:
    a = np.asarray(reference, dtype=np.float64)
    b = np.asarray(test, dtype=np.float64)
    if a.ndim == 3 and b.ndim == 3 and a.shape[2] != b.shape[2]:
        a = a[..., :3]
        b = b[..., :3]
    if a.shape != b.shape:
        raise ValueError(f"SSIM shape mismatch: {a.shape} vs {b.shape}")
    if a.ndim == 2:
        return _ssim_2d(a, b)
    return float(np.mean([_ssim_2d(a[..., c], b[..., c]) for c in range(min(a.shape[2], 3))]))


def compute_ber(expected: bytes, actual: bytes) -> float:
    if len(expected) != len(actual):
        raise ValueError(f"BER length mismatch: {len(expected)} vs {len(actual)}")
    if not expected:
        return 0.0
    xor = np.bitwise_xor(
        np.frombuffer(expected, dtype=np.uint8),
        np.frombuffer(actual, dtype=np.uint8),
    )
    return int(np.unpackbits(xor).sum()) / (len(expected) * 8)


def compute_net_goodput_bps(verified_net_bytes: int, total_decode_ms: float) -> float:
    """Return measured net payload throughput in bits/second."""
    if verified_net_bytes <= 0 or total_decode_ms <= 0:
        return 0.0
    return (verified_net_bytes * 8.0) / (total_decode_ms / 1000.0)


def naive_detector_accuracy(covers: list[np.ndarray], stegos: list[np.ndarray]) -> float:
    """Out-of-sample 2-fold pair-grouped CV accuracy (%) of a naive LSB/luminance detector.

    Trains the centroid threshold on one half of ``(cover, stego)`` pairs and scores
    strictly on the held-out half, then swaps folds so 100% of samples are evaluated
    out-of-sample without pair leakage across train/test splits.
    """
    if len(covers) < 2 or len(covers) != len(stegos):
        raise ValueError("covers and stegos must be equal-length lists with >= 2 pairs")

    def _feature(img: np.ndarray) -> float:
        # Pure spatial LSB parity mean (avoid mixing unscaled luminance mean).
        return float(np.mean(img[..., :3].astype(np.uint8) & 1))

    feats_c = [_feature(im) for im in covers]
    feats_s = [_feature(im) for im in stegos]

    split = len(covers) // 2
    folds = (
        (feats_c[:split], feats_s[:split], feats_c[split:], feats_s[split:]),
        (feats_c[split:], feats_s[split:], feats_c[:split], feats_s[:split]),
    )
    correct = 0
    total = 0
    for tr_c, tr_s, te_c, te_s in folds:
        mean_c = float(np.mean(tr_c))
        mean_s = float(np.mean(tr_s))
        if mean_c == mean_s:
            # Ties count as random chance (0.5 each).
            correct += int(0.5 * (len(te_c) + len(te_s)))
            total += len(te_c) + len(te_s)
            continue
        threshold = 0.5 * (mean_c + mean_s)
        stego_above = mean_s > mean_c
        for val in te_c:
            pred_stego = (val > threshold) if stego_above else (val < threshold)
            if not pred_stego:
                correct += 1
            total += 1
        for val in te_s:
            pred_stego = (val > threshold) if stego_above else (val < threshold)
            if pred_stego:
                correct += 1
            total += 1
    return 100.0 * correct / total
