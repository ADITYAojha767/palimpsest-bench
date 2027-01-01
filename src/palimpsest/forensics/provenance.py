"""Offline content-bound manifest attestation and transport-vs-edit taxonomy.

NOTE: Attestations produced here are explicitly tagged
``"scope": "outside-corpus-crypto-framing"`` and are distinct from frame-level
Reed-Solomon ECC and IEEE CRC-32 recovery.
"""

from __future__ import annotations

import hashlib
import hmac
import json
from typing import Any

import numpy as np

from palimpsest.types import PALIMPSEST_VERSION

# Canonical 4-class forensic outcome taxonomy.
OUTCOME_BENIGN_TRANSCODE = "benign_transcode"
OUTCOME_GEOMETRIC_DESYNC = "geometric_desync"
OUTCOME_SEMANTIC_OR_LOCAL_EDIT = "semantic_or_local_edit"
OUTCOME_RESYNTHESIS_OR_TRANSPLANT = "resynthesis_or_transplant"

OUTCOME_TAXONOMY: frozenset[str] = frozenset(
    {
        OUTCOME_BENIGN_TRANSCODE,
        OUTCOME_GEOMETRIC_DESYNC,
        OUTCOME_SEMANTIC_OR_LOCAL_EDIT,
        OUTCOME_RESYNTHESIS_OR_TRANSPLANT,
    }
)


def _to_rgb_float(img: np.ndarray) -> np.ndarray:
    arr = np.asarray(img, dtype=np.float64)
    if arr.ndim == 2:
        return np.stack([arr, arr, arr], axis=-1)
    if arr.shape[2] == 4:
        return arr[..., :3]
    return arr


def _coarse_grid_luma(img: np.ndarray, grid: int = 8) -> np.ndarray:
    """Compute a deterministic ``grid x grid`` average luminance descriptor in [0, 1]."""
    rgb = _to_rgb_float(img)
    luma = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    h, w = luma.shape
    bh = max(h // grid, 1)
    bw = max(w // grid, 1)
    cropped = luma[: bh * grid, : bw * grid]
    pooled = cropped.reshape(grid, bh, grid, bw).mean(axis=(1, 3)) / 255.0
    return pooled


def compute_carrier_fingerprint(image: np.ndarray) -> dict[str, Any]:
    """Extract deterministic content-binding features from a raster carrier frame."""
    rgb_f = _to_rgb_float(image)
    rgb_u8 = np.clip(np.rint(rgb_f), 0, 255).astype(np.uint8)
    grid = _coarse_grid_luma(rgb_u8, grid=8)
    # Quantize to 4-bit buckets so benign JPEG/WebP transcodes stay stable.
    q_grid = np.clip(np.rint(grid * 15.0), 0, 15).astype(np.uint8)
    hists: list[list[float]] = []
    for c in range(3):
        hist, _ = np.histogram(rgb_u8[..., c], bins=16, range=(0, 256), density=False)
        hists.append([round(float(v) / rgb_u8[..., c].size, 5) for v in hist])

    feature_payload = {
        "shape": [int(rgb_u8.shape[0]), int(rgb_u8.shape[1]), 3],
        "grid_8x8_q4": q_grid.flatten().tolist(),
        "hist_16": hists,
    }
    feature_digest = hashlib.sha256(
        json.dumps(feature_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return {
        "shape": feature_payload["shape"],
        "raw_sha256": hashlib.sha256(rgb_u8.tobytes()).hexdigest(),
        "grid_8x8_mean": [round(float(v), 5) for v in grid.flatten().tolist()],
        "feature_digest": feature_digest,
    }


def _canonical_attest_body(
    manifest_sha256: str,
    payload_sha256: str | None,
    feature_digest: str,
    state: str,
    metadata: dict[str, Any] | None,
) -> bytes:
    body = {
        "scope": "outside-corpus-crypto-framing",
        "version": PALIMPSEST_VERSION,
        "manifest_sha256": manifest_sha256,
        "payload_sha256": payload_sha256,
        "carrier_feature_digest": feature_digest,
        "state": state,
        "metadata": metadata or {},
    }
    return json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")


def attest_manifest(
    manifest_bytes: bytes,
    image: np.ndarray,
    key: bytes | str,
    *,
    bulk_payload: bytes | None = None,
    state: str = "A_AND_B",
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create an offline content-bound HMAC-SHA256 attestation envelope.

    Binds manifest digest, optional bulk payload digest, decoder state, and
    coarse carrier feature summary to detect manifest transplants.
    """
    key_b = key.encode("utf-8") if isinstance(key, str) else bytes(key)
    manifest_sha = hashlib.sha256(bytes(manifest_bytes)).hexdigest()
    payload_sha = (
        hashlib.sha256(bytes(bulk_payload)).hexdigest() if bulk_payload is not None else None
    )
    fp = compute_carrier_fingerprint(image)
    canonical = _canonical_attest_body(
        manifest_sha, payload_sha, fp["feature_digest"], state, metadata
    )
    sig_hex = hmac.new(key_b, canonical, hashlib.sha256).hexdigest()
    return {
        "scheme": "HMAC-SHA256-CONTENT-BOUND",
        "scope": "outside-corpus-crypto-framing",
        "version": PALIMPSEST_VERSION,
        "manifest_sha256": manifest_sha,
        "payload_sha256": payload_sha,
        "state": state,
        "metadata": metadata or {},
        "carrier_fingerprint": {
            "shape": fp["shape"],
            "raw_sha256": fp["raw_sha256"],
            "grid_8x8_mean": fp["grid_8x8_mean"],
            "feature_digest": fp["feature_digest"],
        },
        "signature_hex": sig_hex,
    }


def verify_attestation(
    attestation: dict[str, Any],
    manifest_bytes: bytes,
    image: np.ndarray,
    key: bytes | str,
    *,
    bulk_payload: bytes | None = None,
    state: str | None = None,
    max_grid_l1: float = 0.005,
    max_grid_linf: float = 0.015,
) -> dict[str, Any]:
    """Verify an offline content-bound attestation and reject carrier transplants."""
    key_b = key.encode("utf-8") if isinstance(key, str) else bytes(key)
    att_state = str(attestation.get("state", ""))
    att_meta = attestation.get("metadata") or {}
    att_fp = attestation.get("carrier_fingerprint") or {}
    att_feat_digest = str(att_fp.get("feature_digest", ""))

    # 1. Verify cryptographic signature over the attested body itself.
    canonical = _canonical_attest_body(
        str(attestation.get("manifest_sha256", "")),
        attestation.get("payload_sha256"),
        att_feat_digest,
        att_state,
        att_meta,
    )
    expected_sig = hmac.new(key_b, canonical, hashlib.sha256).hexdigest()
    sig_ok = (
        attestation.get("scheme") == "HMAC-SHA256-CONTENT-BOUND"
        and hmac.compare_digest(str(attestation.get("signature_hex", "")), expected_sig)
    )

    # 2. Verify manifest, optional payload, and optional state binding.
    actual_msha = hashlib.sha256(bytes(manifest_bytes)).hexdigest()
    manifest_ok = hmac.compare_digest(actual_msha, str(attestation.get("manifest_sha256", "")))

    if bulk_payload is not None and attestation.get("payload_sha256") is not None:
        actual_psha = hashlib.sha256(bytes(bulk_payload)).hexdigest()
        payload_ok = hmac.compare_digest(actual_psha, str(attestation["payload_sha256"]))
    else:
        payload_ok = True

    state_ok = True if state is None else (state == att_state)

    # 3. Verify carrier content binding (tolerant to benign JPEG/WebP, rejects transplants).
    cur_fp = compute_carrier_fingerprint(image)
    ref_grid = np.asarray(att_fp.get("grid_8x8_mean", []), dtype=np.float64)
    cur_grid = np.asarray(cur_fp["grid_8x8_mean"], dtype=np.float64)
    if ref_grid.size == cur_grid.size and cur_grid.size > 0:
        grid_diff = np.abs(cur_grid - ref_grid)
        grid_l1 = float(np.mean(grid_diff))
        grid_linf = float(np.max(grid_diff))
    else:
        grid_l1 = 1.0
        grid_linf = 1.0

    carrier_ok = (grid_l1 <= max_grid_l1) and (grid_linf <= max_grid_linf)
    all_ok = sig_ok and manifest_ok and payload_ok and state_ok and carrier_ok

    if all_ok:
        classification = OUTCOME_BENIGN_TRANSCODE
        reason = "ok"
    elif not sig_ok or not manifest_ok or not payload_ok or not carrier_ok:
        classification = OUTCOME_RESYNTHESIS_OR_TRANSPLANT
        parts = []
        if not sig_ok:
            parts.append("invalid_signature")
        if not manifest_ok:
            parts.append("manifest_digest_mismatch")
        if not payload_ok:
            parts.append("payload_digest_mismatch")
        if not carrier_ok:
            parts.append(
                f"carrier_transplant_detected(l1={grid_l1:.4f}, linf={grid_linf:.4f})"
            )
        reason = "; ".join(parts)
    else:
        classification = OUTCOME_SEMANTIC_OR_LOCAL_EDIT
        reason = f"state_mismatch({state}!={att_state})"

    return {
        "ok": all_ok,
        "scope": "outside-corpus-crypto-framing",
        "signature_valid": sig_ok,
        "manifest_hash_ok": manifest_ok,
        "payload_hash_ok": payload_ok,
        "state_ok": state_ok,
        "carrier_bound_ok": carrier_ok,
        "carrier_grid_l1": round(grid_l1, 6),
        "carrier_grid_linf": round(grid_linf, 6),
        "classification": classification,
        "reason": reason,
    }


def classify_outcome(
    *,
    attack_name: str = "",
    grid_desync: bool = False,
    attestation_result: dict[str, Any] | None = None,
    original: np.ndarray | None = None,
    attacked: np.ndarray | None = None,
) -> str:
    """Classify transport vs. edit outcome into the 4 canonical forensic labels."""
    if attestation_result is not None and not attestation_result.get("ok", True):
        return OUTCOME_RESYNTHESIS_OR_TRANSPLANT

    low = attack_name.lower()
    if "transplant" in low or "resynth" in low or "wrong_key" in low:
        return OUTCOME_RESYNTHESIS_OR_TRANSPLANT
    if grid_desync or "crop_resize" in low:
        return OUTCOME_GEOMETRIC_DESYNC
    if "local_edit" in low or "patch" in low or "inpaint" in low or "semantic" in low:
        return OUTCOME_SEMANTIC_OR_LOCAL_EDIT

    # Signal-based localized-edit check when both images are supplied.
    if original is not None and attacked is not None:
        diff = np.abs(_to_rgb_float(original) - _to_rgb_float(attacked))
        max_abs = float(np.max(diff))
        high_frac = float(np.mean(np.max(diff, axis=-1) > 40.0))
        # Localized patch edit creates high max delta across a bounded region (>1% and <40%).
        if max_abs > 40.0 and 0.01 <= high_frac <= 0.40 and "crop" not in low:
            return OUTCOME_SEMANTIC_OR_LOCAL_EDIT

    return OUTCOME_BENIGN_TRANSCODE


__all__ = [
    "OUTCOME_BENIGN_TRANSCODE",
    "OUTCOME_GEOMETRIC_DESYNC",
    "OUTCOME_RESYNTHESIS_OR_TRANSPLANT",
    "OUTCOME_SEMANTIC_OR_LOCAL_EDIT",
    "OUTCOME_TAXONOMY",
    "attest_manifest",
    "classify_outcome",
    "compute_carrier_fingerprint",
    "verify_attestation",
]
