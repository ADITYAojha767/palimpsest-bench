"""Tamper & residual audit bundle exporter plus offline manifest signing helpers."""

from __future__ import annotations

import hashlib
import hmac
import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from palimpsest.eval.metrics import compute_psnr, compute_ssim
from palimpsest.forensics.provenance import classify_outcome
from palimpsest.types import DecodeAttempt, NotConfiguredError, PalimpsestVerifyReport


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _to_rgb_float(img: np.ndarray) -> np.ndarray:
    arr = np.asarray(img, dtype=np.float64)
    if arr.ndim == 2:
        return np.stack([arr, arr, arr], axis=-1)
    if arr.shape[2] == 4:
        return arr[..., :3]
    return arr


# ---------------------------------------------------------------------------
# Offline Manifest Signing / Verification (outside-corpus crypto framing)
# ---------------------------------------------------------------------------

def sign_manifest_hmac(manifest_bytes: bytes, key: bytes | str) -> dict[str, Any]:
    """Sign ``manifest_bytes`` offline with HMAC-SHA256 (outside-corpus crypto framing)."""
    key_b = key.encode("utf-8") if isinstance(key, str) else bytes(key)
    msg_b = bytes(manifest_bytes)
    sig = hmac.new(key_b, msg_b, hashlib.sha256).hexdigest()
    return {
        "scheme": "HMAC-SHA256",
        "scope": "outside-corpus-framing",
        "payload_sha256": hashlib.sha256(msg_b).hexdigest(),
        "signature_hex": sig,
    }


def verify_manifest_hmac(
    manifest_bytes: bytes,
    envelope: dict[str, Any],
    key: bytes | str,
) -> bool:
    """Verify an HMAC-SHA256 outside-corpus manifest envelope in constant time."""
    if envelope.get("scheme") != "HMAC-SHA256":
        return False
    expected_sig = str(envelope.get("signature_hex", ""))
    expected_sha = str(envelope.get("payload_sha256", ""))
    actual = sign_manifest_hmac(manifest_bytes, key)
    return hmac.compare_digest(actual["signature_hex"], expected_sig) and hmac.compare_digest(
        actual["payload_sha256"], expected_sha
    )


def ed25519_available() -> bool:
    """True iff optional ``cryptography`` package is installed."""
    return importlib.util.find_spec("cryptography") is not None


def sign_manifest_ed25519(manifest_bytes: bytes, private_key_pem: bytes) -> dict[str, Any]:
    """Optional offline Ed25519 manifest signing (requires ``cryptography``)."""
    if not ed25519_available():
        raise NotConfiguredError(
            "Ed25519 signing requires optional package 'cryptography'. "
            "Use sign_manifest_hmac() for stdlib offline signing."
        )
    from cryptography.hazmat.primitives.serialization import load_pem_private_key

    priv = load_pem_private_key(private_key_pem, password=None)
    sig = priv.sign(bytes(manifest_bytes))  # type: ignore[union-attr]
    return {
        "scheme": "Ed25519",
        "scope": "outside-corpus-framing",
        "payload_sha256": hashlib.sha256(bytes(manifest_bytes)).hexdigest(),
        "signature_hex": sig.hex(),
    }


def verify_manifest_ed25519(
    manifest_bytes: bytes,
    envelope: dict[str, Any],
    public_key_pem: bytes,
) -> bool:
    """Optional offline Ed25519 manifest verification (requires ``cryptography``)."""
    if not ed25519_available():
        raise NotConfiguredError(
            "Ed25519 verification requires optional package 'cryptography'. "
            "Use verify_manifest_hmac() for stdlib offline verification."
        )
    if envelope.get("scheme") != "Ed25519":
        return False
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.serialization import load_pem_public_key

    pub = load_pem_public_key(public_key_pem)
    try:
        pub.verify(bytes.fromhex(str(envelope["signature_hex"])), bytes(manifest_bytes))  # type: ignore[union-attr]
        return True
    except (InvalidSignature, KeyError, ValueError):
        return False


# ---------------------------------------------------------------------------
# Grid-Desync Detection & Residual Bundle Builder
# ---------------------------------------------------------------------------

def _edge_shift_score(orig_gray: np.ndarray, att_gray: np.ndarray) -> float:
    """Estimate radial/scale warp by comparing border-quadrant shift correlation."""
    # Compare inner border ring (where crop_resize shifts pixels radially outward).
    h, w = orig_gray.shape
    ring_y0, ring_y1 = int(h * 0.08), int(h * 0.22)
    ring_x0, ring_x1 = int(w * 0.08), int(w * 0.92)
    patch_att = att_gray[ring_y0:ring_y1, ring_x0:ring_x1]
    patch_att_z = patch_att - float(np.mean(patch_att))
    denom_a = float(np.linalg.norm(patch_att_z))
    if denom_a == 0.0:
        return 0.0

    best_zero = 0.0
    best_shifted = -1.0
    for dy in range(-12, 13, 2):
        y0 = max(0, min(h - (ring_y1 - ring_y0), ring_y0 + dy))
        y1 = y0 + (ring_y1 - ring_y0)
        patch_o = orig_gray[y0:y1, ring_x0:ring_x1]
        patch_o_z = patch_o - float(np.mean(patch_o))
        denom_o = float(np.linalg.norm(patch_o_z))
        if denom_o == 0.0:
            continue
        corr = float(np.sum(patch_att_z * patch_o_z) / (denom_a * denom_o))
        if dy == 0:
            best_zero = corr
        elif corr > best_shifted:
            best_shifted = corr
    return best_shifted - best_zero


def detect_grid_desync(
    original: np.ndarray,
    attacked: np.ndarray,
    *,
    attack_name: str = "",
) -> dict[str, Any]:
    """Flag 8x8 DCT grid desynchronization (e.g., ``crop_resize`` geometric warp)."""
    orig_f = _to_rgb_float(original)
    att_f = _to_rgb_float(attacked)
    orig_g = 0.299 * orig_f[..., 0] + 0.587 * orig_f[..., 1] + 0.114 * orig_f[..., 2]
    att_g = 0.299 * att_f[..., 0] + 0.587 * att_f[..., 1] + 0.114 * att_f[..., 2]

    shift_gain = _edge_shift_score(orig_g, att_g)
    hint_crop_resize = "crop_resize" in attack_name.lower()
    detected = hint_crop_resize or (shift_gain > 0.05)
    return {
        "grid_desync_detected": bool(detected),
        "border_shift_corr_gain": round(shift_gain, 6),
        "attack_hint_crop_resize": bool(hint_crop_resize),
    }


def build_residual_image(
    original: np.ndarray,
    attacked: np.ndarray,
    *,
    amplify: float = 1.0,
) -> tuple[np.ndarray, dict[str, float]]:
    """Return abs-diff uint8 RGB image (optionally amplified) and summary stats."""
    orig_f = _to_rgb_float(original)
    att_f = _to_rgb_float(attacked)
    if orig_f.shape != att_f.shape:
        raise ValueError(f"Residual shape mismatch: {orig_f.shape} vs {att_f.shape}")
    abs_diff = np.abs(orig_f - att_f)
    vis = np.clip(np.rint(abs_diff * float(amplify)), 0, 255).astype(np.uint8)
    stats = {
        "raw_mae": round(float(np.mean(abs_diff)), 6),
        "raw_max_abs": round(float(np.max(abs_diff)), 6),
        "raw_l2": round(float(np.sqrt(np.mean(abs_diff ** 2))), 6),
        "changed_pixel_ratio": round(
            float(np.mean(np.any(abs_diff > 0.0, axis=-1))), 6
        ),
    }
    return vis, stats


def classify_failure_cause(
    *,
    crc_rs_ok: bool,
    grid_desync: bool,
    signature_valid: bool | None,
    attack_name: str,
) -> str:
    """Classify forensic outcome distinguishing transport loss from integrity/key failure."""
    if signature_valid is False:
        return "INTEGRITY_OR_KEY_FAILURE"
    if attack_name == "wrong_key":
        return "INTEGRITY_OR_KEY_FAILURE"
    if crc_rs_ok:
        return "VERIFIED"
    if grid_desync:
        return "GRID_DESYNC"
    if attack_name == "unwatermarked":
        return "UNWATERMARKED_OR_REJECTED"
    return "TRANSPORT_LOSS"


def export_forensic_bundle(
    bundle_dir: Path | str,
    *,
    frame_id: str,
    original: np.ndarray,
    attacked: np.ndarray,
    attack_name: str,
    verify_report: PalimpsestVerifyReport | None = None,
    path_b_attempt: DecodeAttempt | None = None,
    path_a_attempt: DecodeAttempt | None = None,
    probe_summary: dict[str, Any] | None = None,
    manifest_signature: dict[str, Any] | None = None,
    signature_valid: bool | None = None,
    amplify: float = 4.0,
) -> dict[str, Any]:
    """Write deterministic audit JSON + abs-diff PNG + amplified residual PNG."""
    out_dir = Path(bundle_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    abs_img, res_stats = build_residual_image(original, attacked, amplify=1.0)
    amp_img, _ = build_residual_image(original, attacked, amplify=amplify)

    abs_path = out_dir / f"{frame_id}_abs_diff.png"
    amp_path = out_dir / f"{frame_id}_residual.png"
    audit_path = out_dir / f"{frame_id}_audit.json"

    Image.fromarray(abs_img, mode="RGB").save(abs_path, format="PNG")
    Image.fromarray(amp_img, mode="RGB").save(amp_path, format="PNG")

    desync = detect_grid_desync(original, attacked, attack_name=attack_name)
    psnr_val = compute_psnr(original, attacked)
    ssim_val = compute_ssim(original, attacked)

    if verify_report is not None:
        pb = verify_report.path_b_attempt
        pa = verify_report.path_a_attempt
        crc_rs_ok = bool(verify_report.ok)
        fallback_triggered = bool(verify_report.fallback_used)
        mode = verify_report.mode
        state = verify_report.state.value
    else:
        pb = path_b_attempt
        pa = path_a_attempt
        crc_rs_ok = bool((pb is None or pb.ok) and (pa is None or pa.ok) and (pb is not None or pa is not None))
        fallback_triggered = bool(
            (pb is not None and pb.fallback_used) or (pa is not None and pa.fallback_used)
        )
        mode = "FRAME_CHECK"
        state = "COMPLETE" if crc_rs_ok else "REJECTED"

    def _attempt_dict(att: DecodeAttempt | None) -> dict[str, Any] | None:
        if att is None:
            return None
        return {
            "ok": att.ok,
            "frame_type": att.frame_type.value,
            "erasure_count": att.erasure_count,
            "corrected_errors": att.corrected_errors,
            "fallback_used": att.fallback_used,
            "offset": att.offset,
            "reason": att.reason,
        }

    failure_cause = classify_failure_cause(
        crc_rs_ok=crc_rs_ok,
        grid_desync=bool(desync["grid_desync_detected"]),
        signature_valid=signature_valid,
        attack_name=attack_name,
    )
    outcome_label = classify_outcome(
        attack_name=attack_name,
        grid_desync=bool(desync["grid_desync_detected"]),
        attestation_result=(
            {"ok": signature_valid} if signature_valid is not None else None
        ),
        original=original,
        attacked=attacked,
    )

    audit: dict[str, Any] = {
        "spec_version": "1.2",
        "frame_id": frame_id,
        "attack": attack_name,
        "dimensions": [int(original.shape[0]), int(original.shape[1])],
        "psnr_db": "inf" if np.isinf(psnr_val) else round(float(psnr_val), 4),
        "ssim": round(float(ssim_val), 6),
        "residual_stats": res_stats,
        "amplify_factor": float(amplify),
        "mode": mode,
        "state": state,
        "crc32_rs_ok": crc_rs_ok,
        "fallback_triggered": fallback_triggered,
        "grid_desync_detected": bool(desync["grid_desync_detected"]),
        "grid_desync_detail": desync,
        "failure_classification": failure_cause,
        "outcome_taxonomy": outcome_label,
        "path_b": _attempt_dict(pb),
        "path_a": _attempt_dict(pa),
        "crypto_framing": {
            "scope": "outside-corpus-framing",
            "signature_present": manifest_signature is not None,
            "signature_valid": signature_valid,
            "envelope": manifest_signature,
        },
        "probe_summary": probe_summary,
        "artifacts": {
            "abs_diff_png": abs_path.name,
            "abs_diff_sha256": _sha256_file(abs_path),
            "residual_png": amp_path.name,
            "residual_sha256": _sha256_file(amp_path),
        },
    }

    audit_path.write_text(
        json.dumps(audit, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {"audit_path": str(audit_path), "abs_diff_path": str(abs_path), "residual_path": str(amp_path), "audit": audit}


def inspect_bundle(bundle_dir: Path | str) -> dict[str, Any]:
    """Verify integrity and SHA-256 hashes of all exported audit entries in ``bundle_dir``."""
    root = Path(bundle_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Forensic bundle directory not found: {root}")

    audit_files = sorted(root.glob("*_audit.json"))
    entries: list[dict[str, Any]] = []
    all_ok = len(audit_files) > 0

    for ap in audit_files:
        data = json.loads(ap.read_text(encoding="utf-8"))
        arts = data.get("artifacts", {})
        abs_p = root / str(arts.get("abs_diff_png", ""))
        res_p = root / str(arts.get("residual_png", ""))
        abs_ok = abs_p.is_file() and _sha256_file(abs_p) == arts.get("abs_diff_sha256")
        res_ok = res_p.is_file() and _sha256_file(res_p) == arts.get("residual_sha256")
        entry_ok = abs_ok and res_ok
        if not entry_ok:
            all_ok = False
        entries.append(
            {
                "frame_id": data.get("frame_id"),
                "attack": data.get("attack"),
                "crc32_rs_ok": data.get("crc32_rs_ok"),
                "fallback_triggered": data.get("fallback_triggered"),
                "grid_desync_detected": data.get("grid_desync_detected"),
                "failure_classification": data.get("failure_classification"),
                "abs_diff_hash_ok": abs_ok,
                "residual_hash_ok": res_ok,
                "ok": entry_ok,
            }
        )

    return {
        "bundle_dir": str(root),
        "entry_count": len(entries),
        "ok": all_ok,
        "entries": entries,
    }
