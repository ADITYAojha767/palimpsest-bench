"""Automated killswitch pass/fail gate against DCT+RS & <=55% detector."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Any

from palimpsest.attacks.transforms import apply_attack
from palimpsest.carriers.dct_rs import DctRsCarrier
from palimpsest.carriers.path_a_psyduck import PsyduckAdapter
from palimpsest.carriers.path_b_latent import LatentAdapter
from palimpsest.eval.ablation import make_synthetic_cover
from palimpsest.eval.metrics import naive_detector_accuracy
from palimpsest.framing.codec import decode_path_a, decode_path_b, encode_path_a, encode_path_b
from palimpsest.pipeline.decoder import decode_staged
from palimpsest.pipeline.encoder import encode_staged
from palimpsest.types import (
    AdapterConfig,
    CarrierMode,
    KeyBundle,
    NotConfiguredError,
    PATH_A_FRAME_BYTES,
    PATH_A_MAX_ERRORS,
    PATH_A_STRUCT_FMT,
    PATH_B_FRAME_BYTES,
    PATH_B_MAX_ERRORS,
    PATH_B_STRUCT_FMT,
)


@dataclass(frozen=True, slots=True)
class GateCheck:
    name: str
    passed: bool
    detail: str


def run_killswitch(
    *,
    n_probes: int = 8,
    detector_probes: int = 80,
    seed: int = 77,
    max_detector_pct: float = 55.0,
    promote_hybrid_ab: bool = False,
    real_checkpoint_metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run all automated v1.2 killswitch pass/fail gates."""
    checks: list[GateCheck] = []

    # 1. Locked struct sizes
    pb_sz = struct.calcsize(PATH_B_STRUCT_FMT)
    pa_sz = struct.calcsize(PATH_A_STRUCT_FMT)
    checks.append(
        GateCheck(
            "struct_sizes",
            pb_sz == 32 and pa_sz == 96,
            f"Path B={pb_sz}B (expected 32B), Path A={pa_sz}B (expected 96B)",
        )
    )

    keys = KeyBundle.from_master("killswitch-right-master")
    wrong_keys = KeyBundle.from_master("killswitch-wrong-master")
    carrier = DctRsCarrier(delta=28.0)
    frame_b = encode_path_b(b"KILLSWITCH_CHK", seq_index=0, total_chunks=1)
    frame_a = encode_path_a(bytes(range(80)), link_tag=keys.link_tag)

    covers: list[Any] = []
    stegos: list[Any] = []
    unwm_hits = 0
    wk_hits = 0
    clean_ok = 0
    q85_ok = 0

    for i in range(n_probes):
        cover = make_synthetic_cover(seed + i)
        covers.append(cover)
        enc = encode_staged(cover, bytes(range(80)), b"KILLSWITCH_CHK", keys)
        stegos.append(enc.image)

        # Unwatermarked must reject (0%).
        if decode_staged(cover, keys).ok:
            unwm_hits += 1
        # Wrong key must reject (0%).
        if decode_staged(enc.image, wrong_keys).ok:
            wk_hits += 1
        # DCT+RS baseline clean & JPEG Q85 gates.
        st_b = carrier.embed(cover, frame_b, key=keys.path_b_key).image
        ext_clean = carrier.extract(apply_attack(st_b, "none"), PATH_B_FRAME_BYTES, key=keys.path_b_key)
        if decode_path_b(ext_clean.raw_bytes, ext_clean.confidences).ok:
            clean_ok += 1
        ext_q85 = carrier.extract(apply_attack(st_b, "jpeg_q85"), PATH_B_FRAME_BYTES, key=keys.path_b_key)
        if decode_path_b(ext_q85.raw_bytes, ext_q85.confidences).ok:
            q85_ok += 1

    checks.append(
        GateCheck(
            "unwatermarked_zero_pct",
            unwm_hits == 0,
            f"verify_pct={100.0 * unwm_hits / n_probes:.2f}% ({unwm_hits}/{n_probes})",
        )
    )
    checks.append(
        GateCheck(
            "wrong_key_zero_pct",
            wk_hits == 0,
            f"verify_pct={100.0 * wk_hits / n_probes:.2f}% ({wk_hits}/{n_probes})",
        )
    )
    far = (unwm_hits + wk_hits) / (2 * n_probes)
    checks.append(
        GateCheck(
            "false_accept_rate_zero",
            far == 0.0,
            f"FAR={far:.6f} ({unwm_hits + wk_hits}/{2 * n_probes}, limit == 0.0)",
        )
    )
    clean_pct = 100.0 * clean_ok / n_probes
    q85_pct = 100.0 * q85_ok / n_probes
    checks.append(
        GateCheck(
            "dct_rs_baseline_gate",
            clean_pct == 100.0 and q85_pct >= 90.0,
            f"clean={clean_pct:.1f}% (req 100%), jpeg_q85={q85_pct:.1f}% (req >=90%)",
        )
    )

    # Naive LSB-parity detector gate (<= 55.0% on statistically powered 2-fold CV).
    target_det = max(n_probes, detector_probes)
    for i in range(n_probes, target_det):
        cover = make_synthetic_cover(seed + i)
        covers.append(cover)
        stegos.append(encode_staged(cover, bytes(range(80)), b"KILLSWITCH_CHK", keys).image)
    det_acc = naive_detector_accuracy(covers, stegos)
    checks.append(
        GateCheck(
            "naive_detector_gate",
            det_acc <= max_detector_pct,
            f"accuracy={det_acc:.2f}% on {2 * len(covers)} images (limit <= {max_detector_pct:.1f}%)",
        )
    )

    # Over-limit RS rejection
    bad_b = bytearray(frame_b)
    for p in range(PATH_B_MAX_ERRORS + 1):
        bad_b[p] ^= 0xFF
    bad_a = bytearray(frame_a)
    for p in range(PATH_A_MAX_ERRORS + 1):
        bad_a[p] ^= 0xFF
    over_ok = (not decode_path_b(bytes(bad_b)).ok) and (not decode_path_a(bytes(bad_a)).ok)
    checks.append(
        GateCheck(
            "over_limit_rejected",
            over_ok,
            f"Path B ({PATH_B_MAX_ERRORS + 1} errs) & Path A ({PATH_A_MAX_ERRORS + 1} errs) rejected={over_ok}",
        )
    )

    # Header-independent search recovery
    hdr_b = bytearray(frame_b)
    hdr_b[0] ^= 0xFF
    hdr_b[1] ^= 0xAA
    hdr_att = decode_path_b(b"\x11\x22\x33" + bytes(hdr_b), allow_fallback=True)
    checks.append(
        GateCheck(
            "header_independent_recovery",
            hdr_att.ok and hdr_att.payload == b"KILLSWITCH_CHK" and hdr_att.fallback_used,
            f"ok={hdr_att.ok}, fallback_used={hdr_att.fallback_used}, offset={hdr_att.offset}",
        )
    )

    # Adapter gating & fallback
    psy_strict = False
    try:
        PsyduckAdapter(AdapterConfig(depth=1, precision="FP32", fallback_to_baseline=False))
    except NotConfiguredError:
        psy_strict = True
    lat_strict = False
    try:
        LatentAdapter(AdapterConfig(model_name="RoSteALS", fallback_to_baseline=False))
    except NotConfiguredError:
        lat_strict = True
    fb_ok = (
        PsyduckAdapter(AdapterConfig(depth=2, precision="FP32", fallback_to_baseline=True)).effective_mode
        == CarrierMode.BASELINE_DCT
        and LatentAdapter(AdapterConfig(model_name="VINE", fallback_to_baseline=True)).effective_mode
        == CarrierMode.BASELINE_DCT
    )
    checks.append(
        GateCheck(
            "adapter_gating_and_fallback",
            psy_strict and lat_strict and fb_ok,
            f"psyduck_strict={psy_strict}, latent_strict={lat_strict}, baseline_fallback={fb_ok}",
        )
    )

    # HYBRID_AB promotion gate: block promotion without verified real checkpoint metrics.
    has_real_ckpt = (
        isinstance(real_checkpoint_metrics, dict)
        and bool(real_checkpoint_metrics.get("checkpoint_verified", False))
        and bool(real_checkpoint_metrics.get("path_a_weights_sha256"))
        and bool(real_checkpoint_metrics.get("path_b_weights_sha256"))
    )
    hybrid_gate_ok = (not promote_hybrid_ab) or has_real_ckpt
    checks.append(
        GateCheck(
            "hybrid_ab_promotion_gate",
            hybrid_gate_ok,
            (
                f"promote_hybrid_ab={promote_hybrid_ab}, "
                f"real_checkpoint_metrics_present={has_real_ckpt}"
            ),
        )
    )

    return {
        "ok": all(c.passed for c in checks),
        "false_accept_rate": far,
        "checks": [{"name": c.name, "passed": c.passed, "detail": c.detail} for c in checks],
    }
