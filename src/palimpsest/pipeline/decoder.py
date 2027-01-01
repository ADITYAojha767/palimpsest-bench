"""Soft-bit / header-independent search decoder with B_ONLY & baseline fallback."""

from __future__ import annotations

import time

import numpy as np

from palimpsest.carriers.base import CarrierAdapter
from palimpsest.carriers.dct_rs import DctRsCarrier
from palimpsest.carriers.path_a_psyduck import PsyduckAdapter
from palimpsest.carriers.path_b_latent import LatentAdapter
from palimpsest.framing.codec import decode_path_a, decode_path_b
from palimpsest.pipeline.state_machine import DecoderStateMachine
from palimpsest.types import (
    AdapterConfig,
    CarrierConfig,
    DecoderState,
    KeyBundle,
    PATH_A_FRAME_BYTES,
    PATH_A_PAYLOAD_BYTES,
    PATH_B_FRAME_BYTES,
    PATH_B_PAYLOAD_BYTES,
    PalimpsestVerifyReport,
)


def decode_staged(
    image: np.ndarray,
    keys: KeyBundle,
    *,
    config: CarrierConfig | None = None,
    path_a_adapter: CarrierAdapter | None = None,
    path_b_adapter: CarrierAdapter | None = None,
    path_a_config: AdapterConfig | None = None,
    path_b_config: AdapterConfig | None = None,
    allow_b_only: bool = True,
) -> PalimpsestVerifyReport:
    """Decode staged A+B frame with erasure gating, header search, and B_ONLY fallback."""
    t0 = time.perf_counter()
    cfg = config or CarrierConfig()
    sm = DecoderStateMachine(erasure_tau=cfg.erasure_tau)
    fallback_used = False

    adapter_b = path_b_adapter or LatentAdapter(
        path_b_config
        or AdapterConfig(model_name=cfg.latent_model, fallback_to_baseline=True),
        baseline_delta=cfg.dct_delta,
        block_subset="path_b",
    )
    adapter_a = path_a_adapter or PsyduckAdapter(
        path_a_config
        or AdapterConfig(
            depth=cfg.psyduck_depth,
            precision=cfg.psyduck_precision,
            fallback_to_baseline=True,
        ),
        baseline_delta=cfg.dct_delta,
        block_subset="path_a",
    )

    sm.transition(DecoderState.SYNC_SEARCH, "extracting Path B manifest")
    ext_b = adapter_b.extract(image, PATH_B_FRAME_BYTES, key=keys.path_b_key)
    fallback_used = fallback_used or bool(ext_b.extra.get("fallback_active", False))

    att_b = decode_path_b(
        ext_b.raw_bytes,
        ext_b.confidences,
        tau=cfg.erasure_tau,
        expected_magic=keys.expected_magic,
        allow_fallback=True,
    )

    # Baseline retry if a custom non-baseline Path B adapter failed.
    if not att_b.ok and not isinstance(adapter_b, DctRsCarrier) and not ext_b.extra.get("fallback_active"):
        sm.transition(DecoderState.BASELINE_FALLBACK, "retrying Path B with BASELINE_DCT")
        fb_b = DctRsCarrier(delta=cfg.dct_delta, block_subset="path_b")
        ext_b = fb_b.extract(image, PATH_B_FRAME_BYTES, key=keys.path_b_key)
        att_b = decode_path_b(
            ext_b.raw_bytes,
            ext_b.confidences,
            tau=cfg.erasure_tau,
            expected_magic=keys.expected_magic,
            allow_fallback=True,
        )
        fallback_used = True

    if not att_b.ok:
        sm.transition(DecoderState.REJECTED, f"Path B failed: {att_b.reason}")
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return PalimpsestVerifyReport(
            ok=False,
            mode="REJECTED",
            state=sm.state,
            verify_pct=0.0,
            manifest_bytes=None,
            recovered_bytes=None,
            path_b_attempt=att_b,
            path_a_attempt=None,
            fallback_used=(fallback_used or att_b.fallback_used),
            erasure_count=att_b.erasure_count,
            latency_ms=latency_ms,
            net_goodput_bps=0.0,
            transitions=sm.labels(),
            reason=att_b.reason,
        )

    sm.transition(DecoderState.MANIFEST_LOCKED, "Path B RS+CRC verified")
    sm.transition(DecoderState.BULK_DECODE, "extracting Path A bulk frame")

    ext_a = adapter_a.extract(image, PATH_A_FRAME_BYTES, key=keys.path_a_key)
    fallback_used = fallback_used or bool(ext_a.extra.get("fallback_active", False))
    att_a = decode_path_a(
        ext_a.raw_bytes,
        ext_a.confidences,
        tau=cfg.erasure_tau,
        expected_link_tag=keys.link_tag,
        allow_fallback=True,
    )

    if att_a.ok:
        sm.transition(DecoderState.COMPLETE, "Path B + Path A verified")
        latency_ms = (time.perf_counter() - t0) * 1000.0
        net_bits = (PATH_B_PAYLOAD_BYTES + PATH_A_PAYLOAD_BYTES) * 8
        goodput_bps = net_bits / max(latency_ms / 1000.0, 1e-9)
        return PalimpsestVerifyReport(
            ok=True,
            mode="A_AND_B",
            state=sm.state,
            verify_pct=100.0,
            manifest_bytes=att_b.payload,
            recovered_bytes=att_a.payload,
            path_b_attempt=att_b,
            path_a_attempt=att_a,
            fallback_used=(fallback_used or att_b.fallback_used or att_a.fallback_used),
            erasure_count=att_b.erasure_count + att_a.erasure_count,
            latency_ms=latency_ms,
            net_goodput_bps=goodput_bps,
            transitions=sm.labels(),
            reason="ok",
        )

    if allow_b_only:
        sm.transition(DecoderState.B_ONLY_FALLBACK, f"Path A failed ({att_a.reason}); keeping manifest")
        latency_ms = (time.perf_counter() - t0) * 1000.0
        goodput_bps = (PATH_B_PAYLOAD_BYTES * 8) / max(latency_ms / 1000.0, 1e-9)
        return PalimpsestVerifyReport(
            ok=True,
            mode="B_ONLY",
            state=sm.state,
            verify_pct=100.0,
            manifest_bytes=att_b.payload,
            recovered_bytes=None,
            path_b_attempt=att_b,
            path_a_attempt=att_a,
            fallback_used=True,
            erasure_count=att_b.erasure_count + att_a.erasure_count,
            latency_ms=latency_ms,
            net_goodput_bps=goodput_bps,
            transitions=sm.labels(),
            reason=f"B_ONLY fallback: {att_a.reason}",
        )

    sm.transition(DecoderState.REJECTED, f"Path A failed (strict): {att_a.reason}")
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return PalimpsestVerifyReport(
        ok=False,
        mode="REJECTED",
        state=sm.state,
        verify_pct=0.0,
        manifest_bytes=att_b.payload,
        recovered_bytes=None,
        path_b_attempt=att_b,
        path_a_attempt=att_a,
        fallback_used=(fallback_used or att_b.fallback_used or att_a.fallback_used),
        erasure_count=att_b.erasure_count + att_a.erasure_count,
        latency_ms=latency_ms,
        net_goodput_bps=0.0,
        transitions=sm.labels(),
        reason=att_a.reason,
    )


def decode_frame(
    image: np.ndarray,
    master_key: str | bytes,
    *,
    link_tag: int | None = None,
    config: CarrierConfig | None = None,
    allow_b_only: bool = True,
    path_a_config: AdapterConfig | None = None,
    path_b_config: AdapterConfig | None = None,
) -> PalimpsestVerifyReport:
    """Convenience wrapper deriving a domain-separated ``KeyBundle`` from ``master_key``."""
    keys = KeyBundle.from_master(master_key, link_tag=link_tag)
    return decode_staged(
        image,
        keys,
        config=config,
        allow_b_only=allow_b_only,
        path_a_config=path_a_config,
        path_b_config=path_b_config,
    )
