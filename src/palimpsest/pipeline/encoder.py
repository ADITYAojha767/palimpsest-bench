"""Staged A -> B encode() orchestration on 512x512 raster frames."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from palimpsest.carriers.base import CarrierAdapter
from palimpsest.carriers.path_a_psyduck import PsyduckAdapter
from palimpsest.carriers.path_b_latent import LatentAdapter
from palimpsest.framing.codec import encode_path_a, encode_path_b
from palimpsest.types import (
    AdapterConfig,
    CarrierConfig,
    KeyBundle,
    PATH_A_PAYLOAD_BYTES,
    PATH_B_PAYLOAD_BYTES,
)


@dataclass(slots=True)
class StagedEncodeResult:
    image: np.ndarray
    path_a_frame: bytes
    path_b_frame: bytes
    encode_ms: float
    fallback_used: bool
    effective_path_a_mode: str
    effective_path_b_mode: str
    details: dict[str, Any] = field(default_factory=dict)


def encode_staged(
    cover: np.ndarray,
    bulk_payload: bytes,
    manifest_payload: bytes,
    keys: KeyBundle,
    *,
    config: CarrierConfig | None = None,
    path_a_adapter: CarrierAdapter | None = None,
    path_b_adapter: CarrierAdapter | None = None,
    path_a_config: AdapterConfig | None = None,
    path_b_config: AdapterConfig | None = None,
    seq_index: int = 0,
    total_chunks: int = 1,
) -> StagedEncodeResult:
    """Embed staged Path A (96B) FIRST, then Path B (32B) on disjoint 8x8 blocks."""
    t0 = time.perf_counter()
    cfg = config or CarrierConfig()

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
    adapter_b = path_b_adapter or LatentAdapter(
        path_b_config
        or AdapterConfig(
            model_name=cfg.latent_model,
            fallback_to_baseline=True,
        ),
        baseline_delta=cfg.dct_delta,
        block_subset="path_b",
    )

    frame_a = encode_path_a(
        bulk_payload[:PATH_A_PAYLOAD_BYTES], link_tag=keys.link_tag, pad=True
    )
    frame_b = encode_path_b(
        manifest_payload[:PATH_B_PAYLOAD_BYTES],
        seq_index=seq_index,
        total_chunks=total_chunks,
        magic=keys.expected_magic,
        pad=True,
    )

    # Stage 1: Path A (bulk payload, 2,304 disjoint blocks)
    res_a = adapter_a.embed(cover, frame_a, key=keys.path_a_key)
    # Stage 2: Path B (control/manifest, 1,792 disjoint blocks)
    res_b = adapter_b.embed(res_a.image, frame_b, key=keys.path_b_key)

    encode_ms = (time.perf_counter() - t0) * 1000.0
    fb_a = bool(res_a.extra.get("fallback_active", False))
    fb_b = bool(res_b.extra.get("fallback_active", False))
    mode_a = str(res_a.extra.get("effective_mode", res_a.carrier.value))
    mode_b = str(res_b.extra.get("effective_mode", res_b.carrier.value))

    return StagedEncodeResult(
        image=res_b.image,
        path_a_frame=frame_a,
        path_b_frame=frame_b,
        encode_ms=encode_ms,
        fallback_used=(fb_a or fb_b),
        effective_path_a_mode=mode_a,
        effective_path_b_mode=mode_b,
        details={"path_a": res_a.extra, "path_b": res_b.extra},
    )


def encode_frame(
    cover: np.ndarray,
    bulk_payload: bytes,
    manifest_payload: bytes,
    master_key: str | bytes,
    *,
    link_tag: int | None = None,
    config: CarrierConfig | None = None,
    path_a_config: AdapterConfig | None = None,
    path_b_config: AdapterConfig | None = None,
) -> StagedEncodeResult:
    """Convenience wrapper deriving a domain-separated ``KeyBundle`` from ``master_key``."""
    keys = KeyBundle.from_master(master_key, link_tag=link_tag)
    return encode_staged(
        cover,
        bulk_payload,
        manifest_payload,
        keys,
        config=config,
        path_a_config=path_a_config,
        path_b_config=path_b_config,
    )
