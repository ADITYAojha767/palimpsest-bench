"""5-variant ablation runner writing measured metrics to CSV."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

import numpy as np

from palimpsest.attacks.transforms import apply_attack, load_attack_names
from palimpsest.carriers.dct_rs import DctRsCarrier
from palimpsest.carriers.path_a_psyduck import PsyduckAdapter
from palimpsest.carriers.path_b_latent import LatentAdapter
from palimpsest.carriers.png_lsb import PngLsbCarrier
from palimpsest.eval.metrics import (
    compute_ber,
    compute_net_goodput_bps,
    compute_psnr,
    compute_ssim,
)
from palimpsest.forensics.ledger import export_forensic_bundle, sign_manifest_hmac
from palimpsest.forensics.probes import run_probe_summary
from palimpsest.framing.codec import decode_path_a, decode_path_b, encode_path_a, encode_path_b
from palimpsest.pipeline.decoder import decode_staged
from palimpsest.pipeline.encoder import encode_staged
from palimpsest.types import (
    AdapterConfig,
    CarrierConfig,
    ERASURE_TAU,
    FRAME_HEIGHT,
    FRAME_WIDTH,
    KeyBundle,
    PATH_A_FRAME_BYTES,
    PATH_A_PAYLOAD_BYTES,
    PATH_B_FRAME_BYTES,
    PATH_B_PAYLOAD_BYTES,
)

ABLATION_VARIANTS: tuple[str, ...] = (
    "png_lsb",
    "dct_rs",
    "path_a_only_fallback",
    "path_b_only_fallback",
    "staged_a_then_b",
)

ABLATION_COLUMNS: list[str] = [
    "variant",
    "effective_mode",
    "frame_type",
    "attack",
    "frames_total",
    "frames_verified",
    "verify_pct",
    "ber",
    "net_goodput_bps",
    "psnr_db",
    "ssim",
    "encode_ms",
    "decode_ms",
    "erasure_count",
    "fallback_used",
    "payload_bytes",
    "probe_mode",
    "probe_mid_band_ratio",
    "probe_grid_ratio",
    "seed",
]


def make_synthetic_cover(seed: int) -> np.ndarray:
    """Generate a deterministic 512x512 multi-frequency textured RGB cover frame."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:FRAME_HEIGHT, 0:FRAME_WIDTH].astype(np.float64)
    yn, xn = yy / FRAME_HEIGHT, xx / FRAME_WIDTH

    px = float(rng.uniform(0.0, 2.0 * math.pi))
    py = float(rng.uniform(0.0, 2.0 * math.pi))
    fa = float(rng.uniform(3.0, 7.0))
    fb = float(rng.uniform(6.0, 14.0))

    base = (
        128.0
        + 45.0 * np.sin(2.0 * math.pi * fa * xn + px) * np.cos(2.0 * math.pi * fa * 0.8 * yn + py)
        + 25.0 * np.sin(2.0 * math.pi * fb * (xn * 0.7 + yn * 0.7))
        + 30.0 * (xn - 0.5)
        - 20.0 * (yn - 0.5)
    )
    r = base + 18.0 * np.sin(2.0 * math.pi * 2.0 * xn + 0.3)
    g = base + 12.0 * np.cos(2.0 * math.pi * 2.5 * yn + 1.1)
    b = base - 16.0 * np.sin(2.0 * math.pi * 1.5 * (xn - yn) + 2.0)
    grain = rng.normal(0.0, 6.0, size=(FRAME_HEIGHT, FRAME_WIDTH, 3))
    return np.clip(np.rint(np.stack([r, g, b], axis=-1) + grain), 0, 255).astype(np.uint8)


def _fmt(val: float, digits: int = 4) -> str:
    if math.isinf(val):
        return "inf"
    if math.isnan(val):
        return "nan"
    return f"{val:.{digits}f}"


def _run_single_carrier_variant(
    variant: str,
    carrier: Any,
    effective_mode: str,
    frame_type: str,
    attacks: list[str],
    n_frames: int,
    seed: int,
    keys: KeyBundle,
    wrong_keys: KeyBundle,
    cfg: CarrierConfig,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    rng = np.random.default_rng(seed + hash(variant) % 1000)
    is_b = frame_type == "path_b"
    n_bytes = PATH_B_FRAME_BYTES if is_b else PATH_A_FRAME_BYTES
    payload_bytes = PATH_B_PAYLOAD_BYTES if is_b else PATH_A_PAYLOAD_BYTES
    embed_key = keys.path_b_key if is_b else keys.path_a_key
    wrong_key = wrong_keys.path_b_key if is_b else wrong_keys.path_a_key

    samples = []
    for idx in range(n_frames):
        cover = make_synthetic_cover(seed + idx)
        if is_b:
            ref = encode_path_b(
                rng.bytes(PATH_B_PAYLOAD_BYTES), seq_index=idx, total_chunks=max(n_frames, 1)
            )
        else:
            ref = encode_path_a(rng.bytes(PATH_A_PAYLOAD_BYTES), link_tag=keys.link_tag)
        emb = carrier.embed(cover, ref, key=embed_key)
        samples.append(
            (
                cover,
                ref,
                emb.image,
                compute_psnr(cover, emb.image),
                compute_ssim(cover, emb.image),
                emb.encode_ms,
                bool(emb.extra.get("fallback_active", False)),
            )
        )

    for attack_name in [*attacks, "wrong_key", "unwatermarked"]:
        verified = 0
        net_verified_bytes = 0
        total_dec_ms = 0.0
        bers, psnrs, ssims, encs = [], [], [], []
        erasures = 0
        fallbacks = 0
        mid_ratios: list[float] = []
        grid_ratios: list[float] = []

        for cover, ref, stego, psnr_v, ssim_v, enc_ms, enc_fb in samples:
            if attack_name == "unwatermarked":
                probe, pkey = cover, embed_key
                psnrs.append(compute_psnr(cover, cover))
                ssims.append(compute_ssim(cover, cover))
            elif attack_name == "wrong_key":
                probe, pkey = stego, wrong_key
                psnrs.append(psnr_v)
                ssims.append(ssim_v)
            else:
                probe, pkey = apply_attack(stego, attack_name), embed_key
                psnrs.append(psnr_v)
                ssims.append(ssim_v)

            ps = run_probe_summary(cover, probe)
            mid_ratios.append(float(ps["dct_band_energy"]["mid_band_ratio"]))
            gr = ps["grid_boundary_energy_ratio"]
            if isinstance(gr, (int, float)) and math.isfinite(gr):
                grid_ratios.append(float(gr))

            ext = carrier.extract(probe, n_bytes, key=pkey)
            bers.append(compute_ber(ref, ext.raw_bytes))
            encs.append(enc_ms)
            total_dec_ms += ext.decode_ms

            if is_b:
                att = decode_path_b(
                    ext.raw_bytes, ext.confidences, tau=cfg.erasure_tau, allow_fallback=True
                )
            else:
                att = decode_path_a(
                    ext.raw_bytes,
                    ext.confidences,
                    tau=cfg.erasure_tau,
                    expected_link_tag=keys.link_tag,
                    allow_fallback=True,
                )
            if att.ok:
                verified += 1
                net_verified_bytes += payload_bytes
            erasures += att.erasure_count
            if enc_fb or att.fallback_used:
                fallbacks += 1

        mean_psnr = (
            float("inf")
            if all(math.isinf(x) for x in psnrs)
            else float(np.mean([x for x in psnrs if math.isfinite(x)]))
        )
        rows.append(
            {
                "variant": variant,
                "effective_mode": effective_mode,
                "frame_type": frame_type,
                "attack": attack_name,
                "frames_total": n_frames,
                "frames_verified": verified,
                "verify_pct": _fmt(100.0 * verified / n_frames, 2),
                "ber": _fmt(float(np.mean(bers)), 6),
                "net_goodput_bps": _fmt(
                    compute_net_goodput_bps(net_verified_bytes, total_dec_ms), 1
                ),
                "psnr_db": _fmt(mean_psnr, 2),
                "ssim": _fmt(float(np.mean(ssims)), 5),
                "encode_ms": _fmt(float(np.mean(encs)), 2),
                "decode_ms": _fmt(total_dec_ms / n_frames, 2),
                "erasure_count": erasures,
                "fallback_used": fallbacks,
                "payload_bytes": payload_bytes,
                "probe_mode": "synthetic_proxy",
                "probe_mid_band_ratio": _fmt(float(np.mean(mid_ratios)), 6) if mid_ratios else "0.0",
                "probe_grid_ratio": _fmt(float(np.mean(grid_ratios)), 6) if grid_ratios else "inf",
                "seed": seed,
            }
        )
    return rows


def _run_staged_variant(
    attacks: list[str],
    n_frames: int,
    seed: int,
    keys: KeyBundle,
    wrong_keys: KeyBundle,
    cfg: CarrierConfig,
    forensics_bundle_dir: Path | str | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    bundle_attacks = {"none", "jpeg_q85", "crop_10", "crop_resize_10", "wrong_key"}
    rng = np.random.default_rng(seed + 505)
    samples = []
    for idx in range(n_frames):
        cover = make_synthetic_cover(seed + idx)
        bulk = rng.bytes(PATH_A_PAYLOAD_BYTES)
        manifest = rng.bytes(PATH_B_PAYLOAD_BYTES)
        enc = encode_staged(cover, bulk, manifest, keys, config=cfg)
        sig_env = sign_manifest_hmac(manifest, keys.path_b_key)
        samples.append(
            (
                cover,
                enc,
                manifest,
                sig_env,
                compute_psnr(cover, enc.image),
                compute_ssim(cover, enc.image),
            )
        )

    for attack_name in [*attacks, "wrong_key", "unwatermarked"]:
        verified = 0
        net_verified_bytes = 0
        total_dec_ms = 0.0
        psnrs, ssims, encs, bers = [], [], [], []
        mid_ratios: list[float] = []
        grid_ratios: list[float] = []
        erasures = 0
        fallbacks = 0
        for s_idx, (cover, enc, manifest, sig_env, psnr_v, ssim_v) in enumerate(samples):
            if attack_name == "unwatermarked":
                probe, pkeys = cover, keys
                psnrs.append(compute_psnr(cover, cover))
                ssims.append(compute_ssim(cover, cover))
            elif attack_name == "wrong_key":
                probe, pkeys = enc.image, wrong_keys
                psnrs.append(psnr_v)
                ssims.append(ssim_v)
            else:
                probe, pkeys = apply_attack(enc.image, attack_name), keys
                psnrs.append(psnr_v)
                ssims.append(ssim_v)

            ps = run_probe_summary(cover, probe)
            mid_ratios.append(float(ps["dct_band_energy"]["mid_band_ratio"]))
            gr = ps["grid_boundary_energy_ratio"]
            if isinstance(gr, (int, float)) and math.isfinite(gr):
                grid_ratios.append(float(gr))

            rep = decode_staged(probe, pkeys, config=cfg, allow_b_only=True)
            total_dec_ms += rep.latency_ms
            encs.append(enc.encode_ms)
            erasures += rep.erasure_count
            if rep.fallback_used:
                fallbacks += 1
            if rep.ok:
                verified += 1
                if rep.mode == "A_AND_B":
                    net_verified_bytes += PATH_A_PAYLOAD_BYTES + PATH_B_PAYLOAD_BYTES
                    bers.append(0.0)
                else:
                    net_verified_bytes += PATH_B_PAYLOAD_BYTES
                    bers.append(
                        PATH_A_PAYLOAD_BYTES
                        / (PATH_A_PAYLOAD_BYTES + PATH_B_PAYLOAD_BYTES)
                    )
            else:
                bers.append(1.0)

            if forensics_bundle_dir is not None and s_idx == 0 and attack_name in bundle_attacks:
                sig_ok: bool | None = None
                if rep.manifest_bytes is not None:
                    sig_ok = (rep.manifest_bytes == manifest) and (attack_name != "wrong_key")
                elif attack_name == "wrong_key":
                    sig_ok = False
                export_forensic_bundle(
                    forensics_bundle_dir,
                    frame_id=f"staged_{attack_name}_s{seed}",
                    original=cover,
                    attacked=probe,
                    attack_name=attack_name,
                    verify_report=rep,
                    probe_summary=ps,
                    manifest_signature=sig_env,
                    signature_valid=sig_ok,
                )

        mean_psnr = (
            float("inf")
            if all(math.isinf(x) for x in psnrs)
            else float(np.mean([x for x in psnrs if math.isfinite(x)]))
        )
        rows.append(
            {
                "variant": "staged_a_then_b",
                "effective_mode": "STAGED_A_B->BASELINE_DCT",
                "frame_type": "path_a+path_b",
                "attack": attack_name,
                "frames_total": n_frames,
                "frames_verified": verified,
                "verify_pct": _fmt(100.0 * verified / n_frames, 2),
                "ber": _fmt(float(np.mean(bers)), 6),
                "net_goodput_bps": _fmt(
                    compute_net_goodput_bps(net_verified_bytes, total_dec_ms), 1
                ),
                "psnr_db": _fmt(mean_psnr, 2),
                "ssim": _fmt(float(np.mean(ssims)), 5),
                "encode_ms": _fmt(float(np.mean(encs)), 2),
                "decode_ms": _fmt(total_dec_ms / n_frames, 2),
                "erasure_count": erasures,
                "fallback_used": fallbacks,
                "payload_bytes": PATH_A_PAYLOAD_BYTES + PATH_B_PAYLOAD_BYTES,
                "probe_mode": "synthetic_proxy",
                "probe_mid_band_ratio": _fmt(float(np.mean(mid_ratios)), 6) if mid_ratios else "0.0",
                "probe_grid_ratio": _fmt(float(np.mean(grid_ratios)), 6) if grid_ratios else "inf",
                "seed": seed,
            }
        )
    return rows


def run_ablation_benchmark(
    *,
    config_path: Path | str | None = None,
    matrix_path: Path | str | None = None,
    n_frames: int = 3,
    seed: int = 2027,
    attacks: list[str] | None = None,
    master_key: str = "palimpsest-master-v1.2",
    wrong_key: str = "palimpsest-wrong-v1.2",
    forensics_bundle_dir: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Run all 5 v1.2 ablation variants across the distortion matrix."""
    cfg = CarrierConfig.from_json(config_path) if config_path else CarrierConfig()
    if attacks is not None:
        attack_list = list(attacks)
    elif matrix_path is not None and Path(matrix_path).is_file():
        attack_list = load_attack_names(matrix_path)
    else:
        attack_list = [
            "none",
            "tiff_lossless",
            "jpeg_q95",
            "jpeg_q85",
            "jpeg_q75",
            "jpeg_q60",
            "webp_q85",
            "crop_5",
            "crop_10",
            "crop_resize_5",
            "crop_resize_10",
            "resize_256_512",
        ]

    keys = KeyBundle.from_master(master_key)
    wrong_keys = KeyBundle.from_master(wrong_key)
    rows: list[dict[str, Any]] = []

    # Variant 1: png_lsb (contrast baseline: lossless PNG/ICO alpha-LSB)
    lsb_attacks = [a for a in attack_list if a in ("none", "tiff_lossless", "jpeg_q95", "jpeg_q85")]
    rows.extend(
        _run_single_carrier_variant(
            "png_lsb",
            PngLsbCarrier(use_alpha=True, tau=cfg.erasure_tau),
            "PNG_LSB_ALPHA",
            "path_b",
            lsb_attacks,
            n_frames,
            seed,
            keys,
            wrong_keys,
            cfg,
        )
    )

    # Variant 2: dct_rs (deterministic 512x512 YCbCr DCT + RS baseline)
    rows.extend(
        _run_single_carrier_variant(
            "dct_rs",
            DctRsCarrier(delta=cfg.dct_delta, tau=cfg.erasure_tau),
            "BASELINE_DCT",
            "path_b",
            attack_list,
            n_frames,
            seed,
            keys,
            wrong_keys,
            cfg,
        )
    )

    # Variant 3: path_a_only_fallback (PSyDUCK adapter -> BASELINE_DCT fallback)
    pa_adapter = PsyduckAdapter(
        AdapterConfig(
            depth=cfg.psyduck_depth,
            precision=cfg.psyduck_precision,
            fallback_to_baseline=True,
        ),
        baseline_delta=cfg.dct_delta,
    )
    rows.extend(
        _run_single_carrier_variant(
            "path_a_only_fallback",
            pa_adapter,
            pa_adapter.effective_mode.value,
            "path_a",
            attack_list,
            n_frames,
            seed,
            keys,
            wrong_keys,
            cfg,
        )
    )

    # Variant 4: path_b_only_fallback (RoSteALS/VINE adapter -> BASELINE_DCT fallback)
    pb_adapter = LatentAdapter(
        AdapterConfig(model_name=cfg.latent_model, fallback_to_baseline=True),
        baseline_delta=cfg.dct_delta,
    )
    rows.extend(
        _run_single_carrier_variant(
            "path_b_only_fallback",
            pb_adapter,
            pb_adapter.effective_mode.value,
            "path_b",
            attack_list,
            n_frames,
            seed,
            keys,
            wrong_keys,
            cfg,
        )
    )

    # Variant 5: staged_a_then_b (single-frame staged A->B with B_ONLY fallback)
    rows.extend(
        _run_staged_variant(
            attack_list,
            n_frames,
            seed,
            keys,
            wrong_keys,
            cfg,
            forensics_bundle_dir=forensics_bundle_dir,
        )
    )
    return rows


def write_ablation_csv(rows: list[dict[str, Any]], output_path: Path | str) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=ABLATION_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({c: row.get(c, "") for c in ABLATION_COLUMNS})
    return path
