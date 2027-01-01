"""Reproducible 4-track Validation & Boundary Testing runner for palimpsest-codec v1.2.0."""

from __future__ import annotations

import csv
import importlib.metadata
import json
import math
import platform
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from palimpsest.attacks.transforms import apply_attack, attack_crop_pad, attack_jpeg
from palimpsest.carriers.dct_rs import DctRsCarrier
from palimpsest.carriers.png_lsb import PngLsbCarrier
from palimpsest.eval.ablation import (
    make_synthetic_cover,
    run_ablation_benchmark,
    write_ablation_csv,
)
from palimpsest.eval.killswitch import run_killswitch
from palimpsest.eval.metrics import compute_psnr, compute_ssim, naive_detector_accuracy
from palimpsest.forensics.alpha_sanitizer import sanitize_file_with_audit
from palimpsest.forensics.ledger import detect_grid_desync, export_forensic_bundle, inspect_bundle
from palimpsest.forensics.probes import STEALTH_CAVEAT, run_probe_summary
from palimpsest.forensics.provenance import attest_manifest, verify_attestation
from palimpsest.forensics.sanitizer import SanitizeVerdict
from palimpsest.framing.codec import (
    bytes_to_bits,
    decode_path_a,
    decode_path_b,
    encode_path_a,
    encode_path_b,
    search_path_b_bits,
)
from palimpsest.pipeline.decoder import decode_staged
from palimpsest.pipeline.encoder import encode_staged
from palimpsest.types import (
    CarrierConfig,
    ERASURE_TAU,
    FRAME_HEIGHT,
    FRAME_WIDTH,
    KeyBundle,
    PALIMPSEST_SYNC_MAGIC,
    PALIMPSEST_VERSION,
    PATH_A_FRAME_BYTES,
    PATH_A_MAX_ERRORS,
    PATH_A_PAYLOAD_BYTES,
    PATH_A_STRUCT_FMT,
    PATH_B_FRAME_BYTES,
    PATH_B_MAX_ERRORS,
    PATH_B_PAYLOAD_BYTES,
    PATH_B_STRUCT_FMT,
)

VAL_SEED = 2027
DET_SEED = 2027
DET_PAIRS = 160  # 320 total images out-of-sample
OUT_DIR = Path("artifacts/validation_v1_2")


def _git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
        return out or "unknown"
    except Exception:
        return "not-a-git-repo"


def _make_smooth_cover(seed: int) -> np.ndarray:
    """Smooth low-detail 512x512 RGB gradient cover."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:FRAME_HEIGHT, 0:FRAME_WIDTH].astype(np.float64)
    xn = xx / FRAME_WIDTH
    yn = yy / FRAME_HEIGHT
    angle = float(rng.uniform(0.0, math.pi))
    ramp = 128.0 + 75.0 * (
        math.cos(angle) * (xn - 0.5) + math.sin(angle) * (yn - 0.5)
    )
    r = ramp + 12.0 * np.sin(math.pi * xn)
    g = ramp + 8.0 * np.cos(math.pi * yn)
    b = ramp - 10.0 * np.sin(math.pi * (xn + yn) * 0.5)
    return np.clip(np.rint(np.stack([r, g, b], axis=-1)), 0, 255).astype(np.uint8)


def _make_cluttered_text_cover(seed: int) -> np.ndarray:
    """High-detail, text-heavy, cluttered 512x512 RGB synthetic cover."""
    rng = np.random.default_rng(seed)
    base = make_synthetic_cover(seed)
    img = Image.fromarray(base, mode="RGB")
    draw = ImageDraw.Draw(img)

    # Fine high-contrast grid lines + geometric clutter.
    for x in range(0, FRAME_WIDTH, 16):
        c = (int(rng.integers(10, 245)), int(rng.integers(10, 245)), int(rng.integers(10, 245)))
        draw.line([(x, 0), (x, FRAME_HEIGHT)], fill=c, width=1)
    for y in range(0, FRAME_HEIGHT, 16):
        c = (int(rng.integers(10, 245)), int(rng.integers(10, 245)), int(rng.integers(10, 245)))
        draw.line([(0, y), (FRAME_WIDTH, y)], fill=c, width=1)

    for i in range(0, FRAME_HEIGHT, 24):
        txt_col = (245, 245, 245) if (i // 24) % 2 == 0 else (15, 15, 15)
        bg_col = (20, 20, 20) if (i // 24) % 2 == 0 else (235, 235, 235)
        draw.rectangle([8, i + 2, 504, i + 18], fill=bg_col)
        draw.text((14, i + 4), f"PALIMPSEST-V1.2 FRAME-{seed} LINE-{i:03d} 0x4753 SHA256-CHECK", fill=txt_col)

    return np.asarray(img, dtype=np.uint8)


def _apply_matrix_attack(img: np.ndarray, name: str) -> np.ndarray:
    if name == "jpeg_q85_then_crop_5":
        return attack_crop_pad(attack_jpeg(img, 85), 0.05)
    return apply_attack(img, name)


def _wilson_ci_95(k: int, n: int) -> tuple[float, float]:
    """Return 95% Wilson score confidence interval (in %) for k/n."""
    if n <= 0:
        return (0.0, 100.0)
    z = 1.959963984540054
    phat = k / n
    denom = 1.0 + (z * z) / n
    center = (phat + (z * z) / (2.0 * n)) / denom
    margin = (z * math.sqrt((phat * (1.0 - phat) + (z * z) / (4.0 * n)) / n)) / denom
    return (round(max(0.0, center - margin) * 100.0, 2), round(min(1.0, center + margin) * 100.0, 2))


def run_track1_adversary(seed: int) -> dict[str, Any]:
    """Track 1: zero-trust adversary, header-independent search, & cross-host transplant."""
    cfg = CarrierConfig()
    keys = KeyBundle.from_master("palimpsest-val-track1-right")
    wrong_keys = KeyBundle.from_master("palimpsest-val-track1-wrong")
    rng = random.Random(seed)
    n_adv = 25

    wrong_key_accepts = 0
    unwatermarked_accepts = 0
    for i in range(n_adv):
        cover = _make_cluttered_text_cover(seed + i) if i % 2 else _make_smooth_cover(seed + i)
        enc = encode_staged(cover, rng.randbytes(PATH_A_PAYLOAD_BYTES), rng.randbytes(PATH_B_PAYLOAD_BYTES), keys, config=cfg)
        if decode_staged(enc.image, wrong_keys, config=cfg).ok:
            wrong_key_accepts += 1
        if decode_staged(cover, keys, config=cfg).ok:
            unwatermarked_accepts += 1

    # Over-limit RS corruption sweep (5 errs Path B, 6 errs Path A).
    over_b_accepts = 0
    over_a_accepts = 0
    n_rs = 20
    for i in range(n_rs):
        fb = bytearray(encode_path_b(rng.randbytes(PATH_B_PAYLOAD_BYTES), seq_index=0, total_chunks=1))
        for pos in rng.sample(range(PATH_B_FRAME_BYTES), PATH_B_MAX_ERRORS + 1):
            fb[pos] ^= 0xA5
        if decode_path_b(bytes(fb)).ok:
            over_b_accepts += 1

        fa = bytearray(encode_path_a(rng.randbytes(PATH_A_PAYLOAD_BYTES), link_tag=0x1234))
        for pos in rng.sample(range(PATH_A_FRAME_BYTES), PATH_A_MAX_ERRORS + 1):
            fa[pos] ^= 0x5A
        if decode_path_a(bytes(fa)).ok:
            over_a_accepts += 1

    total_adv = 2 * n_adv + 2 * n_rs
    total_fa = wrong_key_accepts + unwatermarked_accepts + over_b_accepts + over_a_accepts
    far = total_fa / total_adv

    # Header-independent candidate search recovery (corrupted magic + misaligned byte/bit offsets).
    pb_payload = b"HDR_IND_TEST!!"
    fb_ok = bytearray(encode_path_b(pb_payload, seq_index=1, total_chunks=3))
    fb_ok[0] ^= 0xFF  # destroy sync/magic byte 0
    fb_ok[1] ^= 0xAA  # destroy sync/magic byte 1
    fb_ok[12] ^= 0x33  # + 1 payload error (total 3 <= t=4)
    byte_att = decode_path_b(b"\xde\xad\xbe\xef\x11" + bytes(fb_ok), allow_fallback=True)
    bit_stream = [1, 0, 1, 1, 0] + bytes_to_bits(bytes(fb_ok)) + [0, 1]
    bit_att = search_path_b_bits(bit_stream)

    # Cross-host content-bound manifest transplant sweep (10 distinct pairs).
    n_pairs = 10
    same_host_pass = 0
    dup_host_pass = 0
    cross_host_reject = 0
    for i in range(n_pairs):
        host_a = make_synthetic_cover(seed + 500 + i * 2)
        host_b = make_synthetic_cover(seed + 500 + i * 2 + 1)
        man = f"MAN_PAIR_{i:04d}!".encode("utf-8")[:14].ljust(14, b"0")
        bulk = rng.randbytes(PATH_A_PAYLOAD_BYTES)
        enc = encode_staged(host_a, bulk, man, keys, config=cfg)
        env = attest_manifest(man, enc.image, keys.path_b_key, bulk_payload=bulk, state="A_AND_B")

        if verify_attestation(env, man, enc.image, keys.path_b_key, bulk_payload=bulk, state="A_AND_B")["ok"]:
            same_host_pass += 1
        dup_png = apply_attack(enc.image, "none")
        if verify_attestation(env, man, dup_png, keys.path_b_key, bulk_payload=bulk, state="A_AND_B")["ok"]:
            dup_host_pass += 1
        tr = verify_attestation(env, man, host_b, keys.path_b_key, bulk_payload=bulk, state="A_AND_B")
        if (not tr["ok"]) and (not tr["carrier_bound_ok"]):
            cross_host_reject += 1

    return {
        "ok": (
            far == 0.0
            and byte_att.ok
            and bit_att.ok
            and same_host_pass == n_pairs
            and dup_host_pass == n_pairs
            and cross_host_reject == n_pairs
        ),
        "adversarial_probes": total_adv,
        "false_accepts": total_fa,
        "false_accept_rate": far,
        "wrong_key_accepts": f"{wrong_key_accepts}/{n_adv}",
        "unwatermarked_accepts": f"{unwatermarked_accepts}/{n_adv}",
        "over_limit_path_b_accepts": f"{over_b_accepts}/{n_rs}",
        "over_limit_path_a_accepts": f"{over_a_accepts}/{n_rs}",
        "header_independent_byte_search": {
            "ok": byte_att.ok,
            "offset": byte_att.offset,
            "fallback_used": byte_att.fallback_used,
            "payload_match": byte_att.payload == pb_payload,
        },
        "header_independent_bit_search": {
            "ok": bit_att.ok,
            "offset": bit_att.offset,
            "fallback_used": bit_att.fallback_used,
            "payload_match": bit_att.payload == pb_payload,
        },
        "cross_host_transplant": {
            "pairs": n_pairs,
            "same_host_pass": f"{same_host_pass}/{n_pairs}",
            "duplicate_host_pass": f"{dup_host_pass}/{n_pairs}",
            "cross_host_reject": f"{cross_host_reject}/{n_pairs}",
        },
    }


def run_track2_complexity_matrix(seed: int, out_dir: Path) -> dict[str, Any]:
    """Track 2: transport, chained, geometric, & content-complexity stress matrix."""
    cfg = CarrierConfig()
    keys = KeyBundle.from_master("palimpsest-val-track2-key")
    attacks = [
        "none",
        "tiff_lossless",
        "jpeg_q95",
        "jpeg_q85",
        "jpeg_q75",
        "jpeg_q60",
        "webp_q85",
        "jpeg_q85_then_crop_5",
        "crop_5",
        "crop_10",
        "crop_resize_5",
        "crop_resize_10",
        "resize_256_512",
    ]
    strata = [
        ("smooth_low_detail", _make_smooth_cover),
        ("standard_textured", make_synthetic_cover),
        ("high_detail_text_cluttered", _make_cluttered_text_cover),
    ]
    n_per_stratum = 2
    rows: list[dict[str, Any]] = []
    bundle_dir = out_dir / "forensics_bundle"
    bundle_targets = {"jpeg_q85", "crop_10", "crop_resize_10"}

    rng = np.random.default_rng(seed + 700)
    for stratum_name, gen_fn in strata:
        samples = []
        for idx in range(n_per_stratum):
            cover = gen_fn(seed + 1000 + idx)
            bulk = rng.bytes(PATH_A_PAYLOAD_BYTES)
            manifest = rng.bytes(PATH_B_PAYLOAD_BYTES)
            enc = encode_staged(cover, bulk, manifest, keys, config=cfg)
            ps_base = run_probe_summary(cover, enc.image)
            samples.append(
                (
                    cover,
                    enc,
                    manifest,
                    bulk,
                    compute_psnr(cover, enc.image),
                    compute_ssim(cover, enc.image),
                    ps_base["content_complexity"],
                )
            )

        for attack in attacks:
            verified = 0
            bers, dec_ms, enc_ms = [], [], []
            psnrs, ssims = [], []
            fallbacks = 0
            desync_hits = 0

            for s_idx, (cover, enc, manifest, bulk, psnr_v, ssim_v, comp) in enumerate(samples):
                probe = _apply_matrix_attack(enc.image, attack)
                rep = decode_staged(probe, keys, config=cfg, allow_b_only=True)
                desync = detect_grid_desync(enc.image, probe, attack_name=attack)
                if desync["grid_desync_detected"]:
                    desync_hits += 1
                if rep.fallback_used:
                    fallbacks += 1
                if rep.ok:
                    verified += 1
                    bers.append(0.0 if rep.mode == "A_AND_B" else (80.0 / 94.0))
                else:
                    bers.append(1.0)
                dec_ms.append(rep.latency_ms)
                enc_ms.append(enc.encode_ms)
                psnrs.append(psnr_v)
                ssims.append(ssim_v)

                if stratum_name == "standard_textured" and s_idx == 0 and attack in bundle_targets:
                    ps = run_probe_summary(cover, probe)
                    att_env = attest_manifest(manifest, enc.image, keys.path_b_key, bulk_payload=bulk)
                    att_ok = verify_attestation(
                        att_env, manifest, probe, keys.path_b_key, bulk_payload=bulk
                    )["ok"]
                    export_forensic_bundle(
                        bundle_dir,
                        frame_id=f"val_{attack}_s{seed}",
                        original=enc.image,
                        attacked=probe,
                        attack_name=attack,
                        verify_report=rep,
                        probe_summary=ps,
                        manifest_signature=att_env,
                        signature_valid=bool(att_ok),
                    )

            rows.append(
                {
                    "stratum": stratum_name,
                    "attack": attack,
                    "verify_pct": round(100.0 * verified / n_per_stratum, 2),
                    "ber": round(float(np.mean(bers)), 6),
                    "psnr_db": round(float(np.mean(psnrs)), 2),
                    "ssim": round(float(np.mean(ssims)), 5),
                    "encode_ms": round(float(np.mean(enc_ms)), 2),
                    "decode_ms": round(float(np.mean(dec_ms)), 2),
                    "fallback_triggered": fallbacks,
                    "grid_desync_detected": desync_hits > 0,
                    "edge_density": comp["edge_density"],
                    "luma_entropy_bits": comp["luma_entropy_bits"],
                }
            )

    matrix_csv = out_dir / "complexity_matrix.csv"
    with matrix_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    bundle_check = inspect_bundle(bundle_dir)
    return {
        "rows": len(rows),
        "matrix_csv": str(matrix_csv),
        "bundle_inspection": bundle_check,
        "summary_by_stratum": {
            st: {
                "mean_psnr_db": round(
                    float(np.mean([r["psnr_db"] for r in rows if r["stratum"] == st])), 2
                ),
                "mean_ssim": round(
                    float(np.mean([r["ssim"] for r in rows if r["stratum"] == st])), 5
                ),
                "aligned_100pct_attacks": [
                    r["attack"]
                    for r in rows
                    if r["stratum"] == st and r["verify_pct"] == 100.0
                ],
                "failed_attacks": [
                    r["attack"]
                    for r in rows
                    if r["stratum"] == st and r["verify_pct"] == 0.0
                ],
            }
            for st, _ in strata
        },
        "desync_vs_zero_pad": {
            r["attack"]: {
                "verify_pct": r["verify_pct"],
                "grid_desync_detected": r["grid_desync_detected"],
            }
            for r in rows
            if r["stratum"] == "standard_textured"
            and r["attack"] in ("crop_5", "crop_10", "crop_resize_5", "crop_resize_10", "jpeg_q85_then_crop_5")
        },
    }


def run_track3_sanitizer_and_probe(det_seed: int, n_pairs: int) -> dict[str, Any]:
    """Track 3: forensic alpha sanitizer verification + n=160 out-of-sample naive detector."""
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        cover = make_synthetic_cover(33)

        # Clean RGBA icon with alpha==0 transparent border (must stay CLEAN & alpha==0 untouched).
        clean_rgba = np.zeros((256, 256, 4), dtype=np.uint8)
        clean_rgba[32:224, 32:224, :3] = cover[32:224, 32:224]
        clean_rgba[32:224, 32:224, 3] = 255
        clean_ico = tmp / "clean_icon.ico"
        clean_out = tmp / "clean_icon_out.ico"
        Image.fromarray(clean_rgba, mode="RGBA").save(clean_ico, format="ICO", sizes=[(256, 256)])
        rep_clean, sum_clean = sanitize_file_with_audit(clean_ico, output_path=clean_out)
        clean_out_arr = np.asarray(Image.open(clean_out).convert("RGBA"))
        alpha0_untouched = bool(np.all(clean_out_arr[:32, :32, 3] == 0))

        # Injected alpha>0 PNG with static decode-to-eval fixture (NEVER executed).
        inj_png_arr = PngLsbCarrier(use_alpha=True).embed(
            cover, encode_path_b(b"VAL_ALPHA_INJ!"), key="val-k"
        ).image
        inj_png = tmp / "inj.png"
        inj_png_out = tmp / "inj_clean.png"
        bad_script = tmp / "decode_eval_fixture.py"
        bad_script.write_text(
            "import subprocess\npayload = 'print(1)'\neval(payload)\nsubprocess.run(['echo', 'x'])\n",
            encoding="utf-8",
        )
        Image.fromarray(inj_png_arr, mode="RGBA").save(inj_png, format="PNG")
        before_bytes = inj_png.read_bytes()
        rep_inj, sum_inj = sanitize_file_with_audit(
            inj_png, output_path=inj_png_out, fixture_path=bad_script
        )
        src_untouched = inj_png.read_bytes() == before_bytes
        rep_post, _ = sanitize_file_with_audit(inj_png_out)

        # Injected alpha>0 ICO fixture.
        ico_arr = inj_png_arr[:256, :256].copy()
        rng = np.random.default_rng(77)
        ico_arr[rng.random((256, 256)) < 0.04, 3] = 254
        inj_ico = tmp / "inj.ico"
        inj_ico_out = tmp / "inj_clean.ico"
        Image.fromarray(ico_arr, mode="RGBA").save(inj_ico, format="ICO", sizes=[(256, 256)])
        rep_ico, _ = sanitize_file_with_audit(inj_ico, output_path=inj_ico_out)
        rep_ico_post, _ = sanitize_file_with_audit(inj_ico_out)

    # Out-of-sample naive LSB-parity detector probe (n_pairs = 160 -> 320 images!).
    keys = KeyBundle.from_master("palimpsest-val-detector-key")
    covers = [make_synthetic_cover(det_seed + i) for i in range(n_pairs)]
    stegos = [
        encode_staged(c, bytes(range(80)), b"DET_PROBE_V12!", keys).image for c in covers
    ]
    acc_pct = naive_detector_accuracy(covers, stegos)
    n_imgs = 2 * n_pairs
    k_hits = int(round((acc_pct / 100.0) * n_imgs))
    ci_lo, ci_hi = _wilson_ci_95(k_hits, n_imgs)

    fl_c = np.array([float(np.mean(c[..., :3].astype(np.uint8) & 1)) for c in covers])
    fl_s = np.array([float(np.mean(s[..., :3].astype(np.uint8) & 1)) for s in stegos])
    diffs = fl_c - fl_s
    diff_std = float(np.std(diffs, ddof=1))
    t_stat = float(np.mean(diffs) / (diff_std / math.sqrt(n_pairs))) if diff_std > 0 else 0.0

    return {
        "sanitizer": {
            "clean_icon_verdict": rep_clean.verdict.value,
            "clean_icon_alpha0_untouched": alpha0_untouched,
            "clean_icon_alpha0_mutations": sum_clean.alpha_zero_mutation_count,
            "injected_png_verdict": rep_inj.verdict.value,
            "injected_png_source_untouched": src_untouched,
            "injected_png_ast_findings": sum_inj.ast_findings_count,
            "injected_png_regex_findings": sum_inj.regex_findings_count,
            "injected_png_after_verdict": rep_post.verdict.value,
            "injected_ico_verdict": rep_ico.verdict.value,
            "injected_ico_after_verdict": rep_ico_post.verdict.value,
            "static_only_no_exec": True,
        },
        "naive_detector_probe": {
            "seed": det_seed,
            "pairs": n_pairs,
            "total_images": n_imgs,
            "cv2_accuracy_pct": round(acc_pct, 2),
            "wilson_95_ci_pct": [ci_lo, ci_hi],
            "mean_cover_minus_stego_lsb": round(float(np.mean(diffs)), 6),
            "paired_t_stat": round(t_stat, 4),
            "within_55pct_gate": acc_pct <= 55.0,
            "stealth_caveat": STEALTH_CAVEAT,
        },
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/4] Running Track 1: Zero-Trust Adversary & Transplant Checks...")
    track1 = run_track1_adversary(VAL_SEED)

    print("[2/4] Running Track 2: Transport, Geometric & Complexity Matrix + Forensics Bundle...")
    track2 = run_track2_complexity_matrix(VAL_SEED, OUT_DIR)

    print("[3/4] Running Track 3: Sanitizer Verification & n=160 Naive Detector Probe...")
    track3 = run_track3_sanitizer_and_probe(DET_SEED, DET_PAIRS)

    print("[4/4] Running Standard Ablation CSV & Killswitch...")
    ablation_rows = run_ablation_benchmark(
        config_path="configs/default_512.json",
        matrix_path="configs/distortion_matrix.json",
        n_frames=2,
        seed=VAL_SEED,
    )
    ablation_csv = write_ablation_csv(ablation_rows, OUT_DIR / "ablation_results.csv")
    ks = run_killswitch(n_probes=8, detector_probes=80, seed=77, promote_hybrid_ab=False)

    def _pkg_ver(name: str) -> str:
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            return "not-installed"

    elapsed_s = round(time.perf_counter() - t0, 2)
    summary: dict[str, Any] = {
        "schema_version": "1.2.0",
        "palimpsest_version": PALIMPSEST_VERSION,
        "git_commit": _git_commit(),
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "packages": {
                k: _pkg_ver(k)
                for k in ("palimpsest-codec", "numpy", "pillow", "reedsolo", "scipy", "typer", "pytest")
            },
        },
        "seeds": {
            "validation_seed": VAL_SEED,
            "detector_seed": DET_SEED,
            "detector_pairs": DET_PAIRS,
            "killswitch_seed": 77,
        },
        "locked_invariants": {
            "carrier_size": [FRAME_HEIGHT, FRAME_WIDTH],
            "path_b_struct_fmt": PATH_B_STRUCT_FMT,
            "path_b_bytes": PATH_B_FRAME_BYTES,
            "path_b_sync_magic": hex(PALIMPSEST_SYNC_MAGIC),
            "path_a_struct_fmt": PATH_A_STRUCT_FMT,
            "path_a_gross_bytes": PATH_A_FRAME_BYTES,
            "path_a_net_bytes": PATH_A_PAYLOAD_BYTES,
            "erasure_tau": ERASURE_TAU,
            "promote_hybrid_ab": False,
        },
        "track1_adversary": track1,
        "track2_complexity_matrix": track2,
        "track3_sanitizer_and_probe": track3,
        "killswitch": ks,
        "ablation_csv": str(ablation_csv),
        "ablation_rows": len(ablation_rows),
        "elapsed_seconds": elapsed_s,
    }

    summary_path = OUT_DIR / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {summary_path} in {elapsed_s:.2f}s")
    print(json.dumps({
        "track1_ok": track1["ok"],
        "far": track1["false_accept_rate"],
        "cross_host_reject": track1["cross_host_transplant"]["cross_host_reject"],
        "bundle_ok": track2["bundle_inspection"]["ok"],
        "detector_pct": track3["naive_detector_probe"]["cv2_accuracy_pct"],
        "detector_ci95": track3["naive_detector_probe"]["wilson_95_ci_pct"],
        "detector_t": track3["naive_detector_probe"]["paired_t_stat"],
        "killswitch_ok": ks["ok"],
    }, indent=2))
    return 0 if (track1["ok"] and track2["bundle_inspection"]["ok"] and ks["ok"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
