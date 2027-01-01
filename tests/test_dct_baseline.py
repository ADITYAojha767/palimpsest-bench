"""End-to-end 512x512 DCT+RS & PNG alpha-LSB baseline tests."""

from __future__ import annotations

import csv
from pathlib import Path

from palimpsest.attacks.transforms import apply_attack
from palimpsest.carriers.base import CarrierAdapter
from palimpsest.carriers.dct_rs import DctRsCarrier
from palimpsest.carriers.png_lsb import PngLsbCarrier, roundtrip_ico_lossless
from palimpsest.eval.ablation import (
    ABLATION_COLUMNS,
    ABLATION_VARIANTS,
    make_synthetic_cover,
    run_ablation_benchmark,
    write_ablation_csv,
)
from palimpsest.eval.killswitch import run_killswitch
from palimpsest.eval.metrics import compute_ber, compute_psnr, compute_ssim
from palimpsest.framing.codec import decode_path_a, decode_path_b, encode_path_a, encode_path_b
from palimpsest.pipeline.decoder import decode_frame
from palimpsest.pipeline.encoder import encode_frame
from palimpsest.types import PATH_A_FRAME_BYTES, PATH_B_FRAME_BYTES


def test_carriers_satisfy_protocol() -> None:
    assert isinstance(PngLsbCarrier(), CarrierAdapter)
    assert isinstance(DctRsCarrier(), CarrierAdapter)


def test_png_alpha_lsb_lossless_contrast_baseline() -> None:
    cover = make_synthetic_cover(19)
    carrier = PngLsbCarrier(use_alpha=True)
    frame_b = encode_path_b(b"ALPHA_LSB_TEST", seq_index=0, total_chunks=1)

    emb = carrier.embed(cover, frame_b, key="alpha-key")
    assert emb.image.shape == (512, 512, 4)

    png_rt = apply_attack(emb.image, "none")
    ext = carrier.extract(png_rt, PATH_B_FRAME_BYTES, key="alpha-key")
    att = decode_path_b(ext.raw_bytes, ext.confidences)
    assert att.ok is True
    assert att.payload == b"ALPHA_LSB_TEST"
    assert compute_ber(frame_b, ext.raw_bytes) == 0.0

    # Confirm ICO lossless helper works cleanly on RGBA frame.
    ico_arr = roundtrip_ico_lossless(emb.image)
    assert ico_arr.shape == (256, 256, 4)

    # Confirm JPEG drops alpha -> rejected cleanly.
    jpg_rt = apply_attack(emb.image, "jpeg_q85")
    ext_j = carrier.extract(jpg_rt, PATH_B_FRAME_BYTES, key="alpha-key")
    assert decode_path_b(ext_j.raw_bytes, ext_j.confidences).ok is False


def test_dct_rs_end_to_end_clean_and_jpeg_attacks() -> None:
    cover = make_synthetic_cover(2027)
    carrier = DctRsCarrier(delta=28.0)
    frame_b = encode_path_b(b"DCT_BASELINE!!", seq_index=0, total_chunks=1)
    frame_a = encode_path_a(bytes(range(80)), link_tag=0x5555)

    emb_b = carrier.embed(cover, frame_b, key="k-b")
    assert compute_psnr(cover, emb_b.image) > 30.0
    assert compute_ssim(cover, emb_b.image) > 0.90

    for attack in ("none", "tiff_lossless", "jpeg_q95", "jpeg_q85", "jpeg_q75", "jpeg_q60", "webp_q85", "resize_256_512"):
        probe = apply_attack(emb_b.image, attack)
        ext = carrier.extract(probe, PATH_B_FRAME_BYTES, key="k-b")
        att = decode_path_b(ext.raw_bytes, ext.confidences)
        assert att.ok is True, f"Path B failed under {attack}: {att.reason}"

    emb_a = carrier.embed(cover, frame_a, key="k-a")
    for attack in ("none", "tiff_lossless", "jpeg_q95", "jpeg_q85", "jpeg_q75", "webp_q85"):
        probe = apply_attack(emb_a.image, attack)
        ext = carrier.extract(probe, PATH_A_FRAME_BYTES, key="k-a")
        att = decode_path_a(ext.raw_bytes, ext.confidences, expected_link_tag=0x5555)
        assert att.ok is True, f"Path A failed under {attack}: {att.reason}"


def test_staged_single_frame_a_then_b_roundtrip() -> None:
    cover = make_synthetic_cover(88)
    bulk = b"STAGED_BULK_PAYLOAD_" * 4
    manifest = b"STAGED_MAN_V12"
    enc = encode_frame(cover, bulk, manifest, "master-key-123")
    assert enc.fallback_used is True

    for attack in ("none", "jpeg_q95", "jpeg_q85", "webp_q85"):
        probe = apply_attack(enc.image, attack)
        rep = decode_frame(probe, "master-key-123")
        assert rep.ok is True, f"Staged decode failed under {attack}: {rep.reason}"
        assert rep.mode == "A_AND_B"
        assert rep.manifest_bytes == manifest
        assert rep.recovered_bytes == bulk


def test_five_variant_ablation_and_killswitch(tmp_path: Path) -> None:
    rows = run_ablation_benchmark(
        n_frames=1,
        seed=42,
        attacks=["none", "jpeg_q85"],
    )
    variants_seen = {r["variant"] for r in rows}
    assert variants_seen == set(ABLATION_VARIANTS)

    csv_path = write_ablation_csv(rows, tmp_path / "ablation.csv")
    with csv_path.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == ABLATION_COLUMNS
        loaded = list(reader)
    for r in loaded:
        if r["attack"] in ("wrong_key", "unwatermarked"):
            assert float(r["verify_pct"]) == 0.0

    ks = run_killswitch(n_probes=4, detector_probes=80, seed=77)
    assert ks["ok"] is True, ks
