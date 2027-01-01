"""Tests for corrupted header recovery, wrong-key rejection, adapter gating, & B_ONLY fallback."""

from __future__ import annotations

import numpy as np
import pytest

from palimpsest.carriers.dct_rs import DctRsCarrier
from palimpsest.carriers.path_a_psyduck import PsyduckAdapter
from palimpsest.carriers.path_b_latent import LatentAdapter
from palimpsest.eval.ablation import make_synthetic_cover
from palimpsest.framing.codec import bytes_to_bits, decode_path_b, encode_path_b, search_path_b_bits
from palimpsest.pipeline.decoder import decode_staged
from palimpsest.pipeline.encoder import encode_staged
from palimpsest.types import (
    AdapterConfig,
    CarrierMode,
    DecoderState,
    KeyBundle,
    NotConfiguredError,
)


def test_corrupted_header_and_misaligned_bit_search() -> None:
    frame = encode_path_b(b"HDR_SEARCH_OK!", seq_index=1, total_chunks=3)
    dmg = bytearray(frame)
    dmg[0] ^= 0xFF
    dmg[1] ^= 0xAA
    dmg[10] ^= 0x55

    att = decode_path_b(b"\xde\xad\xbe\xef" + bytes(dmg), allow_fallback=True)
    assert att.ok is True
    assert att.payload == b"HDR_SEARCH_OK!"
    assert att.fallback_used is True
    assert att.offset == 4

    bitstream = [1, 0, 1, 1] + bytes_to_bits(bytes(dmg)) + [0, 0]
    att_bits = search_path_b_bits(bitstream)
    assert att_bits.ok is True
    assert att_bits.payload == b"HDR_SEARCH_OK!"
    assert att_bits.offset == 4


def test_wrong_key_and_unwatermarked_return_zero_pct() -> None:
    cover = make_synthetic_cover(33)
    keys = KeyBundle.from_master("correct-key")
    wrong = KeyBundle.from_master("incorrect-key")
    enc = encode_staged(cover, b"A" * 80, b"B" * 14, keys)

    rep_wk = decode_staged(enc.image, wrong)
    assert rep_wk.ok is False
    assert rep_wk.mode == "REJECTED"
    assert rep_wk.state == DecoderState.REJECTED
    assert rep_wk.verify_pct == 0.0

    rep_uw = decode_staged(cover, keys)
    assert rep_uw.ok is False
    assert rep_uw.mode == "REJECTED"
    assert rep_uw.verify_pct == 0.0


def test_b_only_fallback_when_path_a_fails() -> None:
    cover = make_synthetic_cover(50)
    keys = KeyBundle.from_master("b-only-master")
    # Embed ONLY Path B (simulating lost/corrupted Path A bulk payload).
    pb_carrier = DctRsCarrier(delta=28.0, block_subset="path_b")
    manifest = b"MANIFEST_ALIVE"
    pb_frame = encode_path_b(manifest, seq_index=0, total_chunks=1)
    stego_b_only = pb_carrier.embed(cover, pb_frame, key=keys.path_b_key).image

    # With allow_b_only=True -> succeeds in B_ONLY fallback mode.
    rep = decode_staged(stego_b_only, keys, allow_b_only=True)
    assert rep.ok is True
    assert rep.mode == "B_ONLY"
    assert rep.state == DecoderState.B_ONLY_FALLBACK
    assert rep.fallback_used is True
    assert rep.manifest_bytes == manifest
    assert rep.recovered_bytes is None
    assert rep.path_a_attempt is not None and rep.path_a_attempt.ok is False

    # With allow_b_only=False (strict) -> rejected.
    rep_strict = decode_staged(stego_b_only, keys, allow_b_only=False)
    assert rep_strict.ok is False
    assert rep_strict.state == DecoderState.REJECTED
    assert rep_strict.verify_pct == 0.0


def test_adapter_gating_and_guardrails() -> None:
    for d in (1, 2, 3):
        with pytest.raises(NotConfiguredError):
            PsyduckAdapter(AdapterConfig(depth=d, precision="FP32", fallback_to_baseline=False))
        fb = PsyduckAdapter(AdapterConfig(depth=d, precision="FP32", fallback_to_baseline=True))
        assert fb.effective_mode == CarrierMode.BASELINE_DCT
        assert fb.is_fallback_active is True

    with pytest.raises(ValueError, match="depth"):
        PsyduckAdapter(AdapterConfig(depth=4, precision="FP32"))
    with pytest.raises(ValueError, match="FP32"):
        PsyduckAdapter(AdapterConfig(depth=1, precision="FP16"))

    for model in ("RoSteALS", "VINE"):
        with pytest.raises(NotConfiguredError):
            LatentAdapter(AdapterConfig(model_name=model, fallback_to_baseline=False))
        fb = LatentAdapter(AdapterConfig(model_name=model, fallback_to_baseline=True))
        assert fb.effective_mode == CarrierMode.BASELINE_DCT
        assert fb.is_fallback_active is True

    with pytest.raises(ValueError, match="Unsupported latent model"):
        LatentAdapter(AdapterConfig(model_name="Unknown"))


def test_decode_corrupted_overflagged_erasures_falls_back() -> None:
    frame = encode_path_b(b"OVER_FLAG_SAFE", seq_index=0, total_chunks=1)
    dmg = bytearray(frame)
    dmg[2] ^= 0x33
    dmg[17] ^= 0xCC
    # Flag 12 positions (< tau) even though parity is only 8 bytes.
    confs = [0.0 if i < 12 else 1.0 for i in range(len(frame))]
    att = decode_path_b(bytes(dmg), confs, allow_fallback=True)
    assert att.ok is True
    assert att.payload == b"OVER_FLAG_SAFE"
    assert att.fallback_used is True


def test_cli_encode_decode_smoke(tmp_path: np.ndarray | object) -> None:
    from pathlib import Path
    from typer.testing import CliRunner

    from palimpsest.cli import app

    runner = CliRunner()
    out_png = Path(str(tmp_path)) / "stego.png"
    r_enc = runner.invoke(
        app,
        [
            "encode",
            "--out",
            str(out_png),
            "--payload",
            "hello-palimpsest-v1",
            "--manifest",
            "man-v1.2",
            "--key",
            "cli-secret",
        ],
    )
    assert r_enc.exit_code == 0, r_enc.output
    assert out_png.is_file()

    r_dec = runner.invoke(
        app,
        ["decode", "--in", str(out_png), "--key", "cli-secret", "--json"],
    )
    assert r_dec.exit_code == 0, r_dec.output
    assert '"mode": "A_AND_B"' in r_dec.output
    assert '"verify_pct": 100.0' in r_dec.output
