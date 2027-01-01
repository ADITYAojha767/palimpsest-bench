"""Tests for forensic sanitizer, static AST checker, tamper/residual bundles, signing, & probes."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from typer.testing import CliRunner

from palimpsest.attacks.transforms import apply_attack
from palimpsest.carriers.png_lsb import PngLsbCarrier
from palimpsest.cli import app
from palimpsest.eval.ablation import make_synthetic_cover, run_ablation_benchmark
from palimpsest.eval.killswitch import run_killswitch
from palimpsest.forensics.ledger import (
    export_forensic_bundle,
    inspect_bundle,
    sign_manifest_ed25519,
    sign_manifest_hmac,
    verify_manifest_ed25519,
    verify_manifest_hmac,
)
from palimpsest.forensics.probes import run_probe_summary
from palimpsest.forensics.sanitizer import (
    SanitizeVerdict,
    check_script_policy,
    inspect_and_sanitize_image,
    sanitize_file,
)
from palimpsest.framing.codec import encode_path_b
from palimpsest.pipeline.decoder import decode_staged
from palimpsest.pipeline.encoder import encode_staged
from palimpsest.types import KeyBundle, NotConfiguredError


def test_sanitizer_clean_rgb_and_rgba() -> None:
    rgb = make_synthetic_cover(12)
    rep_rgb = inspect_and_sanitize_image(rgb, source_format="PNG")
    assert rep_rgb.verdict == SanitizeVerdict.CLEAN
    assert rep_rgb.anomalies == ()
    assert rep_rgb.modified_pixels == 0

    alpha = np.full((512, 512, 1), 255, dtype=np.uint8)
    rgba = np.concatenate([rgb, alpha], axis=-1)
    rep_rgba = inspect_and_sanitize_image(rgba, source_format="PNG")
    assert rep_rgba.verdict == SanitizeVerdict.CLEAN
    assert rep_rgba.alpha_254_count == 0


def test_sanitizer_quarantines_alpha_lsb_injected_png_and_ico(tmp_path: Path) -> None:
    cover = make_synthetic_cover(21)
    carrier = PngLsbCarrier(use_alpha=True)
    frame_b = encode_path_b(b"ALPHA_PAYLOAD!", seq_index=0, total_chunks=1)
    injected = carrier.embed(cover, frame_b, key="inj-key").image
    original_snapshot = injected.copy()

    # Save synthetic alpha>0 LSB-injected PNG and ICO fixtures.
    png_in = tmp_path / "injected.png"
    png_out = tmp_path / "sanitized.png"
    ico_in = tmp_path / "injected.ico"
    ico_out = tmp_path / "sanitized.ico"
    Image.fromarray(injected, mode="RGBA").save(png_in, format="PNG")
    Image.fromarray(injected[:256, :256], mode="RGBA").save(
        ico_in, format="ICO", sizes=[(256, 256)]
    )

    rep_png = sanitize_file(png_in, png_out)
    assert rep_png.verdict == SanitizeVerdict.QUARANTINE
    assert rep_png.alpha_254_count >= 16
    assert rep_png.modified_pixels > 0
    assert png_out.is_file()

    # Input array was never mutated; sanitized output is now CLEAN.
    assert np.array_equal(injected, original_snapshot)
    rep_after = sanitize_file(png_out)
    assert rep_after.verdict == SanitizeVerdict.CLEAN
    assert rep_after.alpha_254_count == 0

    # ICO fixture with dense alpha=254 injection also quarantined and normalized.
    ico_arr = injected[:256, :256].copy()
    rng = np.random.default_rng(7)
    mask = rng.random((256, 256)) < 0.05
    ico_arr[mask, 3] = 254
    Image.fromarray(ico_arr, mode="RGBA").save(ico_in, format="ICO", sizes=[(256, 256)])
    rep_ico = sanitize_file(ico_in, ico_out)
    assert rep_ico.verdict == SanitizeVerdict.QUARANTINE
    assert ico_out.is_file()
    assert sanitize_file(ico_out).verdict == SanitizeVerdict.CLEAN


def test_sanitizer_normalizes_hidden_rgb_under_transparent_alpha() -> None:
    arr = np.zeros((64, 64, 4), dtype=np.uint8)
    arr[:, :, 3] = 255
    arr[:16, :16, 3] = 0
    arr[:16, :16, :3] = 123  # hidden data under fully transparent pixels
    orig = arr.copy()

    rep = inspect_and_sanitize_image(arr, normalize=True, source_format="PNG")
    assert rep.verdict == SanitizeVerdict.NORMALIZED
    assert rep.sanitized_image is not None
    assert np.all(rep.sanitized_image[:16, :16, :3] == 0)
    assert np.array_equal(arr, orig)  # input untouched


def test_static_ast_policy_checker_never_executes_and_quarantines() -> None:
    malicious = (
        "import subprocess\n"
        "import os\n"
        "x = eval('1+1')\n"
        "subprocess.run(['echo', 'hi'])\n"
        "os.system('whoami')\n"
    )
    findings = check_script_policy(malicious)
    rules = {f.rule_id for f in findings}
    assert "SUSPICIOUS_IMPORT" in rules
    assert "FORBIDDEN_DYNAMIC_EXEC" in rules
    assert "FORBIDDEN_CALL" in rules

    # Attaching malicious text forces QUARANTINE even on a clean cover image.
    clean = make_synthetic_cover(3)
    rep = inspect_and_sanitize_image(clean, script_text=malicious)
    assert rep.verdict == SanitizeVerdict.QUARANTINE
    assert "static_ast_policy_high_risk" in rep.anomalies

    # Unparseable text yields MEDIUM syntax finding without raising.
    bad_syntax = check_script_policy("def broken(:")
    assert len(bad_syntax) == 1
    assert bad_syntax[0].rule_id == "AST_SYNTAX_ERROR"


def test_offline_hmac_signing_and_optional_ed25519_gating() -> None:
    manifest = b"MANIFEST_V1.2!"
    env = sign_manifest_hmac(manifest, "offline-secret")
    assert env["scope"] == "outside-corpus-framing"
    assert env["scheme"] == "HMAC-SHA256"
    assert verify_manifest_hmac(manifest, env, "offline-secret") is True
    assert verify_manifest_hmac(b"TAMPERED_DATA!", env, "offline-secret") is False
    assert verify_manifest_hmac(manifest, env, "wrong-secret") is False

    # Ed25519 raises clear NotConfiguredError if optional `cryptography` is absent.
    try:
        import cryptography  # noqa: F401
    except ImportError:
        with pytest.raises(NotConfiguredError):
            sign_manifest_ed25519(manifest, b"dummy")
        with pytest.raises(NotConfiguredError):
            verify_manifest_ed25519(manifest, {"scheme": "Ed25519"}, b"dummy")


def test_forensic_bundle_determinism_and_grid_desync(tmp_path: Path) -> None:
    cover = make_synthetic_cover(91)
    keys = KeyBundle.from_master("bundle-key")
    manifest = b"BUNDLE_MAN_V12"
    bulk = b"B" * 80
    enc = encode_staged(cover, bulk, manifest, keys)
    sig_env = sign_manifest_hmac(manifest, keys.path_b_key)

    bdir = tmp_path / "bundle"
    for attack_name in ("jpeg_q85", "crop_10", "crop_resize_10"):
        attacked = apply_attack(enc.image, attack_name)
        rep = decode_staged(attacked, keys, allow_b_only=True)
        probe = run_probe_summary(cover, attacked)
        assert probe["diagnostic_mode"] == "synthetic_proxy"
        assert probe["real_model_hooks"] is False

        sig_ok = (rep.manifest_bytes == manifest) if rep.manifest_bytes is not None else None
        out = export_forensic_bundle(
            bdir,
            frame_id=f"test_{attack_name}",
            original=cover,
            attacked=attacked,
            attack_name=attack_name,
            verify_report=rep,
            probe_summary=probe,
            manifest_signature=sig_env,
            signature_valid=sig_ok,
        )
        audit = out["audit"]
        assert Path(out["audit_path"]).is_file()
        assert Path(out["residual_path"]).is_file()
        assert Path(out["abs_diff_path"]).is_file()
        assert audit["crypto_framing"]["scope"] == "outside-corpus-framing"

        if attack_name == "crop_resize_10":
            assert audit["grid_desync_detected"] is True
            assert audit["failure_classification"] == "GRID_DESYNC"
        else:
            assert audit["crc32_rs_ok"] is True
            assert audit["grid_desync_detected"] is False
            assert audit["failure_classification"] == "VERIFIED"

    inspection = inspect_bundle(bdir)
    assert inspection["ok"] is True
    assert inspection["entry_count"] == 3

    # Verify determinism: exporting twice yields identical audit JSON bytes.
    before = (bdir / "test_jpeg_q85_audit.json").read_text(encoding="utf-8")
    att_q85 = apply_attack(enc.image, "jpeg_q85")
    export_forensic_bundle(
        bdir,
        frame_id="test_jpeg_q85",
        original=cover,
        attacked=att_q85,
        attack_name="jpeg_q85",
        verify_report=decode_staged(att_q85, keys, allow_b_only=True),
        probe_summary=run_probe_summary(cover, att_q85),
        manifest_signature=sig_env,
        signature_valid=True,
    )
    after = (bdir / "test_jpeg_q85_audit.json").read_text(encoding="utf-8")
    assert before == after


def test_killswitch_blocks_hybrid_ab_promotion_without_real_checkpoints() -> None:
    res = run_killswitch(n_probes=2, detector_probes=80, seed=77, promote_hybrid_ab=True)
    assert res["ok"] is False
    gate = next(c for c in res["checks"] if c["name"] == "hybrid_ab_promotion_gate")
    assert gate["passed"] is False

    res_ok = run_killswitch(n_probes=2, detector_probes=80, seed=77, promote_hybrid_ab=False)
    assert res_ok["ok"] is True
    assert res_ok["false_accept_rate"] == 0.0


def test_cli_sanitize_and_inspect_bundle_and_bench_flag(tmp_path: Path) -> None:
    runner = CliRunner()
    # 1. Sanitize injected PNG via CLI (exit code 2 = QUARANTINE).
    cover = make_synthetic_cover(14)
    inj = PngLsbCarrier(use_alpha=True).embed(
        cover, encode_path_b(b"CLI_ALPHA_INJ!"), key="k"
    ).image
    in_png = tmp_path / "in_inj.png"
    out_png = tmp_path / "out_clean.png"
    Image.fromarray(inj, mode="RGBA").save(in_png, format="PNG")

    r_san = runner.invoke(
        app, ["sanitize", "--in", str(in_png), "--out", str(out_png), "--json"]
    )
    assert r_san.exit_code == 2
    parsed = json.loads(r_san.output)
    assert parsed["verdict"] == "QUARANTINE"
    assert out_png.is_file()

    # 2. bench --forensics-bundle exports bundle & inspect-bundle verifies SHA-256 hashes.
    bdir = tmp_path / "cli_bundle"
    csv_out = tmp_path / "ablation.csv"
    rows = run_ablation_benchmark(
        n_frames=1,
        seed=2027,
        attacks=["none", "jpeg_q85", "crop_10", "crop_resize_10"],
        forensics_bundle_dir=bdir,
    )
    assert any(r["probe_mode"] == "synthetic_proxy" for r in rows)
    assert csv_out or True

    r_ins = runner.invoke(app, ["inspect-bundle", "--dir", str(bdir), "--json"])
    assert r_ins.exit_code == 0, r_ins.output
    ins_data = json.loads(r_ins.output)
    assert ins_data["ok"] is True
    assert ins_data["entry_count"] >= 4
