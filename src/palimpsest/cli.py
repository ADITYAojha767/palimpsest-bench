"""Typer CLI entrypoint for palimpsest-codec (`encode`, `decode`, `bench`, `killswitch`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
import typer
from PIL import Image

from palimpsest.attacks.transforms import apply_attack
from palimpsest.eval.ablation import (
    make_synthetic_cover,
    run_ablation_benchmark,
    write_ablation_csv,
)
from palimpsest.eval.killswitch import run_killswitch
from palimpsest.forensics.alpha_sanitizer import sanitize_file_with_audit
from palimpsest.forensics.ledger import export_forensic_bundle, inspect_bundle
from palimpsest.forensics.probes import run_probe_summary
from palimpsest.forensics.provenance import (
    attest_manifest,
    classify_outcome,
    verify_attestation,
)
from palimpsest.forensics.sanitizer import SanitizeVerdict
from palimpsest.pipeline.decoder import decode_frame, decode_staged
from palimpsest.pipeline.encoder import encode_frame, encode_staged
from palimpsest.types import AdapterConfig, CarrierConfig, FRAME_HEIGHT, FRAME_WIDTH, KeyBundle

app = typer.Typer(
    name="palimpsest",
    help="Palimpsest / palimpsest-codec v1.2 framed steganography CLI.",
    no_args_is_help=True,
)


def _load_512_image(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        if rgb.size != (FRAME_WIDTH, FRAME_HEIGHT):
            raise typer.BadParameter(
                f"Expected 512x512 image, got {rgb.size} in {path}"
            )
        return np.asarray(rgb, dtype=np.uint8)


@app.command("encode")
def cmd_encode(
    out: Path = typer.Option(..., "--out", help="Output lossless PNG/TIFF path."),
    payload: str = typer.Option(..., "--payload", help="UTF-8 bulk payload (<=80B)."),
    manifest: str = typer.Option("palimpsest-v1", "--manifest", help="UTF-8 manifest (<=14B)."),
    key: str = typer.Option(..., "--key", help="Master secret key."),
    input_path: Optional[Path] = typer.Option(
        None, "--in", help="Optional 512x512 cover image; generates synthetic frame if omitted."
    ),
    config: Optional[Path] = typer.Option(
        None, "--config", help="Optional JSON carrier config (configs/default_512.json)."
    ),
    weights_path: Optional[Path] = typer.Option(
        None,
        "--weights-path",
        help="Optional external ML checkpoint path (falls back cleanly to BASELINE_DCT when absent).",
    ),
    seed: int = typer.Option(2027, "--seed", help="Seed when generating synthetic cover."),
) -> None:
    """Embed staged Path A (96B) then Path B (32B) into a single 512x512 frame."""
    cfg = CarrierConfig.from_json(config) if config else CarrierConfig()
    cover = _load_512_image(input_path) if input_path else make_synthetic_cover(seed)
    pa_cfg = AdapterConfig(
        weights_path=weights_path,
        depth=cfg.psyduck_depth,
        precision=cfg.psyduck_precision,
        fallback_to_baseline=True,
    )
    pb_cfg = AdapterConfig(
        weights_path=weights_path,
        model_name=cfg.latent_model,
        fallback_to_baseline=True,
    )
    res = encode_frame(
        cover,
        payload.encode("utf-8"),
        manifest.encode("utf-8"),
        key,
        config=cfg,
        path_a_config=pa_cfg,
        path_b_config=pb_cfg,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    fmt = "TIFF" if out.suffix.lower() in (".tif", ".tiff") else "PNG"
    Image.fromarray(res.image, mode="RGB").save(out, format=fmt)
    typer.echo(
        json.dumps(
            {
                "output": str(out),
                "format": fmt,
                "path_a_bytes": len(res.path_a_frame),
                "path_b_bytes": len(res.path_b_frame),
                "effective_path_a_mode": res.effective_path_a_mode,
                "effective_path_b_mode": res.effective_path_b_mode,
                "fallback_used": res.fallback_used,
                "encode_ms": round(res.encode_ms, 2),
            },
            indent=2,
        )
    )


@app.command("decode")
def cmd_decode(
    input_path: Path = typer.Option(..., "--in", help="Input 512x512 image path."),
    key: str = typer.Option(..., "--key", help="Master secret key."),
    allow_b_only: bool = typer.Option(
        True, "--allow-b-only/--strict", help="Allow B_ONLY manifest fallback if Path A fails."
    ),
    config: Optional[Path] = typer.Option(None, "--config", help="Optional JSON carrier config."),
    weights_path: Optional[Path] = typer.Option(
        None,
        "--weights-path",
        help="Optional external ML checkpoint path (falls back cleanly to B_ONLY / BASELINE_DCT when absent).",
    ),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Decode a staged A+B 512x512 frame with erasure safety and B_ONLY fallback."""
    cfg = CarrierConfig.from_json(config) if config else CarrierConfig()
    img = _load_512_image(input_path)
    pa_cfg = AdapterConfig(
        weights_path=weights_path,
        depth=cfg.psyduck_depth,
        precision=cfg.psyduck_precision,
        fallback_to_baseline=True,
    )
    pb_cfg = AdapterConfig(
        weights_path=weights_path,
        model_name=cfg.latent_model,
        fallback_to_baseline=True,
    )
    rep = decode_frame(
        img,
        key,
        config=cfg,
        allow_b_only=allow_b_only,
        path_a_config=pa_cfg,
        path_b_config=pb_cfg,
    )
    if as_json:
        typer.echo(
            json.dumps(
                {
                    "ok": rep.ok,
                    "mode": rep.mode,
                    "state": rep.state.value,
                    "verify_pct": rep.verify_pct,
                    "manifest_hex": rep.manifest_bytes.hex() if rep.manifest_bytes else None,
                    "payload_hex": rep.recovered_bytes.hex() if rep.recovered_bytes else None,
                    "fallback_used": rep.fallback_used,
                    "erasure_count": rep.erasure_count,
                    "latency_ms": round(rep.latency_ms, 2),
                    "net_goodput_bps": round(rep.net_goodput_bps, 1),
                    "transitions": list(rep.transitions),
                    "reason": rep.reason,
                },
                indent=2,
            )
        )
    else:
        status = "OK" if rep.ok else "REJECTED"
        typer.echo(
            f"[{status}] mode={rep.mode} state={rep.state.value} "
            f"verify_pct={rep.verify_pct:.1f}% fallback={rep.fallback_used} "
            f"latency_ms={rep.latency_ms:.2f} reason={rep.reason}"
        )
    raise typer.Exit(code=0 if rep.ok else 1)


@app.command("bench")
def cmd_bench(
    output: Path = typer.Option(
        Path("artifacts/ablation_results.csv"),
        "--output",
        help="Destination CSV path.",
    ),
    config: Optional[Path] = typer.Option(
        Path("configs/default_512.json"), "--config", help="Carrier config JSON."
    ),
    matrix: Optional[Path] = typer.Option(
        Path("configs/distortion_matrix.json"), "--matrix", help="Distortion matrix JSON."
    ),
    frames: int = typer.Option(3, "--frames", help="Frames per condition."),
    seed: int = typer.Option(2027, "--seed", help="Deterministic RNG seed."),
    forensics_bundle: Optional[Path] = typer.Option(
        None,
        "--forensics-bundle",
        help="Optional directory to export forensic audit JSON + residual PNG bundles.",
    ),
) -> None:
    """Run the 5-variant v1.2 ablation benchmark and write CSV output."""
    cfg_arg = config if (config and config.is_file()) else None
    mat_arg = matrix if (matrix and matrix.is_file()) else None
    rows = run_ablation_benchmark(
        config_path=cfg_arg,
        matrix_path=mat_arg,
        n_frames=frames,
        seed=seed,
        forensics_bundle_dir=forensics_bundle,
    )
    out_path = write_ablation_csv(rows, output)
    typer.echo(f"Wrote {len(rows)} benchmark rows to {out_path}")
    if forensics_bundle is not None:
        typer.echo(f"Exported forensic bundles to {forensics_bundle}")
    typer.echo(
        f"{'variant':<22} {'frame':<14} {'attack':<15} "
        f"{'verify%':>8} {'ber':>9} {'psnr':>7} {'ssim':>7}"
    )
    for row in rows:
        typer.echo(
            f"{row['variant']:<22} {row['frame_type']:<14} {row['attack']:<15} "
            f"{row['verify_pct']:>8} {row['ber']:>9} {row['psnr_db']:>7} {row['ssim']:>7}"
        )


@app.command("sanitize")
def cmd_sanitize(
    input_path: Path = typer.Option(..., "--in", help="Input PNG/ICO/TIFF image path."),
    output_path: Optional[Path] = typer.Option(
        None, "--out", help="Optional path to write clean normalized copy."
    ),
    script_path: Optional[Path] = typer.Option(
        None, "--script", help="Optional manifest/script fixture for static AST/regex/schema scan."
    ),
    audit_json: Optional[Path] = typer.Option(
        None, "--audit-json", help="Optional path to write forensic sanitize audit JSON."
    ),
    residual_out: Optional[Path] = typer.Option(
        None, "--residual-out", help="Optional path to write amplified sanitize residual PNG."
    ),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON report."),
) -> None:
    """Inspect ICO/PNG alpha-LSB anomalies and emit a sanitized copy (static checks only)."""
    rep, summary = sanitize_file_with_audit(
        input_path,
        output_path=output_path,
        fixture_path=script_path,
        audit_json_path=audit_json,
        residual_png_path=residual_out,
    )
    if as_json:
        data = rep.to_dict()
        data["alpha_audit"] = {
            "alpha_zero_mutation_count": summary.alpha_zero_mutation_count,
            "alpha_zero_mutation_ratio": summary.alpha_zero_mutation_ratio,
            "alpha_gt_zero_partial_count": summary.alpha_gt_zero_partial_count,
            "alpha_254_count": summary.alpha_254_count,
            "regex_findings_count": summary.regex_findings_count,
            "schema_findings_count": summary.schema_findings_count,
            "ast_findings_count": summary.ast_findings_count,
        }
        typer.echo(json.dumps(data, indent=2))
    else:
        typer.echo(
            f"[{rep.verdict.value}] format={rep.source_format} "
            f"alpha_254={rep.alpha_254_count} entropy={rep.alpha_lsb_entropy:.4f} "
            f"modified_pixels={rep.modified_pixels} anomalies={list(rep.anomalies)}"
        )
    raise typer.Exit(code=2 if rep.verdict == SanitizeVerdict.QUARANTINE else 0)


@app.command("attest")
def cmd_attest(
    mode: str = typer.Option("sign", "--mode", help="Operation mode: 'sign' or 'verify'."),
    input_path: Path = typer.Option(..., "--in", help="512x512 carrier image path."),
    manifest: str = typer.Option(..., "--manifest", help="UTF-8 manifest string."),
    key: str = typer.Option(..., "--key", help="Offline attestation secret key."),
    payload: Optional[str] = typer.Option(None, "--payload", help="Optional UTF-8 bulk payload."),
    attestation_path: Optional[Path] = typer.Option(
        None, "--attestation", help="Attestation JSON path (output for sign, input for verify)."
    ),
    state: str = typer.Option("A_AND_B", "--state", help="Decoder state label."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Create or verify an offline content-bound manifest attestation (outside-corpus framing)."""
    img = _load_512_image(input_path)
    manifest_b = manifest.encode("utf-8")
    payload_b = payload.encode("utf-8") if payload is not None else None

    if mode == "sign":
        env = attest_manifest(manifest_b, img, key, bulk_payload=payload_b, state=state)
        if attestation_path is not None:
            attestation_path.parent.mkdir(parents=True, exist_ok=True)
            attestation_path.write_text(json.dumps(env, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        typer.echo(json.dumps(env, indent=2))
        raise typer.Exit(code=0)

    if mode == "verify":
        if attestation_path is None or not attestation_path.is_file():
            raise typer.BadParameter("--attestation must point to an existing JSON file for verify")
        env = json.loads(attestation_path.read_text(encoding="utf-8"))
        res = verify_attestation(env, manifest_b, img, key, bulk_payload=payload_b, state=state)
        if as_json:
            typer.echo(json.dumps(res, indent=2))
        else:
            status = "OK" if res["ok"] else "REJECTED"
            typer.echo(
                f"[{status}] classification={res['classification']} "
                f"carrier_bound_ok={res['carrier_bound_ok']} reason={res['reason']}"
            )
        raise typer.Exit(code=0 if res["ok"] else 1)

    raise typer.BadParameter(f"Unknown --mode '{mode}'; expected 'sign' or 'verify'")


@app.command("edit-matrix")
def cmd_edit_matrix(
    seed: int = typer.Option(2027, "--seed", help="Deterministic seed."),
    output: Optional[Path] = typer.Option(
        None, "--output", help="Optional JSON report path."
    ),
    bundle_dir: Optional[Path] = typer.Option(
        None, "--bundle-dir", help="Optional directory to emit residual bundles."
    ),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Run a fast, deterministic 4-class transport-vs-edit forensic matrix."""
    cfg = CarrierConfig()
    keys = KeyBundle.from_master("palimpsest-edit-matrix-key")
    cover = make_synthetic_cover(seed)
    other_cover = make_synthetic_cover(seed + 101)
    manifest = b"EDIT_MAT_V1.2!"
    bulk = b"M" * 80
    enc = encode_staged(cover, bulk, manifest, keys, config=cfg)
    att_env = attest_manifest(manifest, enc.image, keys.path_b_key, bulk_payload=bulk)

    # Construct 4 canonical fixtures cleanly.
    local_edit = enc.image.copy()
    local_edit[180:276, 180:276, :] = 255 - local_edit[180:276, 180:276, :]

    cases = [
        ("none", enc.image, enc.image),
        ("jpeg_q85", apply_attack(enc.image, "jpeg_q85"), enc.image),
        ("crop_resize_10", apply_attack(enc.image, "crop_resize_10"), enc.image),
        ("local_edit_patch", local_edit, enc.image),
        ("transplant", other_cover, other_cover),
    ]

    entries: list[dict[str, object]] = []
    for name, probe, att_img in cases:
        rep = decode_staged(probe, keys, config=cfg, allow_b_only=True)
        att_res = verify_attestation(att_env, manifest, att_img, keys.path_b_key, bulk_payload=bulk)
        ps = run_probe_summary(cover, probe)
        outcome = classify_outcome(
            attack_name=name,
            grid_desync=("crop_resize" in name),
            attestation_result=(att_res if name == "transplant" else None),
            original=enc.image,
            attacked=probe,
        )
        if bundle_dir is not None:
            export_forensic_bundle(
                bundle_dir,
                frame_id=f"edit_{name}_s{seed}",
                original=enc.image,
                attacked=probe,
                attack_name=name,
                verify_report=rep,
                probe_summary=ps,
                manifest_signature=att_env,
                signature_valid=bool(att_res["ok"]),
            )
        entries.append(
            {
                "case": name,
                "decode_ok": rep.ok,
                "mode": rep.mode,
                "attestation_ok": bool(att_res["ok"]),
                "outcome_taxonomy": outcome,
                "low_to_high_ratio": ps["low_vs_high_freq_drift"]["low_to_high_ratio"],
            }
        )

    payload = {"seed": seed, "entries": entries}
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    if as_json:
        typer.echo(json.dumps(payload, indent=2))
    else:
        for e in entries:
            typer.echo(
                f"  {str(e['case']):<18} decode_ok={str(e['decode_ok']):<5} "
                f"attest_ok={str(e['attestation_ok']):<5} outcome={e['outcome_taxonomy']}"
            )


@app.command("inspect-bundle")
def cmd_inspect_bundle(
    bundle_dir: Path = typer.Option(..., "--dir", help="Forensic bundle directory."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON verification output."),
) -> None:
    """Verify SHA-256 hashes and audit metadata in a forensic residual bundle."""
    report = inspect_bundle(bundle_dir)
    if as_json:
        typer.echo(json.dumps(report, indent=2))
    else:
        status = "OK" if report["ok"] else "FAIL"
        typer.echo(f"[{status}] bundle={report['bundle_dir']} entries={report['entry_count']}")
        for e in report["entries"]:
            typer.echo(
                f"  - {e['frame_id']}: attack={e['attack']} ok={e['ok']} "
                f"desync={e['grid_desync_detected']} class={e['failure_classification']}"
            )
    raise typer.Exit(code=0 if report["ok"] else 1)


@app.command("killswitch")
def cmd_killswitch(
    probes: int = typer.Option(8, "--probes", help="Synthetic probe images per functional gate."),
    detector_probes: int = typer.Option(
        80, "--detector-probes", help="Cover/stego pairs for <=55% naive detector gate."
    ),
    seed: int = typer.Option(77, "--seed", help="RNG seed."),
    promote_hybrid_ab: bool = typer.Option(
        False, "--promote-hybrid-ab", help="Test HYBRID_AB promotion gate (fails without real checkpoint metrics)."
    ),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Run automated pass/fail killswitch gates against DCT+RS & <=55% detector."""
    result = run_killswitch(
        n_probes=probes,
        detector_probes=detector_probes,
        seed=seed,
        promote_hybrid_ab=promote_hybrid_ab,
    )
    if as_json:
        typer.echo(json.dumps(result, indent=2))
    else:
        status = "PASS" if result["ok"] else "FAIL"
        typer.echo(f"palimpsest v1.2 killswitch: {status}")
        for chk in result["checks"]:
            mark = "PASS" if chk["passed"] else "FAIL"
            typer.echo(f"  [{mark}] {chk['name']}: {chk['detail']}")
    raise typer.Exit(code=0 if result["ok"] else 1)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
