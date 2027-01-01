"""DFIR alpha-channel sanitizer with AST, regex, and JSON-schema static checks.

Strictly static inspection only: decoded payloads, manifests, and script fixtures
are NEVER executed, ``eval()``-ed, or ``exec()``-ed.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from palimpsest.forensics.ledger import build_residual_image
from palimpsest.forensics.sanitizer import (
    PolicyFinding,
    SanitizeReport,
    SanitizeVerdict,
    check_script_policy,
    inspect_and_sanitize_image,
)

# Decode-to-execution regex rules (static pattern matching on fixtures ONLY).
_REGEX_RULES: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    (
        "REGEX_DYNAMIC_EVAL_EXEC",
        "HIGH",
        re.compile(r"\b(?:eval|exec|__import__)\s*\(", re.IGNORECASE),
    ),
    (
        "REGEX_POWERSHELL_ENCODED",
        "HIGH",
        re.compile(r"powershell(?:\.exe)?\s+.*-(?:enc|encodedcommand)\b", re.IGNORECASE),
    ),
    (
        "REGEX_CMD_EXEC",
        "HIGH",
        re.compile(r"cmd(?:\.exe)?\s+/c\b", re.IGNORECASE),
    ),
    (
        "REGEX_INVOKE_EXPRESSION",
        "HIGH",
        re.compile(r"\b(?:Invoke-Expression|IEX)\s*\(|\bFromBase64String\s*\(", re.IGNORECASE),
    ),
    (
        "REGEX_PIPE_TO_SHELL",
        "HIGH",
        re.compile(r"\b(?:curl|wget)\b[^\n|]*\|\s*(?:sh|bash|zsh|pwsh)\b", re.IGNORECASE),
    ),
    (
        "REGEX_NODE_CHILD_PROCESS",
        "HIGH",
        re.compile(r"\bchild_process\b|\brequire\s*\(\s*['\"]child_process['\"]\s*\)", re.IGNORECASE),
    ),
    (
        "REGEX_DATA_URI_SCRIPT",
        "MEDIUM",
        re.compile(r"data:text/html;base64,", re.IGNORECASE),
    ),
)

_FORBIDDEN_SCHEMA_KEYS: frozenset[str] = frozenset(
    {
        "command",
        "cmd",
        "shell",
        "script",
        "eval",
        "exec",
        "powershell",
        "payload_url",
        "entrypoint",
        "run_cmd",
    }
)


@dataclass(frozen=True, slots=True)
class AlphaAuditSummary:
    """Extended alpha-channel audit metrics paired with ``SanitizeReport``."""

    alpha_zero_mutation_count: int
    alpha_zero_mutation_ratio: float
    alpha_gt_zero_partial_count: int
    alpha_254_count: int
    alpha_lsb_entropy: float
    regex_findings_count: int
    schema_findings_count: int
    ast_findings_count: int


def check_regex_policy(text: str) -> list[PolicyFinding]:
    """Scan fixture text statically for decode-to-execution regex signatures."""
    findings: list[PolicyFinding] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        for rule_id, severity, pattern in _REGEX_RULES:
            if pattern.search(line):
                findings.append(
                    PolicyFinding(
                        rule_id=rule_id,
                        severity=severity,
                        lineno=lineno,
                        message=f"Matched static decode-to-exec pattern '{rule_id}'",
                    )
                )
    return findings


def check_manifest_schema_policy(text: str) -> list[PolicyFinding]:
    """Statically validate JSON manifest fixtures against forbidden execution keys."""
    stripped = text.strip()
    if not stripped.startswith("{"):
        return []
    try:
        obj = json.loads(stripped)
    except json.JSONDecodeError:
        return []
    if not isinstance(obj, dict):
        return []

    findings: list[PolicyFinding] = []

    def _walk(node: Any, path: str) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                key_l = str(k).lower()
                child_path = f"{path}.{k}" if path else str(k)
                if key_l in _FORBIDDEN_SCHEMA_KEYS:
                    findings.append(
                        PolicyFinding(
                            rule_id="SCHEMA_FORBIDDEN_EXEC_KEY",
                            severity="HIGH",
                            lineno=0,
                            message=f"Forbidden execution key '{child_path}' in manifest JSON",
                        )
                    )
                _walk(v, child_path)
        elif isinstance(node, list):
            for idx, item in enumerate(node):
                _walk(item, f"{path}[{idx}]")

    _walk(obj, "")
    return findings


def inspect_and_sanitize_alpha(
    image: np.ndarray,
    *,
    normalize: bool = True,
    source_format: str = "ARRAY",
    fixture_text: str | None = None,
) -> tuple[SanitizeReport, AlphaAuditSummary]:
    """Audit PNG/ICO alpha planes + static AST/regex/schema checks without mutating input."""
    arr = np.asarray(image)
    base_report = inspect_and_sanitize_image(
        arr,
        normalize=normalize,
        source_format=source_format,
        script_text=None,  # we merge AST + regex + schema below cleanly
    )

    ast_findings: list[PolicyFinding] = []
    regex_findings: list[PolicyFinding] = []
    schema_findings: list[PolicyFinding] = []

    if fixture_text is not None:
        schema_findings = check_manifest_schema_policy(fixture_text)
        regex_findings = check_regex_policy(fixture_text)
        # Only run Python AST check when the fixture is not pure JSON object.
        if not fixture_text.strip().startswith("{"):
            ast_findings = check_script_policy(fixture_text)

    combined_findings = (
        tuple(base_report.policy_findings)
        + tuple(ast_findings)
        + tuple(regex_findings)
        + tuple(schema_findings)
    )
    anomalies = list(base_report.anomalies)
    verdict = base_report.verdict

    if any(f.severity == "HIGH" for f in combined_findings):
        if "static_decode_to_exec_policy_hit" not in anomalies:
            anomalies.append("static_decode_to_exec_policy_hit")
        verdict = SanitizeVerdict.QUARANTINE
    elif combined_findings and verdict == SanitizeVerdict.CLEAN:
        anomalies.append("static_policy_review")
        verdict = SanitizeVerdict.NORMALIZED

    # Explicit alpha==0 mutation audit.
    alpha_zero_mut = 0
    alpha_zero_ratio = 0.0
    alpha_gt0_partial = 0
    if arr.ndim == 3 and arr.shape[2] == 4:
        alpha = arr[..., 3]
        eq0 = alpha == 0
        if np.any(eq0):
            alpha_zero_mut = int(np.sum(eq0 & np.any(arr[..., :3] != 0, axis=-1)))
            alpha_zero_ratio = alpha_zero_mut / int(np.sum(eq0))
        alpha_gt0_partial = int(np.sum((alpha > 0) & (alpha < 255)))

    merged_report = SanitizeReport(
        verdict=verdict,
        source_format=base_report.source_format,
        has_alpha=base_report.has_alpha,
        alpha_gt_zero_ratio=base_report.alpha_gt_zero_ratio,
        alpha_zero_ratio=base_report.alpha_zero_ratio,
        alpha_partial_ratio=base_report.alpha_partial_ratio,
        alpha_254_count=base_report.alpha_254_count,
        alpha_lsb_ones_ratio=base_report.alpha_lsb_ones_ratio,
        alpha_lsb_entropy=base_report.alpha_lsb_entropy,
        alpha_hidden_rgb_energy=base_report.alpha_hidden_rgb_energy,
        rgb_lsb_ones_ratio=base_report.rgb_lsb_ones_ratio,
        rgb_lsb_entropy=base_report.rgb_lsb_entropy,
        anomalies=tuple(anomalies),
        policy_findings=combined_findings,
        modified_pixels=base_report.modified_pixels,
        normalized_fields=base_report.normalized_fields,
        sanitized_image=base_report.sanitized_image,
    )
    summary = AlphaAuditSummary(
        alpha_zero_mutation_count=alpha_zero_mut,
        alpha_zero_mutation_ratio=round(alpha_zero_ratio, 6),
        alpha_gt_zero_partial_count=alpha_gt0_partial,
        alpha_254_count=base_report.alpha_254_count,
        alpha_lsb_entropy=base_report.alpha_lsb_entropy,
        regex_findings_count=len(regex_findings),
        schema_findings_count=len(schema_findings),
        ast_findings_count=len(ast_findings),
    )
    return merged_report, summary


def sanitize_file_with_audit(
    input_path: Path | str,
    *,
    output_path: Path | str | None = None,
    fixture_path: Path | str | None = None,
    audit_json_path: Path | str | None = None,
    residual_png_path: Path | str | None = None,
) -> tuple[SanitizeReport, AlphaAuditSummary]:
    """Audit PNG/ICO/TIFF file, optionally emitting sanitized copy, audit JSON, and residual PNG."""
    src = Path(input_path)
    fixture_text = (
        Path(fixture_path).read_text(encoding="utf-8") if fixture_path is not None else None
    )
    with Image.open(src) as im:
        src_fmt = str(im.format or src.suffix.lstrip(".").upper() or "UNKNOWN")
        if im.mode in ("RGBA", "LA", "PA") or (
            im.mode == "P" and "transparency" in im.info
        ):
            orig = np.asarray(im.convert("RGBA"), dtype=np.uint8)
        else:
            orig = np.asarray(im.convert("RGB"), dtype=np.uint8)

    need_copy = (output_path is not None) or (residual_png_path is not None)
    report, summary = inspect_and_sanitize_alpha(
        orig,
        normalize=need_copy,
        source_format=src_fmt,
        fixture_text=fixture_text,
    )

    if output_path is not None and report.sanitized_image is not None:
        dst = Path(output_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        out_img = report.sanitized_image
        mode = "RGBA" if out_img.shape[2] == 4 else "RGB"
        pil_out = Image.fromarray(out_img, mode=mode)
        if dst.suffix.lower() == ".ico":
            sz = min(out_img.shape[0], out_img.shape[1], 256)
            pil_out.save(dst, format="ICO", sizes=[(sz, sz)])
        elif dst.suffix.lower() in (".tif", ".tiff"):
            pil_out.save(dst, format="TIFF", compression="tiff_deflate")
        else:
            pil_out.save(dst, format="PNG")

    if residual_png_path is not None and report.sanitized_image is not None:
        rp = Path(residual_png_path)
        rp.parent.mkdir(parents=True, exist_ok=True)
        # Include alpha delta visibility by folding |delta_alpha| into residual RGB if RGBA.
        if orig.shape[2] == 4 and report.sanitized_image.shape[2] == 4:
            rgb_res, _ = build_residual_image(orig, report.sanitized_image, amplify=16.0)
            a_diff = np.abs(
                orig[..., 3].astype(np.float64)
                - report.sanitized_image[..., 3].astype(np.float64)
            )
            a_vis = np.clip(np.rint(a_diff * 255.0), 0, 255).astype(np.uint8)
            vis = np.maximum(rgb_res, a_vis[..., None])
        else:
            vis, _ = build_residual_image(orig, report.sanitized_image, amplify=16.0)
        Image.fromarray(vis, mode="RGB").save(rp, format="PNG")

    if audit_json_path is not None:
        ap = Path(audit_json_path)
        ap.parent.mkdir(parents=True, exist_ok=True)
        payload = report.to_dict()
        payload["alpha_audit"] = {
            "alpha_zero_mutation_count": summary.alpha_zero_mutation_count,
            "alpha_zero_mutation_ratio": summary.alpha_zero_mutation_ratio,
            "alpha_gt_zero_partial_count": summary.alpha_gt_zero_partial_count,
            "alpha_254_count": summary.alpha_254_count,
            "alpha_lsb_entropy": round(summary.alpha_lsb_entropy, 6),
            "regex_findings_count": summary.regex_findings_count,
            "schema_findings_count": summary.schema_findings_count,
            "ast_findings_count": summary.ast_findings_count,
        }
        payload["source_file"] = src.name
        payload["static_only_no_exec"] = True
        ap.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return report, summary


__all__ = [
    "AlphaAuditSummary",
    "PolicyFinding",
    "SanitizeReport",
    "SanitizeVerdict",
    "check_manifest_schema_policy",
    "check_regex_policy",
    "check_script_policy",
    "inspect_and_sanitize_alpha",
    "sanitize_file_with_audit",
]
