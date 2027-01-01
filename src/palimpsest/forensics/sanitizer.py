"""DFIR / AppSec alpha-LSB image sanitizer and static AST policy checker."""

from __future__ import annotations

import ast
import math
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


class SanitizeVerdict(str, Enum):
    """Firewall verdict emitted by the forensic sanitizer."""

    CLEAN = "CLEAN"
    NORMALIZED = "NORMALIZED"
    QUARANTINE = "QUARANTINE"


@dataclass(frozen=True, slots=True)
class PolicyFinding:
    """Single static AST policy violation (no dynamic execution performed)."""

    rule_id: str
    severity: str  # "HIGH", "MEDIUM", "LOW"
    lineno: int
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "severity": self.severity,
            "lineno": self.lineno,
            "message": self.message,
        }


@dataclass(slots=True)
class SanitizeReport:
    """Inspection & sanitization outcome for an image and optional script fixture."""

    verdict: SanitizeVerdict
    source_format: str
    has_alpha: bool
    alpha_gt_zero_ratio: float
    alpha_zero_ratio: float
    alpha_partial_ratio: float
    alpha_254_count: int
    alpha_lsb_ones_ratio: float
    alpha_lsb_entropy: float
    alpha_hidden_rgb_energy: float
    rgb_lsb_ones_ratio: float
    rgb_lsb_entropy: float
    anomalies: tuple[str, ...]
    policy_findings: tuple[PolicyFinding, ...]
    modified_pixels: int
    normalized_fields: tuple[str, ...]
    sanitized_image: np.ndarray | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict.value,
            "source_format": self.source_format,
            "has_alpha": self.has_alpha,
            "alpha_gt_zero_ratio": round(self.alpha_gt_zero_ratio, 6),
            "alpha_zero_ratio": round(self.alpha_zero_ratio, 6),
            "alpha_partial_ratio": round(self.alpha_partial_ratio, 6),
            "alpha_254_count": self.alpha_254_count,
            "alpha_lsb_ones_ratio": round(self.alpha_lsb_ones_ratio, 6),
            "alpha_lsb_entropy": round(self.alpha_lsb_entropy, 6),
            "alpha_hidden_rgb_energy": round(self.alpha_hidden_rgb_energy, 6),
            "rgb_lsb_ones_ratio": round(self.rgb_lsb_ones_ratio, 6),
            "rgb_lsb_entropy": round(self.rgb_lsb_entropy, 6),
            "anomalies": list(self.anomalies),
            "policy_findings": [f.to_dict() for f in self.policy_findings],
            "modified_pixels": self.modified_pixels,
            "normalized_fields": list(self.normalized_fields),
        }


def _binary_entropy(bits: np.ndarray) -> float:
    """Return Shannon binary entropy in [0.0, 1.0] for a 0/1 array."""
    if bits.size == 0:
        return 0.0
    p1 = float(np.mean(bits))
    if p1 <= 0.0 or p1 >= 1.0:
        return 0.0
    p0 = 1.0 - p1
    return -(p1 * math.log2(p1) + p0 * math.log2(p0))


# ---------------------------------------------------------------------------
# Static AST Policy Checker (STRICTLY static — never executes code)
# ---------------------------------------------------------------------------

_HIGH_RISK_CALLS: frozenset[str] = frozenset(
    {"eval", "exec", "compile", "__import__"}
)
_HIGH_RISK_ATTR_CALLS: frozenset[str] = frozenset(
    {
        "os.system",
        "os.popen",
        "subprocess.run",
        "subprocess.Popen",
        "subprocess.call",
        "subprocess.check_output",
        "subprocess.check_call",
        "pickle.load",
        "pickle.loads",
        "marshal.load",
        "marshal.loads",
        "shutil.rmtree",
    }
)
_MEDIUM_RISK_ATTR_CALLS: frozenset[str] = frozenset(
    {
        "base64.b64decode",
        "base64.b85decode",
        "codecs.decode",
        "yaml.load",
    }
)
_SUSPICIOUS_IMPORTS: frozenset[str] = frozenset(
    {
        "subprocess",
        "socket",
        "ctypes",
        "pickle",
        "marshal",
        "paramiko",
        "ftplib",
    }
)


def _attr_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _attr_name(node.value)
        if parent is not None:
            return f"{parent}.{node.attr}"
    return None


def check_script_policy(source: str) -> list[PolicyFinding]:
    """Statically inspect decoded manifest/script text using Python's ``ast`` module.

    Guarantees zero dynamic execution (never calls ``eval``, ``exec``, or ``compile``).
    """
    findings: list[PolicyFinding] = []
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        findings.append(
            PolicyFinding(
                rule_id="AST_SYNTAX_ERROR",
                severity="MEDIUM",
                lineno=int(exc.lineno or 0),
                message=f"Could not parse artifact as Python AST: {exc.msg}",
            )
        )
        return findings

    for node in ast.walk(tree):
        lineno = int(getattr(node, "lineno", 0))
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in _SUSPICIOUS_IMPORTS:
                    findings.append(
                        PolicyFinding(
                            rule_id="SUSPICIOUS_IMPORT",
                            severity="HIGH",
                            lineno=lineno,
                            message=f"Disallowed import module '{alias.name}'",
                        )
                    )
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if mod in _SUSPICIOUS_IMPORTS:
                findings.append(
                    PolicyFinding(
                        rule_id="SUSPICIOUS_IMPORT_FROM",
                        severity="HIGH",
                        lineno=lineno,
                        message=f"Disallowed import from '{node.module}'",
                    )
                )
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _HIGH_RISK_CALLS:
                findings.append(
                    PolicyFinding(
                        rule_id="FORBIDDEN_DYNAMIC_EXEC",
                        severity="HIGH",
                        lineno=lineno,
                        message=f"Forbidden dynamic execution call '{node.func.id}()'",
                    )
                )
            elif isinstance(node.func, ast.Attribute):
                fq = _attr_name(node.func)
                if fq in _HIGH_RISK_ATTR_CALLS:
                    findings.append(
                        PolicyFinding(
                            rule_id="FORBIDDEN_CALL",
                            severity="HIGH",
                            lineno=lineno,
                            message=f"Forbidden call '{fq}()'",
                        )
                    )
                elif fq in _MEDIUM_RISK_ATTR_CALLS:
                    findings.append(
                        PolicyFinding(
                            rule_id="SUSPICIOUS_DECODE",
                            severity="MEDIUM",
                            lineno=lineno,
                            message=f"Review obfuscation/decode call '{fq}()'",
                        )
                    )
            if isinstance(node.func, ast.Name) and node.func.id == "open":
                findings.append(
                    PolicyFinding(
                        rule_id="FILESYSTEM_OPEN",
                        severity="LOW",
                        lineno=lineno,
                        message="Direct filesystem 'open()' call detected",
                    )
                )
    return findings


# ---------------------------------------------------------------------------
# Alpha / LSB Image Inspector & Non-Mutating Sanitizer
# ---------------------------------------------------------------------------

def inspect_and_sanitize_image(
    image: np.ndarray,
    *,
    normalize: bool = True,
    source_format: str = "ARRAY",
    script_text: str | None = None,
) -> SanitizeReport:
    """Inspect an RGB/RGBA raster frame for alpha-LSB anomalies and sanitize a copy.

    Never mutates ``image`` in place. Returns ``QUARANTINE`` when alpha>0 LSB
    injection or high-risk AST policy violations are detected; ``NORMALIZED``
    when benign anomalies (e.g., non-zero RGB under ``alpha == 0``) are cleaned;
    and ``CLEAN`` otherwise.
    """
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    if arr.ndim != 3 or arr.shape[2] not in (3, 4):
        raise ValueError(f"Expected HxWx3 or HxWx4 raster image, got {arr.shape}")

    work = np.array(arr, dtype=np.uint8, copy=True)
    has_alpha = work.shape[2] == 4
    anomalies: list[str] = []
    normalized_fields: list[str] = []
    quarantine = False
    modified_pixels = 0

    rgb = work[..., :3]
    rgb_lsb = rgb & 1
    rgb_lsb_ones = float(np.mean(rgb_lsb))
    rgb_lsb_ent = _binary_entropy(rgb_lsb)

    alpha_gt_zero_ratio = 1.0
    alpha_zero_ratio = 0.0
    alpha_partial_ratio = 0.0
    alpha_254_count = 0
    alpha_lsb_ones = 1.0
    alpha_lsb_ent = 0.0
    hidden_rgb_energy = 0.0

    if has_alpha:
        alpha = work[..., 3]
        total_px = alpha.size
        mask_gt0 = alpha > 0
        mask_eq0 = alpha == 0
        mask_partial = (alpha > 0) & (alpha < 255)
        mask_254 = alpha == 254
        mask_other_partial = (alpha > 0) & (alpha < 254)

        alpha_gt_zero_ratio = float(np.sum(mask_gt0)) / total_px
        alpha_zero_ratio = float(np.sum(mask_eq0)) / total_px
        alpha_partial_ratio = float(np.sum(mask_partial)) / total_px
        alpha_254_count = int(np.sum(mask_254))
        other_partial_count = int(np.sum(mask_other_partial))

        if np.any(mask_gt0):
            a_lsb = alpha[mask_gt0] & 1
            alpha_lsb_ones = float(np.mean(a_lsb))
            alpha_lsb_ent = _binary_entropy(a_lsb)

        # Detection 1: Sparse or isolated alpha=254 toggles inside an opaque plane
        # (signature of alpha-LSB embedding such as PngLsbCarrier(use_alpha=True)).
        if alpha_254_count >= 16 and (
            other_partial_count == 0 or alpha_254_count > 4 * other_partial_count
        ):
            anomalies.append(
                f"alpha_gt_zero_lsb_anomaly: {alpha_254_count} pixels at alpha=254 "
                f"(other partial={other_partial_count})"
            )
            quarantine = True
            if normalize:
                fix_mask = mask_254 if other_partial_count > 0 else mask_partial
                changed = int(np.sum(fix_mask))
                if changed > 0:
                    work[fix_mask, 3] = 255
                    modified_pixels += changed
                    normalized_fields.append("alpha_plane_lsb_to_255")

        # Detection 2: High binary entropy across partial alpha>0 LSBs.
        elif alpha_partial_ratio >= 0.01 and alpha_lsb_ent >= 0.90:
            anomalies.append(
                f"alpha_high_lsb_entropy: entropy={alpha_lsb_ent:.4f}, "
                f"partial_ratio={alpha_partial_ratio:.4f}"
            )
            quarantine = True
            if normalize:
                a_norm = work[..., 3] & 0xFE
                changed = int(np.sum((a_norm != work[..., 3]) & mask_gt0))
                work[mask_gt0, 3] = a_norm[mask_gt0]
                modified_pixels += changed
                normalized_fields.append("alpha_lsb_cleared")

        # Detection 3: Hidden RGB payload tucked under fully transparent pixels (alpha == 0).
        if np.any(mask_eq0):
            hidden_rgb = work[mask_eq0, :3].astype(np.float64)
            hidden_rgb_energy = float(np.mean(np.abs(hidden_rgb)))
            if hidden_rgb_energy > 0.0:
                anomalies.append(
                    f"transparent_pixel_hidden_rgb: mean_abs={hidden_rgb_energy:.3f}"
                )
                if normalize:
                    nonzero_mask = mask_eq0 & np.any(work[..., :3] != 0, axis=-1)
                    modified_pixels += int(np.sum(nonzero_mask))
                    work[mask_eq0, :3] = 0
                    normalized_fields.append("transparent_rgb_zeroed")

    # Static AST policy scan on any decoded manifest/script fixture.
    policy_findings: tuple[PolicyFinding, ...] = ()
    if script_text is not None:
        raw_findings = check_script_policy(script_text)
        policy_findings = tuple(raw_findings)
        if any(f.severity == "HIGH" for f in raw_findings):
            anomalies.append("static_ast_policy_high_risk")
            quarantine = True
        elif raw_findings:
            anomalies.append("static_ast_policy_review")

    if quarantine:
        verdict = SanitizeVerdict.QUARANTINE
    elif normalized_fields or anomalies:
        verdict = SanitizeVerdict.NORMALIZED
    else:
        verdict = SanitizeVerdict.CLEAN

    return SanitizeReport(
        verdict=verdict,
        source_format=source_format,
        has_alpha=has_alpha,
        alpha_gt_zero_ratio=alpha_gt_zero_ratio,
        alpha_zero_ratio=alpha_zero_ratio,
        alpha_partial_ratio=alpha_partial_ratio,
        alpha_254_count=alpha_254_count,
        alpha_lsb_ones_ratio=alpha_lsb_ones,
        alpha_lsb_entropy=alpha_lsb_ent,
        alpha_hidden_rgb_energy=hidden_rgb_energy,
        rgb_lsb_ones_ratio=rgb_lsb_ones,
        rgb_lsb_entropy=rgb_lsb_ent,
        anomalies=tuple(anomalies),
        policy_findings=policy_findings,
        modified_pixels=modified_pixels,
        normalized_fields=tuple(normalized_fields),
        sanitized_image=work if normalize else None,
    )


def sanitize_file(
    input_path: Path | str,
    output_path: Path | str | None = None,
    *,
    script_fixture_path: Path | str | None = None,
) -> SanitizeReport:
    """Inspect a PNG/ICO/TIFF image file and optionally write a clean normalized copy."""
    src = Path(input_path)
    script_text = (
        Path(script_fixture_path).read_text(encoding="utf-8")
        if script_fixture_path is not None
        else None
    )
    with Image.open(src) as im:
        src_fmt = str(im.format or src.suffix.lstrip(".").upper() or "UNKNOWN")
        # Preserve alpha channel if present in the container mode.
        if im.mode in ("RGBA", "LA", "PA") or (
            im.mode == "P" and "transparency" in im.info
        ):
            arr = np.asarray(im.convert("RGBA"), dtype=np.uint8)
        else:
            arr = np.asarray(im.convert("RGB"), dtype=np.uint8)

    report = inspect_and_sanitize_image(
        arr,
        normalize=(output_path is not None),
        source_format=src_fmt,
        script_text=script_text,
    )

    if output_path is not None and report.sanitized_image is not None:
        dst = Path(output_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        out_img = report.sanitized_image
        mode = "RGBA" if out_img.shape[2] == 4 else "RGB"
        ext = dst.suffix.lower()
        pil_out = Image.fromarray(out_img, mode=mode)
        if ext == ".ico":
            size = min(out_img.shape[0], out_img.shape[1], 256)
            pil_out.save(dst, format="ICO", sizes=[(size, size)])
        elif ext in (".tif", ".tiff"):
            pil_out.save(dst, format="TIFF", compression="tiff_deflate")
        else:
            pil_out.save(dst, format="PNG")
    return report
