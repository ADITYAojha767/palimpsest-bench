# palimpsest-bench

Evaluation and sanitizer validation snapshot for Palimpsest v1.2, including the framed benchmark harness, RGBA/LSB sanitizer checks, out-of-sample naive detector probes, forensic provenance checks, and release kill-switch gates. See [SPEC.md](SPEC.md) and [FORENSICS.md](FORENSICS.md) for details.

**Gate posture:** `promote_hybrid_ab=False`; hybrid promotion is intentionally gated off.

**Caveat:** Output-level naive detector scores <= 55.0% do not rule out internal or late-layer leakage. Static-only sanitizer checks do not establish immunity against dynamic or covert latent channels.

Validation code must remain static-safe: untrusted payloads are never executed with `exec` or `eval`.
