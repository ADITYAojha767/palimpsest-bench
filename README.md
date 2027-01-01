# palimpsest-bench

Evaluation and sanitizer validation snapshot for Palimpsest v1.2, including RGBA/LSB sanitizer checks, out-of-sample naive detector probes, and release kill-switch gates.

Current gate posture: `promote_hybrid_ab=False` (hybrid promotion is intentionally gated off).

**Caveat:** Output-level naive detector scores <= 55.0% do not rule out internal or late-layer leakage.

Validation code must remain static-safe: do not execute untrusted payloads with `exec` or `eval`.
