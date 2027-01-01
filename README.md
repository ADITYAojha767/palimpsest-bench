# `palimpsest-codec` (Palimpsest v1.2 — Forensic Provenance & Stego-Sanitizer Suite)

![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![Tests](https://img.shields.io/badge/pytest-42%20passed-brightgreen)
![Killswitch](https://img.shields.io/badge/killswitch-10%2F10%20PASS-brightgreen)
![FAR](https://img.shields.io/badge/FAR-0.000000-success)
![Hybrid%20AB](https://img.shields.io/badge/promote__hybrid__ab-False-orange)

Framed, erasure-aware `512×512` image steganography benchmark harness, DFIR alpha-LSB sanitizer, content-bound attestation helper, and tamper-evident residual bundle exporter following [SPEC.md](SPEC.md) and [FORENSICS.md](FORENSICS.md).

> **Research & Evaluation Scope:** This repository is a **v1.2 validation snapshot**. Promotion of the hybrid path is intentionally gated off (`promote_hybrid_ab=False`), and static-only sanitization checks do not establish immunity against dynamic or covert latent channels.

---

## Key Capabilities

- **Erasure-Aware Benchmark Harness (`512×512`):** Reproducible evaluation of framed image steganography pipelines and edit-matrix robustness sweeps with forensic bundle export.
- **DFIR Alpha-LSB Sanitizer:** Quarantines alpha-injected PNG/ICO payloads (`alpha > 0` LSB) and emits normalized clean copies while leaving originals untouched (`alpha == 0` borders preserved, `static_only_no_exec=True`).
- **Out-of-Sample Naive Detector Probe:** Paired evaluation across `n = 160` pairs (`320` images) with Wilson confidence intervals and paired t-tests.
- **Release Kill-Switch Gating:** Enforces automated acceptance gates (`FAR`, detector gate thresholds, leftover-match hygiene, and `promote_hybrid_ab` discipline) before any promotion.
- **Tamper-Evident Residual Bundles:** Exports auditable JSON/PNG residuals and content-bound attestation artifacts for downstream inspection.

---

## Quickstart (Windows
