# `palimpsest-codec` v1.2.0 — Validation & Boundary Testing Report

Generated from deterministic 4-track validation run (`scripts/run_validation_v1_2.py`, seed `2027`, elapsed `214.50s`).

- **Environment**: Python `3.14.6` on `Windows-11-10.0.26300-SP0` (`palimpsest-codec 1.2.0`, `numpy 2.6.0`, `pillow 13.0.0`, `reedsolo 1.7.0`, `scipy 1.18.1`, `typer 0.35.0`, `pytest 9.2.0`)
- **Git commit**: `not-a-git-repo`
- **Locked invariants verified**:
  - Carrier: `512 × 512` raster frames
  - Path B Control/Manifest: `32 bytes / 256 bits` (`>HHH14sI8s`, sync magic `0x4753`)
  - Path A Bulk Payload: `96 bytes gross / 80 bytes net` (`>H80sI10s`)
  - Erasure threshold: `erasure_tau = 1e-6`
  - Promotion gate: **`promote_hybrid_ab = False`**
- **Artifacts under `artifacts/validation_v1_2/`**:
  - `ablation_results.csv` (62 rows across all 5 variants)
  - `complexity_matrix.csv` (39 rows across 3 complexity strata × 13 transforms)
  - `summary.json` (machine-readable snapshot of versions, seeds, invariants, and all 4 tracks)
  - `forensics_bundle/` (audit JSON + `abs_diff.png` + `residual.png` for `jpeg_q85`, `crop_10`, and `crop_resize_10`; SHA-256 verified)

---

## (a) Verified Synthetic / Deterministic `BASELINE_DCT` & `PNG_LSB` Results

### Track 1 — Zero-Trust Adversary & Header-Independent Recovery
| Check | Measured Result |
|-------|----------------|
| Total adversarial probes | `90` |
| False accepts / `FAR` | `0` / **`0.000000`** |
| Wrong-key probes accepted | `0/25` |
| Unwatermarked probes accepted | `0/25` |
| Over-limit RS Path B (`5` errors, `t=4`) | `0/20` accepted |
| Over-limit RS Path A (`6` errors, `t=5`) | `0/20` accepted |
| Header-independent byte search (magic destroyed + 5-byte lead garbage) | `ok=True`, `offset=5`, `fallback_used=True`, `payload_match=True` |
| Header-independent bit search (magic destroyed + 5-bit offset) | `ok=True`, `offset=5`, `fallback_used=True`, `payload_match=True` |

### Track 2 — Content-Complexity & Transport/Geometric Stress Matrix
Staged single-frame `A → B` (`BASELINE_DCT` fallback, `2` frames per stratum, `seed=2027`):

| Stratum | `edge_density` | `luma_entropy_bits` | Mean PSNR (dB) | Mean SSIM | `encode_ms` | `decode_ms` (aligned) |
|---------|---------------:|--------------------:|---------------:|----------:|------------:|----------------------:|
| `smooth_low_detail` | `0.000000` | `6.309200` | `40.36` | `0.90857` | `235.63` | `123.67–140.17` |
| `standard_textured` | `0.040635` | `6.969193` | `40.03` | `0.95820` | `238.34` | `123.27–131.87` |
| `high_detail_text_cluttered` | `0.199784` | `4.583419` | `35.42` | `0.98371` | `272.85` | `124.61–139.37` |

- **100% verify (`BER = 0.000000`) across all 3 strata**: `none` (PNG), `tiff_lossless`, `jpeg_q95`, `jpeg_q85`, `jpeg_q75`, `jpeg_q60`, `webp_q85`, chained **`jpeg_q85_then_crop_5`**, zero-padded `crop_5`, and zero-padded `crop_10`.
- **`resize_256_512` boundary behavior**:
  - `smooth_low_detail` & `standard_textured`: `100.0%` verify, `BER = 0.0` (`A_AND_B`).
  - `high_detail_text_cluttered`: `100.0%` verify with `BER = 0.851064` (`80/94` bytes) — **Path A bulk failed under heavy text-edge attenuation while `B_ONLY` fallback preserved the verified 14-byte Path B manifest**.
- **Zero-padded crops vs. resampled `crop_resize`**:
  - `crop_5` / `crop_10` (zero-padded, aligned 8×8 grid): `100.0%` verify, `grid_desync_detected = False`.
  - `crop_resize_5` / `crop_resize_10` (resampled, shifted 8×8 grid): `0.0%` verify, **`grid_desync_detected = True`**.
- **Standard 5-variant `ablation_results.csv` (62 rows)** also written to `artifacts/validation_v1_2/ablation_results.csv`.

---

## (b) Forensic Sanitizer, Cross-Host Transplant & Gray-Box Probe Results

### Cross-Host Content-Bound Manifest Attestation (`outside-corpus-crypto-framing`)
| Test | Result |
|------|--------|
| Same host verifies | **`10/10` pass** |
| Lossless PNG duplicate host verifies | **`10/10` pass** |
| Unrelated cross-host target rejects (`carrier_bound_ok = False`) | **`10/10` reject** |

*(Observed nuance in `artifacts/validation_v1_2/forensics_bundle/`: `val_crop_10_s2027` passed RS+CRC-32 (`crc32_rs_ok=True`, `grid_desync_detected=False`) while the strict content-bound attestation flagged the zeroed 10% border modification under `max_grid_linf=0.015`, setting `failure_classification="INTEGRITY_OR_KEY_FAILURE"`.)*

### Forensic Alpha Sanitizer (`alpha_sanitizer.py`, static-only / no payload execution)
| Fixture | Initial Verdict | Checks / Details | Post-Sanitize Verdict |
|---------|----------------|------------------|----------------------|
| Clean RGBA icon (`alpha == 0` border) | **`CLEAN`** | `alpha0_untouched = True`, `alpha0_mutations = 0` | `CLEAN` |
| Alpha>0 LSB-injected PNG + decode-to-`eval` script fixture | **`QUARANTINE`** | `source_untouched = True`, `ast_findings = 3`, `regex_findings = 1`, `static_only_no_exec = True` | **`CLEAN`** |
| Alpha>0 LSB-injected ICO | **`QUARANTINE`** | Normalized copy written without mutating source | **`CLEAN`** |

### Out-of-Sample Naive Detector Probe (`n = 160` pairs / `320` images, seed `2027`)
- **2-fold pair-grouped CV accuracy**: **`46.56%`** (strict gate `<= 55.0%` → **PASS**)
- **95% Wilson score CI**: **`[41.17%, 52.04%]`**
- **Mean `(cover - stego)` LSB parity**: `-0.000032`
- **Paired `t`-statistic**: **`-0.5456`**
- **Stealth Caveat**: Output-level stealth (including `<= 55.0%` naive detector accuracy) does **NOT** rule out internal, white-box, or late-layer feature leakage in neural carriers.

---

## (c) Gated / Untested External ML Checkpoints

The following ML adapters remain **strictly gated stubs** — **no model weights were invented, bundled, or auto-downloaded**, and no unprofiled latency/PSNR/SSIM numbers are claimed for them:
- **Path A (`PSyDUCK`)**: constrained to `d ∈ {1, 2, 3}`, `FP32`, gated behind `--weights-path`. Falls back cleanly to `BASELINE_DCT` (`fallback_to_baseline=True`) or raises `NotConfiguredError` (`fallback_to_baseline=False`).
- **Path B (`RoSteALS` / `VINE`)**: gated behind `--weights-path`. Falls back cleanly to `BASELINE_DCT` or raises `NotConfiguredError`.
- **`HYBRID_AB` promotion**: **`promote_hybrid_ab = False`** (blocked by `palimpsest killswitch --promote-hybrid-ab` until verified real checkpoint metrics and SHA-256 weight digests are provided).
