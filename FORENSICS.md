# `palimpsest-codec` Forensics & DFIR Guide

Clear separation between:
1. **Verified synthetic `BASELINE_DCT` / `PNG_LSB` benchmarks** (deterministic 512×512 frames produced at runtime).
2. **Forensic / DFIR tooling** (alpha sanitization, offline content-bound attestation, residual bundles, edit taxonomy, and diagnostic probes).
3. **Gated external ML checkpoints** (`PSyDUCK`, `RoSteALS` / `VINE`, `--weights-path`, and `HYBRID_AB` promotion blocking).

---

## 1. Alpha-Channel Sanitizer (`src/palimpsest/forensics/alpha_sanitizer.py`)

- **Audits**:
  - `alpha > 0` LSB injection anomalies (isolated `alpha == 254` toggles inside otherwise opaque frames and high partial-alpha binary LSB entropy).
  - `alpha == 0` mutations (non-zero RGB values hidden beneath fully transparent pixels).
  - Static decode-to-execution checks on fixture text/JSON manifests via Python **AST**, **regex** (`eval(`, `exec(`, `powershell -enc`, `cmd /c`, `Invoke-Expression`, `FromBase64String`, `curl|sh`, `child_process`, `data:text/html;base64,`), and **JSON schema** (`command`, `shell`, `script`, `eval`, `exec`, `powershell`, `payload_url`, `entrypoint`).
  - **Safety guarantee**: fixture text is NEVER executed, `eval()`-ed, or `exec()`-ed.
- **Verdicts**: `CLEAN`, `NORMALIZED`, `QUARANTINE` (exit code `2` on CLI).
- **Non-mutating**: original images and fixtures are untouched; normalized outputs, `--audit-json`, and `--residual-out` are written to separate paths.

```bash
palimpsest sanitize --in fixture.png --out clean.png --audit-json artifacts/san_audit.json --residual-out artifacts/san_residual.png --json
```

## 2. Content-Bound Provenance & Attestation (`src/palimpsest/forensics/provenance.py`)

- Explicitly tagged **`"scope": "outside-corpus-crypto-framing"`** — distinct from in-band frame-level Reed-Solomon ECC and IEEE CRC-32 recovery.
- Binds:
  - `manifest_sha256` (Path B manifest bytes)
  - `payload_sha256` (optional Path A bulk payload bytes)
  - `state` (decoder mode/state)
  - `carrier_feature_digest` + coarse 8×8 luminance block-mean descriptor (tolerant to benign JPEG/WebP transcoding while rejecting manifest transplants onto different covers)
- **Canonical 4-class outcome taxonomy**:
  - `benign_transcode` — lossless round-trips or lossy compression preserving carrier binding
  - `geometric_desync` — `crop_resize` / border-shift 8×8 DCT grid desynchronization
  - `semantic_or_local_edit` — localized high-magnitude pixel patch/inpainting edit on the same carrier
  - `resynthesis_or_transplant` — manifest/attestation transplanted onto a different or resynthesized cover, or invalid signature

```bash
palimpsest attest --mode sign --in artifacts/stego.png --manifest "man-v1" --key "attest-key" --attestation artifacts/att.json
palimpsest attest --mode verify --in artifacts/stego.png --manifest "man-v1" --key "attest-key" --attestation artifacts/att.json --json
palimpsest edit-matrix --output artifacts/edit_matrix.json --bundle-dir artifacts/edit_bundles
```

## 3. Diagnostic Probes & Stealth Caveat (`src/palimpsest/forensics/probes.py`)

- Reports deterministic residual stats, 8×8 DCT band energies, **`low_vs_high_freq_drift`** (`low_freq_energy`, `high_freq_energy`, `low_to_high_ratio`, `drift_skew`), **`content_complexity`** (`mean_abs_gradient`, `edge_density`, `mean_block_std`, `luma_entropy_bits`), and 8-pixel grid-boundary gradient ratios.
- Explicitly tagged **`diagnostic_mode: "synthetic_proxy"`** and **`real_model_hooks: false`** unless real external model hook statistics are supplied.
- **Important caveat**:
  > Output-level stealth (including `<= 55.0%` naive detector accuracy on 160 images) does **NOT** rule out internal, white-box, or late-layer feature leakage in neural carriers.

## 4. Gated External ML Checkpoints

- Pass `--weights-path <file>` to `palimpsest encode` / `palimpsest decode` when integrating verified `PSyDUCK` (`d ∈ {1, 2, 3}`, `FP32`) or `RoSteALS` / `VINE` checkpoints.
- No unverified weights are bundled or auto-downloaded. Absent weights fall back cleanly to `BASELINE_DCT` / `B_ONLY` (or raise `NotConfiguredError` in strict adapter mode).
- `palimpsest killswitch --promote-hybrid-ab` fails unless verified real checkpoint metrics and SHA-256 weight digests are supplied.
