# `palimpsest-codec` (Palimpsest v1.2 — Forensic Provenance & Stego-Sanitizer Suite)

Framed, erasure-aware `512×512` image steganography benchmark harness, DFIR alpha-LSB sanitizer, content-bound attestation helper, and tamper-evident residual bundle exporter following [SPEC.md](SPEC.md) and [FORENSICS.md](FORENSICS.md).

## Quickstart (Windows 11 / Git Bash)

```bash
source .venv/Scripts/activate

pytest -q
palimpsest killswitch
palimpsest bench --frames 2 --forensics-bundle artifacts/forensics_bundle
palimpsest inspect-bundle --dir artifacts/forensics_bundle
palimpsest edit-matrix --output artifacts/edit_matrix.json --bundle-dir artifacts/edit_bundles
palimpsest sanitize --in suspicious.png --out clean.png --audit-json artifacts/san_audit.json --residual-out artifacts/san_res.png --json
```

Encode, decode, and attest a single `512×512` frame (staged `A → B` with `BASELINE_DCT` / `B_ONLY` fallback when `--weights-path` is absent):

```bash
palimpsest encode --out artifacts/stego.png --payload "hello bulk payload" --manifest "manifest-v1" --key "my-secret-key"
palimpsest decode --in artifacts/stego.png --key "my-secret-key" --json
palimpsest attest --mode sign --in artifacts/stego.png --manifest "manifest-v1" --key "my-secret-key" --attestation artifacts/stego.att.json
palimpsest attest --mode verify --in artifacts/stego.png --manifest "manifest-v1" --key "my-secret-key" --attestation artifacts/stego.att.json --json
```

---

## (a) Verified Synthetic `BASELINE_DCT` / `PNG_LSB` Benchmarks

All published metrics come from executing `palimpsest bench` at runtime on deterministic synthetic `512×512` textured RGB frames (no unprofiled claims, no bundled image binaries):
- **Locked framing**: Path B control/manifest = **256 bits / 32 bytes** (`>HHH14sI8s`, `PALIMPSEST_SYNC_MAGIC = 0x4753`), Path A bulk payload = **96 bytes gross / 80 bytes net** (`>H80sI10s`), `erasure_tau = 1e-6`.
- **`PNG_LSB` (alpha-LSB contrast baseline)**: verified lossless PNG/TIFF round-trip; fragile to JPEG/WebP by design.
- **`BASELINE_DCT` / `staged_a_then_b`**: deterministic 512×512 YCbCr 8×8 DCT + RS carrier with disjoint single-frame `path_a` / `path_b` block partitions; resilient to lossless PNG/TIFF, JPEG Q95/85/75/60, WebP Q85, zero-padded crops (`crop_5`/`crop_10`), and `resize_256_512`; honestly fails on grid-desynchronizing `crop_resize_5`/`crop_resize_10`; returns `0.0%` verify / `FAR = 0.000000` on `wrong_key` and `unwatermarked`.
- **Killswitch**: enforces `FAR == 0.000000`, `dct_rs` baseline survival, `<= 55.0%` naive LSB-parity detector (2-fold pair-grouped CV on 160 images), RS over-limit rejection, header-independent recovery, adapter gating, and `HYBRID_AB` promotion blocking without real checkpoint metrics.

## (b) Forensic / DFIR Tooling

See [FORENSICS.md](FORENSICS.md) for full details:
- **`src/palimpsest/forensics/alpha_sanitizer.py`**: PNG/ICO `alpha > 0` LSB and `alpha == 0` mutation checks + strictly static AST/regex/schema decode-to-exec policy scanning (never executes payloads) + audit JSON and residual PNG export without mutating originals.
- **`src/palimpsest/forensics/provenance.py`**: offline content-bound HMAC-SHA256 attestation (`"scope": "outside-corpus-crypto-framing"`) rejecting manifest transplants onto different covers, plus the 4-class outcome taxonomy (`benign_transcode`, `geometric_desync`, `semantic_or_local_edit`, `resynthesis_or_transplant`).
- **`src/palimpsest/forensics/ledger.py`**: deterministic `<frame_id>_audit.json`, `<frame_id>_abs_diff.png`, and `<frame_id>_residual.png` bundles with SHA-256 verification.
- **`src/palimpsest/forensics/probes.py`**: deterministic low- vs. high-frequency residual drift and content-complexity diagnostics (`diagnostic_mode: "synthetic_proxy"`), explicitly noting output-level stealth does not rule out internal or late-layer feature leakage.

## (c) Gated External ML Checkpoints

- **Path A (`PSyDUCK`, `d ∈ {1, 2, 3}`, `FP32`)** and **Path B (`RoSteALS` / `VINE`)** are pluggable stubs in `src/palimpsest/carriers/`, flag-gated behind `--weights-path`.
- No fake or unverified weights are bundled or auto-downloaded. Absent weights fall back cleanly to `BASELINE_DCT` / `B_ONLY` (or raise `NotConfiguredError` in strict adapter mode).
- `HYBRID_AB` promotion is blocked by `palimpsest killswitch --promote-hybrid-ab` unless verified real checkpoint metrics and weight SHA-256 digests are provided.

## Corpus & Reference Citations

- **External natural-image corpora for real-photo ablation (not bundled)**: USC-SIPI Image Database (512×512 standard test images), DIV2K validation set (Agustsson & Timofte, CVPRW 2017), and BOSSBase v1.01 (Bas, Filler, & Pevný, IH 2011).
