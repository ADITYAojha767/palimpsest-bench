# `palimpsest-codec` (Palimpsest v1.2) Specification

Single source of truth for locked v1.2 carrier, framing, erasure, and adapter invariants.

## 1. Carrier Geometry & Storage
- **Frame dimensions**: `512 × 512` raster frames (RGB / RGBA `uint8`).
- **Default storage**: Lossless `PNG` or `TIFF`.
- **Distortion stress matrix** (`configs/distortion_matrix.json`):
  - Lossless round-trips: `none` (PNG), `tiff_lossless` (TIFF deflate)
  - Lossy codecs: `jpeg_q95`, `jpeg_q85`, `jpeg_q75`, `jpeg_q60`, `webp_q85`
  - Geometric transforms: `crop_5`, `crop_10` (center-crop, zero-padded to 512×512), `crop_resize_5`, `crop_resize_10` (center-crop, bicubic-resized to 512×512), `resize_256_512` (`512→256→512`)
  - Negative controls: `wrong_key`, `unwatermarked` (must yield `0.0%` `verify_pct`)

## 2. Locked Wire Formats (Big-Endian)

### Path B — Control / Manifest Frame: EXACTLY 256 bits (32 bytes)
Struct format: `>HHH14sI8s`

| Offset | Field | Size | Details |
|-------:|-------|-----:|---------|
| 0 | Sync/Magic | 2 B (16 b) | `0x4753` (`"GS"`) |
| 2 | Seq Index | 2 B (16 b) | `0 <= seq_index < total_chunks` |
| 4 | Total Chunks | 2 B (16 b) | `1 <= total_chunks <= 65535` |
| 6 | Manifest Payload | 14 B (112 b) | Fixed 14-byte manifest slice |
| 20 | IEEE CRC-32 | 4 B (32 b) | `zlib.crc32(frame[0:20]) & 0xFFFFFFFF` |
| 24 | RS Parity | 8 B (64 b) | `RS(32, 24)` via `reedsolo` (`t=4` errors, `e=8` erasures) |

### Path A — Bulk Payload Frame: EXACTLY 96 bytes gross / 80 bytes net
Struct format: `>H80sI10s`

| Offset | Field | Size | Details |
|-------:|-------|-----:|---------|
| 0 | Link/Tag ID | 2 B (16 b) | Unsigned 16-bit link tag tying bulk payload to manifest |
| 2 | Bulk Payload | 80 B (640 b) | Fixed 80-byte payload slice |
| 82 | IEEE CRC-32 | 4 B (32 b) | `zlib.crc32(frame[0:82]) & 0xFFFFFFFF` |
| 86 | RS Parity | 10 B (80 b) | `RS(96, 86)` via `reedsolo` (`t=5` errors, `e=10` erasures) |

## 3. APC-Style Erasure & Header Safety
1. Any decoded byte symbol whose confidence is strictly below `erasure_tau = 1e-6` (or `NaN`) is flagged in `erase_pos` before calling `reedsolo.RSCodec.decode`.
2. If erasure-guided decode fails (e.g., over-flagging beyond `nsym`), retry un-erased RS decode at offset `0`.
3. If offset `0` fails, run **header-independent candidate search** across byte/bit offsets without gating on magic bytes prior to RS decode.
4. Accept a frame **only** when **both** Reed-Solomon decode and IEEE CRC-32 verification pass (plus magic/bounds for Path B, and `expected_link_tag` when supplied for Path A).
5. Unwatermarked and wrong-key inputs must return `0.0%` `verify_pct`.

## 4. Staged `A → B` Orchestration & `B_ONLY` Fallback
- On a single `512 × 512` DCT frame (`4,096` 8×8 blocks), keyed permutation partitions blocks cleanly into disjoint subsets:
  - Path A: `768 bits × 3 = 2,304` blocks (embedded first)
  - Path B: `256 bits × 7 = 1,792` blocks (embedded second)
- Decoder verifies Path B first (`IDLE → SYNC_SEARCH → MANIFEST_LOCKED`).
  - If Path B fails → `REJECTED` (`verify_pct = 0.0`).
  - If Path B passes and Path A passes → `COMPLETE` (`mode = "A_AND_B"`).
  - If Path B passes and Path A fails with `allow_b_only=True` → `B_ONLY_FALLBACK` (`mode = "B_ONLY"`, returning verified manifest with `fallback_used = True`).

## 5. Guardrails & Adapter Gating
- **Path A (`PSyDUCK`)**: restricted to embedding depth `d ∈ {1, 2, 3}` and `FP32` precision.
- **Path B (`RoSteALS` / `VINE`)**: pluggable latent adapter interface.
- Neither adapter invents or downloads fake/unverified weights. When weights are absent:
  - `fallback_to_baseline=False` → raises `NotConfiguredError`.
  - `fallback_to_baseline=True` → falls back cleanly to `BASELINE_DCT` (`DctRsCarrier`) and records `fallback_active = True`.
- No unprofiled latency, PSNR, or SSIM numbers may be claimed; all metrics are produced at runtime by `palimpsest bench`.

## 6. Killswitch Gates
`palimpsest killswitch` verifies:
1. Locked struct sizes (`Path B = 32 B`, `Path A = 96 B`).
2. `unwatermarked` `verify_pct == 0.0%`.
3. `wrong_key` `verify_pct == 0.0%`.
4. Over-limit error rejection (`5` errors on Path B, `6` errors on Path A).
5. Header-corrupted / misaligned recovery via header-independent search.
6. `dct_rs` baseline clears lossless (`100%`) and JPEG Q85 (`>= 90%`) gates.
7. Simple statistical parity/mean detector accuracy stays `<= 55.0%` on `dct_rs` vs cover (honestly measured).
8. Strict `NotConfiguredError` and `BASELINE_DCT` fallback behavior on ML adapters.
