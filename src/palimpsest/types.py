"""Locked v1.2 invariants, configuration dataclasses, key bundles, and reports."""

from __future__ import annotations

import hashlib
import json
import struct
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Locked v1.2 Carrier & Framing Invariants (DO NOT MODIFY)
# ---------------------------------------------------------------------------

PALIMPSEST_VERSION: str = "1.2.0"
PALIMPSEST_SYNC_MAGIC: int = 0x4753

FRAME_WIDTH: int = 512
FRAME_HEIGHT: int = 512
FRAME_SIZE: tuple[int, int] = (FRAME_HEIGHT, FRAME_WIDTH)

# Path B: Control / Manifest Frame — EXACTLY 256 bits (32 bytes, >HHH14sI8s)
PATH_B_MAGIC: int = PALIMPSEST_SYNC_MAGIC
PATH_B_BODY_FMT: str = ">HHH14s"
PATH_B_MSG_FMT: str = ">HHH14sI"
PATH_B_STRUCT_FMT: str = ">HHH14sI8s"
PATH_B_BODY_BYTES: int = 20
PATH_B_MSG_BYTES: int = 24
PATH_B_PAYLOAD_BYTES: int = 14
PATH_B_CRC_BYTES: int = 4
PATH_B_RS_BYTES: int = 8
PATH_B_FRAME_BYTES: int = 32
PATH_B_FRAME_BITS: int = PATH_B_FRAME_BYTES * 8  # 256 bits
PATH_B_MAX_ERRORS: int = PATH_B_RS_BYTES // 2    # 4 symbol errors
PATH_B_MAX_ERASURES: int = PATH_B_RS_BYTES       # 8 erasures

# Path A: Bulk Payload Frame — EXACTLY 96 bytes gross / 80 bytes net (>H80sI10s)
PATH_A_BODY_FMT: str = ">H80s"
PATH_A_MSG_FMT: str = ">H80sI"
PATH_A_STRUCT_FMT: str = ">H80sI10s"
PATH_A_BODY_BYTES: int = 82
PATH_A_MSG_BYTES: int = 86
PATH_A_PAYLOAD_BYTES: int = 80
PATH_A_CRC_BYTES: int = 4
PATH_A_RS_BYTES: int = 10
PATH_A_FRAME_BYTES: int = 96
PATH_A_FRAME_BITS: int = PATH_A_FRAME_BYTES * 8  # 768 bits
PATH_A_MAX_ERRORS: int = PATH_A_RS_BYTES // 2    # 5 symbol errors
PATH_A_MAX_ERASURES: int = PATH_A_RS_BYTES       # 10 erasures

# APC-style erasure flagging threshold
ERASURE_TAU: float = 1e-6

# Staged single-frame 512x512 DCT block allocation (64x64 = 4,096 blocks total)
STAGED_PATH_A_REDUNDANCY: int = 3  # 768 * 3 = 2,304 blocks
STAGED_PATH_B_REDUNDANCY: int = 7  # 256 * 7 = 1,792 blocks

# Supported PSyDUCK embedding depths (v1.2 guardrail)
PSYDUCK_VALID_DEPTHS: frozenset[int] = frozenset({1, 2, 3})

assert struct.calcsize(PATH_B_BODY_FMT) == PATH_B_BODY_BYTES
assert struct.calcsize(PATH_B_MSG_FMT) == PATH_B_MSG_BYTES
assert struct.calcsize(PATH_B_STRUCT_FMT) == PATH_B_FRAME_BYTES
assert struct.calcsize(PATH_A_BODY_FMT) == PATH_A_BODY_BYTES
assert struct.calcsize(PATH_A_MSG_FMT) == PATH_A_MSG_BYTES
assert struct.calcsize(PATH_A_STRUCT_FMT) == PATH_A_FRAME_BYTES
assert (
    PATH_A_FRAME_BITS * STAGED_PATH_A_REDUNDANCY
    + PATH_B_FRAME_BITS * STAGED_PATH_B_REDUNDANCY
    == 4096
)


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class CarrierMode(str, Enum):
    """Supported carrier and pipeline modes."""

    PNG_LSB = "PNG_LSB"
    BASELINE_DCT = "BASELINE_DCT"
    PSYDUCK = "PSYDUCK"
    LATENT = "LATENT"
    STAGED_A_B = "STAGED_A_B"
    B_ONLY = "B_ONLY"


class FrameType(str, Enum):
    PATH_B = "PATH_B"
    PATH_A = "PATH_A"


class DecoderState(str, Enum):
    """Explicit pipeline decoder state machine states."""

    IDLE = "IDLE"
    SYNC_SEARCH = "SYNC_SEARCH"
    MANIFEST_LOCKED = "MANIFEST_LOCKED"
    BULK_DECODE = "BULK_DECODE"
    B_ONLY_FALLBACK = "B_ONLY_FALLBACK"
    BASELINE_FALLBACK = "BASELINE_FALLBACK"
    COMPLETE = "COMPLETE"
    REJECTED = "REJECTED"


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class PalimpsestError(Exception):
    """Base exception for palimpsest-codec."""


class NotConfiguredError(PalimpsestError):
    """Raised when an optional ML adapter (PSyDUCK / RoSteALS / VINE) lacks weights."""


class FramingError(PalimpsestError):
    """Base error for framing, packing, CRC-32, or RS failures."""


class CRCError(FramingError):
    """Raised when IEEE CRC-32 verification fails."""


class DecodeError(FramingError):
    """Raised when Reed-Solomon decoding fails or exceeds correction capacity."""


# ---------------------------------------------------------------------------
# Config & Key Dataclasses
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class CarrierConfig:
    """Validated v1.2 carrier configuration (matches ``configs/default_512.json``)."""

    width: int = FRAME_WIDTH
    height: int = FRAME_HEIGHT
    default_format: str = "PNG"
    dct_delta: float = 28.0
    dct_coeff_a: tuple[int, int] = (2, 3)
    dct_coeff_b: tuple[int, int] = (3, 2)
    staged_path_a_redundancy: int = STAGED_PATH_A_REDUNDANCY
    staged_path_b_redundancy: int = STAGED_PATH_B_REDUNDANCY
    erasure_tau: float = ERASURE_TAU
    psyduck_depth: int = 1
    psyduck_precision: str = "FP32"
    latent_model: str = "RoSteALS"

    def __post_init__(self) -> None:
        if (self.height, self.width) != FRAME_SIZE:
            raise ValueError(f"v1.2 requires 512x512 frames, got {(self.width, self.height)}")
        if self.psyduck_depth not in PSYDUCK_VALID_DEPTHS:
            raise ValueError(f"PSyDUCK depth must be in {sorted(PSYDUCK_VALID_DEPTHS)}")
        if self.psyduck_precision.upper() != "FP32":
            raise ValueError("PSyDUCK v1.2 guardrail requires FP32 precision")
        if self.dct_delta <= 0:
            raise ValueError("dct_delta must be > 0")

    @classmethod
    def from_json(cls, path: Path | str) -> CarrierConfig:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        c = data.get("carrier", {})
        f = data.get("framing", {})
        a = data.get("adapters", {})
        pa = a.get("path_a_psyduck", {})
        pb = a.get("path_b_latent", {})
        return cls(
            width=int(c.get("width", FRAME_WIDTH)),
            height=int(c.get("height", FRAME_HEIGHT)),
            default_format=str(c.get("default_format", "PNG")),
            dct_delta=float(c.get("dct_delta", 28.0)),
            dct_coeff_a=tuple(c.get("dct_coeff_a", [2, 3])),  # type: ignore[arg-type]
            dct_coeff_b=tuple(c.get("dct_coeff_b", [3, 2])),  # type: ignore[arg-type]
            staged_path_a_redundancy=int(
                c.get("staged_path_a_redundancy", STAGED_PATH_A_REDUNDANCY)
            ),
            staged_path_b_redundancy=int(
                c.get("staged_path_b_redundancy", STAGED_PATH_B_REDUNDANCY)
            ),
            erasure_tau=float(f.get("erasure_tau", ERASURE_TAU)),
            psyduck_depth=int(pa.get("default_depth", 1)),
            psyduck_precision=str(pa.get("precision", "FP32")),
            latent_model=str(pb.get("default_model", "RoSteALS")),
        )


@dataclass(frozen=True, slots=True)
class KeyBundle:
    """Domain-separated keys for Path B control and Path A bulk frames."""

    path_b_key: bytes
    path_a_key: bytes
    link_tag: int = 0x0001
    expected_magic: int = PATH_B_MAGIC

    def __post_init__(self) -> None:
        if not (0 <= self.link_tag <= 0xFFFF):
            raise ValueError(f"link_tag must fit uint16, got {self.link_tag:#x}")
        if not (0 <= self.expected_magic <= 0xFFFF):
            raise ValueError(f"expected_magic must fit uint16, got {self.expected_magic:#x}")

    @classmethod
    def from_master(
        cls,
        master_key: str | bytes,
        *,
        link_tag: int | None = None,
        expected_magic: int = PATH_B_MAGIC,
    ) -> KeyBundle:
        raw = master_key.encode("utf-8") if isinstance(master_key, str) else bytes(master_key)
        kb = hashlib.sha256(b"palimpsest:v1.2:path_b\x00" + raw).digest()
        ka = hashlib.sha256(b"palimpsest:v1.2:path_a\x00" + raw).digest()
        tag = (
            int.from_bytes(hashlib.sha256(b"palimpsest:v1.2:link_tag\x00" + raw).digest()[:2], "big")
            if link_tag is None
            else int(link_tag)
        )
        return cls(path_b_key=kb, path_a_key=ka, link_tag=tag, expected_magic=expected_magic)


@dataclass(frozen=True, slots=True)
class AdapterConfig:
    """Configuration for pluggable ML adapters (Path A PSyDUCK, Path B RoSteALS/VINE)."""

    weights_path: Path | str | None = None
    depth: int = 1
    precision: str = "FP32"
    model_name: str | None = None
    fallback_to_baseline: bool = True
    device: str = "cpu"
    extra: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Frame, Carrier, and Report Dataclasses
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class PathBFrame:
    magic: int
    seq_index: int
    total_chunks: int
    payload: bytes
    crc32: int
    parity: bytes

    def __post_init__(self) -> None:
        if len(self.payload) != PATH_B_PAYLOAD_BYTES:
            raise FramingError(f"Path B payload must be {PATH_B_PAYLOAD_BYTES} bytes")
        if len(self.parity) != PATH_B_RS_BYTES:
            raise FramingError(f"Path B RS parity must be {PATH_B_RS_BYTES} bytes")


@dataclass(frozen=True, slots=True)
class PathAFrame:
    link_tag: int
    payload: bytes
    crc32: int
    parity: bytes

    def __post_init__(self) -> None:
        if len(self.payload) != PATH_A_PAYLOAD_BYTES:
            raise FramingError(f"Path A payload must be {PATH_A_PAYLOAD_BYTES} bytes")
        if len(self.parity) != PATH_A_RS_BYTES:
            raise FramingError(f"Path A RS parity must be {PATH_A_RS_BYTES} bytes")


@dataclass(frozen=True, slots=True)
class DecodeAttempt:
    ok: bool
    frame_type: FrameType
    frame_bytes: bytes | None = None
    payload: bytes | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    erasure_positions: tuple[int, ...] = ()
    erasure_count: int = 0
    corrected_errors: int = 0
    fallback_used: bool = False
    offset: int = 0
    reason: str = ""


@dataclass(slots=True)
class EmbedResult:
    image: np.ndarray
    carrier: CarrierMode
    bits_embedded: int
    encode_ms: float
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ExtractResult:
    raw_bytes: bytes
    confidences: list[float]
    erasure_positions: list[int]
    decode_ms: float
    carrier: CarrierMode
    raw_bits: list[int] = field(default_factory=list)
    bit_confidences: list[float] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class PalimpsestVerifyReport:
    """Structured outcome returned by ``pipeline.decoder``."""

    ok: bool
    mode: str  # "A_AND_B", "B_ONLY", or "REJECTED"
    state: DecoderState
    verify_pct: float
    manifest_bytes: bytes | None
    recovered_bytes: bytes | None
    path_b_attempt: DecodeAttempt
    path_a_attempt: DecodeAttempt | None
    fallback_used: bool
    erasure_count: int
    latency_ms: float
    net_goodput_bps: float
    transitions: tuple[str, ...] = ()
    reason: str = ""
