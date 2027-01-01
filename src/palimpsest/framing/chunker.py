"""Arbitrary byte-blob chunking & reassembly into Path B / Path A frames."""

from __future__ import annotations

import struct
from collections.abc import Sequence

from palimpsest.framing.codec import (
    decode_path_a,
    decode_path_b,
    encode_path_a,
    encode_path_b,
)
from palimpsest.types import (
    DecodeAttempt,
    ERASURE_TAU,
    FramingError,
    PATH_A_PAYLOAD_BYTES,
    PATH_B_MAGIC,
    PATH_B_PAYLOAD_BYTES,
)

_LEN_PREFIX_FMT = ">I"
_LEN_PREFIX_BYTES = struct.calcsize(_LEN_PREFIX_FMT)


def _split_length_prefixed(blob: bytes, chunk_size: int) -> list[bytes]:
    stream = struct.pack(_LEN_PREFIX_FMT, len(blob)) + blob
    chunks: list[bytes] = []
    for start in range(0, len(stream), chunk_size):
        piece = stream[start : start + chunk_size]
        if len(piece) < chunk_size:
            piece = piece.ljust(chunk_size, b"\x00")
        chunks.append(piece)
    return chunks


def _join_length_prefixed(chunks: Sequence[bytes]) -> bytes:
    stream = b"".join(chunks)
    if len(stream) < _LEN_PREFIX_BYTES:
        raise FramingError("Chunk stream shorter than 4-byte length prefix")
    (blob_len,) = struct.unpack(_LEN_PREFIX_FMT, stream[:_LEN_PREFIX_BYTES])
    if blob_len > len(stream) - _LEN_PREFIX_BYTES:
        raise FramingError(
            f"Declared blob length ({blob_len}) exceeds available bytes "
            f"({len(stream) - _LEN_PREFIX_BYTES})"
        )
    return stream[_LEN_PREFIX_BYTES : _LEN_PREFIX_BYTES + blob_len]


def chunk_blob_path_b(blob: bytes, *, magic: int = PATH_B_MAGIC) -> list[bytes]:
    pieces = _split_length_prefixed(bytes(blob), PATH_B_PAYLOAD_BYTES)
    total = len(pieces)
    if total > 0xFFFF:
        raise FramingError(f"Blob requires {total} Path B chunks (> 65535)")
    return [
        encode_path_b(piece, seq_index=idx, total_chunks=total, magic=magic)
        for idx, piece in enumerate(pieces)
    ]


def reassemble_blob_path_b(
    frames: Sequence[bytes],
    confidences: Sequence[Sequence[float] | None] | None = None,
    *,
    tau: float = ERASURE_TAU,
    expected_magic: int = PATH_B_MAGIC,
) -> tuple[bytes, list[DecodeAttempt]]:
    if not frames:
        raise FramingError("No Path B frames provided")
    attempts: list[DecodeAttempt] = []
    by_seq: dict[int, bytes] = {}
    expected_total: int | None = None
    for idx, frame in enumerate(frames):
        confs = confidences[idx] if confidences is not None else None
        att = decode_path_b(frame, confs, tau=tau, expected_magic=expected_magic)
        attempts.append(att)
        if not att.ok or att.payload is None:
            raise FramingError(f"Path B frame {idx} failed: {att.reason}")
        total = int(att.metadata["total_chunks"])
        seq = int(att.metadata["seq_index"])
        if expected_total is None:
            expected_total = total
        elif expected_total != total:
            raise FramingError(f"Inconsistent total_chunks: {expected_total} vs {total}")
        by_seq[seq] = att.payload
    assert expected_total is not None
    if len(by_seq) != expected_total:
        missing = sorted(set(range(expected_total)) - set(by_seq))
        raise FramingError(f"Missing Path B chunks: {missing}")
    return _join_length_prefixed([by_seq[i] for i in range(expected_total)]), attempts


def chunk_blob_path_a(blob: bytes, *, link_tag: int) -> list[bytes]:
    pieces = _split_length_prefixed(bytes(blob), PATH_A_PAYLOAD_BYTES)
    return [encode_path_a(piece, link_tag=link_tag) for piece in pieces]


def reassemble_blob_path_a(
    frames: Sequence[bytes],
    confidences: Sequence[Sequence[float] | None] | None = None,
    *,
    tau: float = ERASURE_TAU,
    expected_link_tag: int | None = None,
) -> tuple[bytes, list[DecodeAttempt]]:
    if not frames:
        raise FramingError("No Path A frames provided")
    attempts: list[DecodeAttempt] = []
    payloads: list[bytes] = []
    for idx, frame in enumerate(frames):
        confs = confidences[idx] if confidences is not None else None
        att = decode_path_a(frame, confs, tau=tau, expected_link_tag=expected_link_tag)
        attempts.append(att)
        if not att.ok or att.payload is None:
            raise FramingError(f"Path A frame {idx} failed: {att.reason}")
        payloads.append(att.payload)
    return _join_length_prefixed(payloads), attempts
