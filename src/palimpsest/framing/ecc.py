"""Reed-Solomon ECC wrappers with APC-style erasure thresholding."""

from __future__ import annotations

import math
from collections.abc import Sequence

from reedsolo import RSCodec, ReedSolomonError

from palimpsest.types import DecodeError, ERASURE_TAU

_CODEC_CACHE: dict[int, RSCodec] = {}


def get_rs_codec(nsym: int) -> RSCodec:
    if nsym <= 0 or nsym >= 255:
        raise ValueError(f"nsym must be in [1, 254], got {nsym}")
    codec = _CODEC_CACHE.get(nsym)
    if codec is None:
        codec = RSCodec(nsym)
        _CODEC_CACHE[nsym] = codec
    return codec


def flag_erasures(
    confidences: Sequence[float] | None,
    tau: float = ERASURE_TAU,
) -> list[int]:
    """Flag byte positions whose confidence is strictly below ``tau`` (or NaN)."""
    if confidences is None:
        return []
    erasures: list[int] = []
    for idx, score in enumerate(confidences):
        val = float(score)
        if math.isnan(val) or val < tau:
            erasures.append(idx)
    return erasures


def rs_encode(message: bytes, nsym: int) -> bytes:
    """Return full RS codeword (``message + nsym parity bytes``)."""
    return bytes(get_rs_codec(nsym).encode(message))


def rs_parity(message: bytes, nsym: int) -> bytes:
    """Return only the ``nsym`` RS parity bytes for ``message``."""
    return rs_encode(message, nsym)[-nsym:]


def rs_decode_with_erasures(
    frame: bytes,
    nsym: int,
    confidences: Sequence[float] | None = None,
    tau: float = ERASURE_TAU,
    erase_pos: Sequence[int] | None = None,
) -> tuple[bytes, list[int], int]:
    """Decode ``frame`` with APC-style erasure positions before ``reedsolo`` decode."""
    if erase_pos is not None:
        positions = [int(i) for i in erase_pos if 0 <= int(i) < len(frame)]
    else:
        positions = [i for i in flag_erasures(confidences, tau=tau) if i < len(frame)]

    if len(positions) > nsym:
        raise DecodeError(
            f"Erasure count ({len(positions)}) exceeds RS parity capacity ({nsym})"
        )

    codec = get_rs_codec(nsym)
    try:
        decoded_msg, _decoded_full, errata_pos = codec.decode(
            frame, erase_pos=positions if positions else None
        )
    except ReedSolomonError as exc:
        raise DecodeError(f"Reed-Solomon decode failed: {exc}") from exc

    return bytes(decoded_msg), positions, len(errata_pos)
