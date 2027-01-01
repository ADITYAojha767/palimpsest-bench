"""Big-endian pack/unpack for Path B (256b / 32B) & Path A (96B gross / 80B net)."""

from __future__ import annotations

import struct
from collections.abc import Sequence

from palimpsest.framing.crc import crc32_ieee, verify_crc32
from palimpsest.framing.ecc import flag_erasures, rs_decode_with_erasures, rs_parity
from palimpsest.types import (
    DecodeAttempt,
    DecodeError,
    ERASURE_TAU,
    FramingError,
    FrameType,
    PATH_A_BODY_FMT,
    PATH_A_FRAME_BITS,
    PATH_A_FRAME_BYTES,
    PATH_A_MSG_FMT,
    PATH_A_PAYLOAD_BYTES,
    PATH_A_RS_BYTES,
    PATH_A_STRUCT_FMT,
    PATH_B_BODY_FMT,
    PATH_B_FRAME_BITS,
    PATH_B_FRAME_BYTES,
    PATH_B_MAGIC,
    PATH_B_MSG_FMT,
    PATH_B_PAYLOAD_BYTES,
    PATH_B_RS_BYTES,
    PATH_B_STRUCT_FMT,
    PathAFrame,
    PathBFrame,
)


def bytes_to_bits(data: bytes) -> list[int]:
    """Convert bytes to MSB-first bit list."""
    bits: list[int] = []
    for byte in data:
        for shift in range(7, -1, -1):
            bits.append((byte >> shift) & 1)
    return bits


def bits_to_bytes_with_confidence(
    bits: Sequence[int],
    bit_confidences: Sequence[float] | None = None,
) -> tuple[bytes, list[float]]:
    """Pack MSB-first bits into bytes, using min bit confidence per byte."""
    n_bytes = len(bits) // 8
    out = bytearray(n_bytes)
    confs: list[float] = []
    for i in range(n_bytes):
        val = 0
        min_c = 1.0
        base = i * 8
        for k in range(8):
            val = (val << 1) | (int(bits[base + k]) & 1)
            if bit_confidences is not None:
                c = float(bit_confidences[base + k])
                if c < min_c or (c != c):
                    min_c = c
        out[i] = val
        confs.append(min_c if bit_confidences is not None else 1.0)
    return bytes(out), confs


# ---------------------------------------------------------------------------
# Path B (256 bits / 32 bytes: >HHH14sI8s)
# ---------------------------------------------------------------------------

def encode_path_b(
    payload: bytes,
    seq_index: int = 0,
    total_chunks: int = 1,
    magic: int = PATH_B_MAGIC,
    *,
    pad: bool = False,
) -> bytes:
    """Pack a Path B Control/Manifest frame to EXACTLY 32 bytes (256 bits)."""
    if not isinstance(payload, (bytes, bytearray, memoryview)):
        raise TypeError("payload must be bytes-like")
    payload_b = bytes(payload)
    if pad and len(payload_b) < PATH_B_PAYLOAD_BYTES:
        payload_b = payload_b.ljust(PATH_B_PAYLOAD_BYTES, b"\x00")
    if len(payload_b) != PATH_B_PAYLOAD_BYTES:
        raise FramingError(
            f"Path B payload must be exactly {PATH_B_PAYLOAD_BYTES} bytes, got {len(payload_b)}"
        )
    if not (0 <= magic <= 0xFFFF):
        raise FramingError(f"magic must fit uint16, got {magic:#x}")
    if not (1 <= total_chunks <= 0xFFFF):
        raise FramingError(f"total_chunks must be in [1, 65535], got {total_chunks}")
    if not (0 <= seq_index < total_chunks):
        raise FramingError(f"seq_index ({seq_index}) must be in [0, {total_chunks})")

    body = struct.pack(PATH_B_BODY_FMT, magic, seq_index, total_chunks, payload_b)
    crc = crc32_ieee(body)
    msg = struct.pack(PATH_B_MSG_FMT, magic, seq_index, total_chunks, payload_b, crc)
    parity = rs_parity(msg, PATH_B_RS_BYTES)
    frame = struct.pack(
        PATH_B_STRUCT_FMT, magic, seq_index, total_chunks, payload_b, crc, parity
    )
    assert len(frame) == PATH_B_FRAME_BYTES
    return frame


def unpack_path_b(frame: bytes) -> PathBFrame:
    if len(frame) != PATH_B_FRAME_BYTES:
        raise FramingError(f"Path B frame must be {PATH_B_FRAME_BYTES} bytes, got {len(frame)}")
    magic, seq_index, total_chunks, payload, crc, parity = struct.unpack(PATH_B_STRUCT_FMT, frame)
    return PathBFrame(magic, seq_index, total_chunks, payload, crc, parity)


def _try_decode_path_b_window(
    window: bytes,
    window_confs: Sequence[float] | None,
    tau: float,
    expected_magic: int,
    offset: int,
    fallback_used: bool,
    use_erasures: bool,
) -> DecodeAttempt:
    if len(window) != PATH_B_FRAME_BYTES:
        return DecodeAttempt(
            ok=False,
            frame_type=FrameType.PATH_B,
            offset=offset,
            fallback_used=fallback_used,
            reason=f"invalid window length {len(window)}",
        )
    flagged = flag_erasures(window_confs, tau=tau) if (use_erasures and window_confs is not None) else []
    try:
        msg, used_erasures, errata_count = rs_decode_with_erasures(
            window,
            PATH_B_RS_BYTES,
            confidences=window_confs if use_erasures else None,
            tau=tau,
            erase_pos=flagged if use_erasures else [],
        )
    except DecodeError as exc:
        return DecodeAttempt(
            ok=False,
            frame_type=FrameType.PATH_B,
            erasure_positions=tuple(flagged),
            erasure_count=len(flagged),
            offset=offset,
            fallback_used=fallback_used,
            reason=str(exc),
        )

    magic, seq_index, total_chunks, payload, crc = struct.unpack(PATH_B_MSG_FMT, msg)
    body = struct.pack(PATH_B_BODY_FMT, magic, seq_index, total_chunks, payload)
    if not verify_crc32(body, crc):
        return DecodeAttempt(
            ok=False,
            frame_type=FrameType.PATH_B,
            erasure_positions=tuple(used_erasures),
            erasure_count=len(used_erasures),
            corrected_errors=errata_count,
            offset=offset,
            fallback_used=fallback_used,
            reason="CRC-32 mismatch",
        )
    if magic != expected_magic:
        return DecodeAttempt(
            ok=False,
            frame_type=FrameType.PATH_B,
            erasure_positions=tuple(used_erasures),
            erasure_count=len(used_erasures),
            corrected_errors=errata_count,
            offset=offset,
            fallback_used=fallback_used,
            reason=f"magic mismatch: {magic:#06x} != {expected_magic:#06x}",
        )
    if total_chunks < 1 or not (0 <= seq_index < total_chunks):
        return DecodeAttempt(
            ok=False,
            frame_type=FrameType.PATH_B,
            erasure_positions=tuple(used_erasures),
            erasure_count=len(used_erasures),
            corrected_errors=errata_count,
            offset=offset,
            fallback_used=fallback_used,
            reason=f"invalid chunk bounds seq={seq_index}, total={total_chunks}",
        )

    parity = rs_parity(msg, PATH_B_RS_BYTES)
    repaired = struct.pack(
        PATH_B_STRUCT_FMT, magic, seq_index, total_chunks, payload, crc, parity
    )
    return DecodeAttempt(
        ok=True,
        frame_type=FrameType.PATH_B,
        frame_bytes=repaired,
        payload=payload,
        metadata={
            "magic": magic,
            "seq_index": seq_index,
            "total_chunks": total_chunks,
            "crc32": crc,
        },
        erasure_positions=tuple(used_erasures),
        erasure_count=len(used_erasures),
        corrected_errors=errata_count,
        fallback_used=fallback_used,
        offset=offset,
        reason="ok",
    )


def decode_path_b(
    raw: bytes,
    confidences: Sequence[float] | None = None,
    *,
    tau: float = ERASURE_TAU,
    expected_magic: int = PATH_B_MAGIC,
    allow_fallback: bool = True,
) -> DecodeAttempt:
    """Decode Path B with APC-style erasures & header-independent candidate search."""
    raw_b = bytes(raw)
    if len(raw_b) < PATH_B_FRAME_BYTES:
        return DecodeAttempt(
            ok=False,
            frame_type=FrameType.PATH_B,
            reason=f"buffer too short: {len(raw_b)} < {PATH_B_FRAME_BYTES}",
        )

    c0 = confidences[:PATH_B_FRAME_BYTES] if confidences is not None else None
    primary = _try_decode_path_b_window(
        raw_b[:PATH_B_FRAME_BYTES], c0, tau, expected_magic, 0, False, True
    )
    if primary.ok or not allow_fallback:
        return primary

    if c0 is not None and flag_erasures(c0, tau=tau):
        unerased = _try_decode_path_b_window(
            raw_b[:PATH_B_FRAME_BYTES], c0, tau, expected_magic, 0, True, False
        )
        if unerased.ok:
            return unerased

    for offset in range(1, len(raw_b) - PATH_B_FRAME_BYTES + 1):
        cw = (
            confidences[offset : offset + PATH_B_FRAME_BYTES]
            if confidences is not None
            else None
        )
        cand = _try_decode_path_b_window(
            raw_b[offset : offset + PATH_B_FRAME_BYTES], cw, tau, expected_magic, offset, True, True
        )
        if cand.ok:
            return cand
        if cw is not None and flag_erasures(cw, tau=tau):
            cand_u = _try_decode_path_b_window(
                raw_b[offset : offset + PATH_B_FRAME_BYTES],
                cw,
                tau,
                expected_magic,
                offset,
                True,
                False,
            )
            if cand_u.ok:
                return cand_u
    return primary


def search_path_b_bits(
    bits: Sequence[int],
    bit_confidences: Sequence[float] | None = None,
    *,
    tau: float = ERASURE_TAU,
    expected_magic: int = PATH_B_MAGIC,
) -> DecodeAttempt:
    """Header-independent bit-offset sliding search for a 256-bit Path B frame."""
    if len(bits) < PATH_B_FRAME_BITS:
        return DecodeAttempt(
            ok=False,
            frame_type=FrameType.PATH_B,
            reason=f"bitstream too short: {len(bits)} < {PATH_B_FRAME_BITS}",
        )
    last = DecodeAttempt(ok=False, frame_type=FrameType.PATH_B, reason="no valid Path B frame found")
    for bit_offset in range(0, len(bits) - PATH_B_FRAME_BITS + 1):
        wb = bits[bit_offset : bit_offset + PATH_B_FRAME_BITS]
        wc = (
            bit_confidences[bit_offset : bit_offset + PATH_B_FRAME_BITS]
            if bit_confidences is not None
            else None
        )
        win_bytes, win_confs = bits_to_bytes_with_confidence(wb, wc)
        att = _try_decode_path_b_window(
            win_bytes,
            win_confs if bit_confidences is not None else None,
            tau,
            expected_magic,
            bit_offset,
            bit_offset != 0,
            True,
        )
        if att.ok:
            return att
        if bit_confidences is not None and flag_erasures(win_confs, tau=tau):
            att_u = _try_decode_path_b_window(
                win_bytes, win_confs, tau, expected_magic, bit_offset, True, False
            )
            if att_u.ok:
                return att_u
        if bit_offset == 0:
            last = att
    return last


# ---------------------------------------------------------------------------
# Path A (96 bytes gross / 80 bytes net: >H80sI10s)
# ---------------------------------------------------------------------------

def encode_path_a(
    payload: bytes,
    link_tag: int,
    *,
    pad: bool = False,
) -> bytes:
    """Pack a Path A Bulk Payload frame to EXACTLY 96 bytes gross / 80 bytes net."""
    if not isinstance(payload, (bytes, bytearray, memoryview)):
        raise TypeError("payload must be bytes-like")
    payload_b = bytes(payload)
    if pad and len(payload_b) < PATH_A_PAYLOAD_BYTES:
        payload_b = payload_b.ljust(PATH_A_PAYLOAD_BYTES, b"\x00")
    if len(payload_b) != PATH_A_PAYLOAD_BYTES:
        raise FramingError(
            f"Path A payload must be exactly {PATH_A_PAYLOAD_BYTES} bytes, got {len(payload_b)}"
        )
    if not (0 <= link_tag <= 0xFFFF):
        raise FramingError(f"link_tag must fit uint16, got {link_tag:#x}")

    body = struct.pack(PATH_A_BODY_FMT, link_tag, payload_b)
    crc = crc32_ieee(body)
    msg = struct.pack(PATH_A_MSG_FMT, link_tag, payload_b, crc)
    parity = rs_parity(msg, PATH_A_RS_BYTES)
    frame = struct.pack(PATH_A_STRUCT_FMT, link_tag, payload_b, crc, parity)
    assert len(frame) == PATH_A_FRAME_BYTES
    return frame


def unpack_path_a(frame: bytes) -> PathAFrame:
    if len(frame) != PATH_A_FRAME_BYTES:
        raise FramingError(f"Path A frame must be {PATH_A_FRAME_BYTES} bytes, got {len(frame)}")
    link_tag, payload, crc, parity = struct.unpack(PATH_A_STRUCT_FMT, frame)
    return PathAFrame(link_tag, payload, crc, parity)


def _try_decode_path_a_window(
    window: bytes,
    window_confs: Sequence[float] | None,
    tau: float,
    expected_link_tag: int | None,
    offset: int,
    fallback_used: bool,
    use_erasures: bool,
) -> DecodeAttempt:
    if len(window) != PATH_A_FRAME_BYTES:
        return DecodeAttempt(
            ok=False,
            frame_type=FrameType.PATH_A,
            offset=offset,
            fallback_used=fallback_used,
            reason=f"invalid window length {len(window)}",
        )
    flagged = flag_erasures(window_confs, tau=tau) if (use_erasures and window_confs is not None) else []
    try:
        msg, used_erasures, errata_count = rs_decode_with_erasures(
            window,
            PATH_A_RS_BYTES,
            confidences=window_confs if use_erasures else None,
            tau=tau,
            erase_pos=flagged if use_erasures else [],
        )
    except DecodeError as exc:
        return DecodeAttempt(
            ok=False,
            frame_type=FrameType.PATH_A,
            erasure_positions=tuple(flagged),
            erasure_count=len(flagged),
            offset=offset,
            fallback_used=fallback_used,
            reason=str(exc),
        )

    link_tag, payload, crc = struct.unpack(PATH_A_MSG_FMT, msg)
    body = struct.pack(PATH_A_BODY_FMT, link_tag, payload)
    if not verify_crc32(body, crc):
        return DecodeAttempt(
            ok=False,
            frame_type=FrameType.PATH_A,
            erasure_positions=tuple(used_erasures),
            erasure_count=len(used_erasures),
            corrected_errors=errata_count,
            offset=offset,
            fallback_used=fallback_used,
            reason="CRC-32 mismatch",
        )
    if expected_link_tag is not None and link_tag != expected_link_tag:
        return DecodeAttempt(
            ok=False,
            frame_type=FrameType.PATH_A,
            erasure_positions=tuple(used_erasures),
            erasure_count=len(used_erasures),
            corrected_errors=errata_count,
            offset=offset,
            fallback_used=fallback_used,
            reason=f"link_tag mismatch: {link_tag:#06x} != {expected_link_tag:#06x}",
        )

    parity = rs_parity(msg, PATH_A_RS_BYTES)
    repaired = struct.pack(PATH_A_STRUCT_FMT, link_tag, payload, crc, parity)
    return DecodeAttempt(
        ok=True,
        frame_type=FrameType.PATH_A,
        frame_bytes=repaired,
        payload=payload,
        metadata={"link_tag": link_tag, "crc32": crc},
        erasure_positions=tuple(used_erasures),
        erasure_count=len(used_erasures),
        corrected_errors=errata_count,
        fallback_used=fallback_used,
        offset=offset,
        reason="ok",
    )


def decode_path_a(
    raw: bytes,
    confidences: Sequence[float] | None = None,
    *,
    tau: float = ERASURE_TAU,
    expected_link_tag: int | None = None,
    allow_fallback: bool = True,
) -> DecodeAttempt:
    """Decode Path A with APC-style erasures & header-independent candidate search."""
    raw_b = bytes(raw)
    if len(raw_b) < PATH_A_FRAME_BYTES:
        return DecodeAttempt(
            ok=False,
            frame_type=FrameType.PATH_A,
            reason=f"buffer too short: {len(raw_b)} < {PATH_A_FRAME_BYTES}",
        )

    c0 = confidences[:PATH_A_FRAME_BYTES] if confidences is not None else None
    primary = _try_decode_path_a_window(
        raw_b[:PATH_A_FRAME_BYTES], c0, tau, expected_link_tag, 0, False, True
    )
    if primary.ok or not allow_fallback:
        return primary

    if c0 is not None and flag_erasures(c0, tau=tau):
        unerased = _try_decode_path_a_window(
            raw_b[:PATH_A_FRAME_BYTES], c0, tau, expected_link_tag, 0, True, False
        )
        if unerased.ok:
            return unerased

    for offset in range(1, len(raw_b) - PATH_A_FRAME_BYTES + 1):
        cw = (
            confidences[offset : offset + PATH_A_FRAME_BYTES]
            if confidences is not None
            else None
        )
        cand = _try_decode_path_a_window(
            raw_b[offset : offset + PATH_A_FRAME_BYTES],
            cw,
            tau,
            expected_link_tag,
            offset,
            True,
            True,
        )
        if cand.ok:
            return cand
        if cw is not None and flag_erasures(cw, tau=tau):
            cand_u = _try_decode_path_a_window(
                raw_b[offset : offset + PATH_A_FRAME_BYTES],
                cw,
                tau,
                expected_link_tag,
                offset,
                True,
                False,
            )
            if cand_u.ok:
                return cand_u
    return primary


def search_path_a_bits(
    bits: Sequence[int],
    bit_confidences: Sequence[float] | None = None,
    *,
    tau: float = ERASURE_TAU,
    expected_link_tag: int | None = None,
) -> DecodeAttempt:
    """Header-independent bit-offset sliding search for a 768-bit Path A frame."""
    if len(bits) < PATH_A_FRAME_BITS:
        return DecodeAttempt(
            ok=False,
            frame_type=FrameType.PATH_A,
            reason=f"bitstream too short: {len(bits)} < {PATH_A_FRAME_BITS}",
        )
    last = DecodeAttempt(ok=False, frame_type=FrameType.PATH_A, reason="no valid Path A frame found")
    for bit_offset in range(0, len(bits) - PATH_A_FRAME_BITS + 1):
        wb = bits[bit_offset : bit_offset + PATH_A_FRAME_BITS]
        wc = (
            bit_confidences[bit_offset : bit_offset + PATH_A_FRAME_BITS]
            if bit_confidences is not None
            else None
        )
        win_bytes, win_confs = bits_to_bytes_with_confidence(wb, wc)
        att = _try_decode_path_a_window(
            win_bytes,
            win_confs if bit_confidences is not None else None,
            tau,
            expected_link_tag,
            bit_offset,
            bit_offset != 0,
            True,
        )
        if att.ok:
            return att
        if bit_confidences is not None and flag_erasures(win_confs, tau=tau):
            att_u = _try_decode_path_a_window(
                win_bytes, win_confs, tau, expected_link_tag, bit_offset, True, False
            )
            if att_u.ok:
                return att_u
        if bit_offset == 0:
            last = att
    return last
