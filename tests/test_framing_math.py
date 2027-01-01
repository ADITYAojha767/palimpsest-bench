"""Asserts exact 256-bit Path B & 96-byte Path A sums and big-endian layout."""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

import pytest

from palimpsest.framing.codec import encode_path_a, encode_path_b, unpack_path_a, unpack_path_b
from palimpsest.framing.crc import crc32_ieee, verify_crc32
from palimpsest.types import (
    CarrierConfig,
    ERASURE_TAU,
    FRAME_SIZE,
    FramingError,
    PALIMPSEST_SYNC_MAGIC,
    PALIMPSEST_VERSION,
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
)


def test_exact_path_b_256b_and_path_a_96b_sums() -> None:
    assert FRAME_SIZE == (512, 512)
    assert PALIMPSEST_VERSION == "1.2.0"
    assert PALIMPSEST_SYNC_MAGIC == 0x4753
    assert PATH_B_MAGIC == PALIMPSEST_SYNC_MAGIC
    assert ERASURE_TAU == 1e-6

    # Path B: 16 + 16 + 16 + 112 + 32 + 64 = 256 bits = 32 bytes
    assert 16 + 16 + 16 + 112 + 32 + 64 == 256
    assert PATH_B_STRUCT_FMT == ">HHH14sI8s"
    assert struct.calcsize(PATH_B_STRUCT_FMT) == 32
    assert struct.calcsize(PATH_B_BODY_FMT) == 20
    assert struct.calcsize(PATH_B_MSG_FMT) == 24
    assert PATH_B_FRAME_BYTES == 32
    assert PATH_B_FRAME_BITS == 256
    assert PATH_B_PAYLOAD_BYTES == 14
    assert PATH_B_RS_BYTES == 8

    # Path A: 2 + 80 + 4 + 10 = 96 bytes gross / 80 bytes net
    assert 2 + 80 + 4 + 10 == 96
    assert PATH_A_STRUCT_FMT == ">H80sI10s"
    assert struct.calcsize(PATH_A_STRUCT_FMT) == 96
    assert struct.calcsize(PATH_A_BODY_FMT) == 82
    assert struct.calcsize(PATH_A_MSG_FMT) == 86
    assert PATH_A_FRAME_BYTES == 96
    assert PATH_A_FRAME_BITS == 768
    assert PATH_A_PAYLOAD_BYTES == 80
    assert PATH_A_RS_BYTES == 10


def test_config_json_matches_locked_invariants() -> None:
    cfg = CarrierConfig.from_json(Path("configs/default_512.json"))
    assert (cfg.width, cfg.height) == (512, 512)
    assert cfg.erasure_tau == 1e-6
    assert cfg.psyduck_depth in {1, 2, 3}
    assert cfg.psyduck_precision == "FP32"


def test_crc32_ieee_vector() -> None:
    assert crc32_ieee(b"123456789") == 0xCBF43926
    assert crc32_ieee(b"123456789") == (zlib.crc32(b"123456789") & 0xFFFFFFFF)
    assert verify_crc32(b"123456789", 0xCBF43926) is True
    assert verify_crc32(b"123456789", 0xCBF43927) is False


def test_big_endian_pack_unpack_path_b_and_a() -> None:
    pb_payload = bytes(range(14))
    pb = encode_path_b(pb_payload, seq_index=2, total_chunks=9)
    assert len(pb) == 32
    assert pb[:2] == b"\x47\x53"
    assert pb[2:4] == b"\x00\x02"
    assert pb[4:6] == b"\x00\x09"
    assert pb[6:20] == pb_payload
    up_b = unpack_path_b(pb)
    assert up_b.crc32 == crc32_ieee(pb[:20])
    assert len(up_b.parity) == 8

    pa_payload = bytes((i * 11 + 5) % 256 for i in range(80))
    pa = encode_path_a(pa_payload, link_tag=0xCAFE)
    assert len(pa) == 96
    assert pa[:2] == b"\xca\xfe"
    assert pa[2:82] == pa_payload
    up_a = unpack_path_a(pa)
    assert up_a.crc32 == crc32_ieee(pa[:82])
    assert len(up_a.parity) == 10


def test_strict_length_validation() -> None:
    with pytest.raises(FramingError):
        encode_path_b(b"short")
    with pytest.raises(FramingError):
        encode_path_a(b"short", link_tag=1)
