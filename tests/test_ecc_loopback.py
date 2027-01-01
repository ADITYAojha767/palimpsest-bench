"""Pure-software CRC-32 + reedsolo error/erasure recovery loopback tests."""

from __future__ import annotations

import os
import random

import pytest

from palimpsest.framing.chunker import (
    chunk_blob_path_a,
    chunk_blob_path_b,
    reassemble_blob_path_a,
    reassemble_blob_path_b,
)
from palimpsest.framing.codec import decode_path_a, decode_path_b, encode_path_a, encode_path_b
from palimpsest.framing.ecc import flag_erasures
from palimpsest.types import (
    ERASURE_TAU,
    PATH_A_FRAME_BYTES,
    PATH_A_MAX_ERASURES,
    PATH_A_MAX_ERRORS,
    PATH_B_FRAME_BYTES,
    PATH_B_MAX_ERASURES,
    PATH_B_MAX_ERRORS,
)


def _flip(data: bytes, positions: list[int]) -> bytes:
    buf = bytearray(data)
    for p in positions:
        buf[p] ^= 0x5A
    return bytes(buf)


def test_erasure_threshold_strictly_below_tau() -> None:
    assert flag_erasures([1.0, ERASURE_TAU, 9.9e-7, 0.0, float("nan")]) == [2, 3, 4]


def test_path_b_errors_and_erasures() -> None:
    frame = encode_path_b(b"LOOPBACK_PB_OK", seq_index=0, total_chunks=1)
    assert decode_path_b(_flip(frame, [0, 7, 15, 31])).ok is True
    assert decode_path_b(_flip(frame, [0, 7, 15, 22, 31])).ok is False

    er_pos = [0, 1, 4, 8, 12, 16, 24, 30]
    assert len(er_pos) == PATH_B_MAX_ERASURES
    confs = [0.0 if i in er_pos else 1.0 for i in range(PATH_B_FRAME_BYTES)]
    res = decode_path_b(_flip(frame, er_pos), confs)
    assert res.ok is True
    assert res.payload == b"LOOPBACK_PB_OK"
    assert res.erasure_count == PATH_B_MAX_ERASURES


def test_path_a_errors_and_erasures() -> None:
    payload = bytes(range(80))
    frame = encode_path_a(payload, link_tag=0x1337)
    assert decode_path_a(_flip(frame, [1, 10, 30, 60, 95])).ok is True
    assert decode_path_a(_flip(frame, [1, 10, 30, 60, 82, 95])).ok is False

    er_pos = [0, 1, 5, 19, 33, 47, 61, 75, 85, 94]
    assert len(er_pos) == PATH_A_MAX_ERASURES
    confs = [1e-8 if i in er_pos else 1.0 for i in range(PATH_A_FRAME_BYTES)]
    res = decode_path_a(_flip(frame, er_pos), confs)
    assert res.ok is True
    assert res.payload == payload
    assert res.erasure_count == PATH_A_MAX_ERASURES


@pytest.mark.parametrize("blob_len", [0, 1, 14, 15, 79, 80, 81, 250])
def test_arbitrary_blob_chunking_with_max_rs_errors(blob_len: int) -> None:
    rng = random.Random(500 + blob_len)
    blob = os.urandom(blob_len)

    frames_b = chunk_blob_path_b(blob)
    dmg_b = [_flip(f, rng.sample(range(PATH_B_FRAME_BYTES), PATH_B_MAX_ERRORS)) for f in frames_b]
    rng.shuffle(dmg_b)
    rec_b, _ = reassemble_blob_path_b(dmg_b)
    assert rec_b == blob

    frames_a = chunk_blob_path_a(blob, link_tag=0xBEEF)
    dmg_a = [_flip(f, rng.sample(range(PATH_A_FRAME_BYTES), PATH_A_MAX_ERRORS)) for f in frames_a]
    rec_a, _ = reassemble_blob_path_a(dmg_a, expected_link_tag=0xBEEF)
    assert rec_a == blob
