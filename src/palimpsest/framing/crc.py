"""Strict IEEE 802.3 CRC-32 helpers (4 bytes / 32 bits)."""

from __future__ import annotations

import zlib


def crc32_ieee(data: bytes) -> int:
    """Return unsigned 32-bit IEEE CRC-32 checksum for ``data``."""
    return zlib.crc32(data) & 0xFFFFFFFF


def verify_crc32(data: bytes, expected_crc: int) -> bool:
    """Return True iff the IEEE CRC-32 of ``data`` matches ``expected_crc``."""
    return crc32_ieee(data) == (expected_crc & 0xFFFFFFFF)
