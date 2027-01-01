"""Framing layer: IEEE CRC-32, Reed-Solomon ECC, locked codecs, and chunking."""

from palimpsest.framing.chunker import (
    chunk_blob_path_a,
    chunk_blob_path_b,
    reassemble_blob_path_a,
    reassemble_blob_path_b,
)
from palimpsest.framing.codec import (
    bits_to_bytes_with_confidence,
    bytes_to_bits,
    decode_path_a,
    decode_path_b,
    encode_path_a,
    encode_path_b,
    search_path_a_bits,
    search_path_b_bits,
    unpack_path_a,
    unpack_path_b,
)
from palimpsest.framing.crc import crc32_ieee, verify_crc32
from palimpsest.framing.ecc import (
    flag_erasures,
    rs_decode_with_erasures,
    rs_encode,
    rs_parity,
)

__all__ = [
    "bits_to_bytes_with_confidence",
    "bytes_to_bits",
    "chunk_blob_path_a",
    "chunk_blob_path_b",
    "crc32_ieee",
    "decode_path_a",
    "decode_path_b",
    "encode_path_a",
    "encode_path_b",
    "flag_erasures",
    "reassemble_blob_path_a",
    "reassemble_blob_path_b",
    "rs_decode_with_erasures",
    "rs_encode",
    "rs_parity",
    "search_path_a_bits",
    "search_path_b_bits",
    "unpack_path_a",
    "unpack_path_b",
    "verify_crc32",
]
