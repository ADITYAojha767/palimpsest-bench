"""Staged A -> B pipeline orchestration, decoder fallback, and state machine."""

from palimpsest.pipeline.decoder import decode_frame, decode_staged
from palimpsest.pipeline.encoder import StagedEncodeResult, encode_frame, encode_staged
from palimpsest.pipeline.state_machine import DecoderStateMachine, StateTransition

__all__ = [
    "DecoderStateMachine",
    "StagedEncodeResult",
    "StateTransition",
    "decode_frame",
    "decode_staged",
    "encode_frame",
    "encode_staged",
]
