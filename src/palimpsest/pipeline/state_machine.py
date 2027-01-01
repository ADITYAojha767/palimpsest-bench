"""Explicit decoder state transitions & APC-style erasure gate logic."""

from __future__ import annotations

from dataclasses import dataclass

from palimpsest.types import DecoderState, ERASURE_TAU

ALLOWED_TRANSITIONS: dict[DecoderState, frozenset[DecoderState]] = {
    DecoderState.IDLE: frozenset({DecoderState.SYNC_SEARCH, DecoderState.REJECTED}),
    DecoderState.SYNC_SEARCH: frozenset(
        {DecoderState.MANIFEST_LOCKED, DecoderState.BASELINE_FALLBACK, DecoderState.REJECTED}
    ),
    DecoderState.MANIFEST_LOCKED: frozenset(
        {
            DecoderState.BULK_DECODE,
            DecoderState.B_ONLY_FALLBACK,
            DecoderState.COMPLETE,
            DecoderState.REJECTED,
        }
    ),
    DecoderState.BASELINE_FALLBACK: frozenset(
        {DecoderState.MANIFEST_LOCKED, DecoderState.REJECTED}
    ),
    DecoderState.BULK_DECODE: frozenset(
        {DecoderState.COMPLETE, DecoderState.B_ONLY_FALLBACK, DecoderState.REJECTED}
    ),
    DecoderState.B_ONLY_FALLBACK: frozenset({DecoderState.IDLE}),
    DecoderState.COMPLETE: frozenset({DecoderState.IDLE}),
    DecoderState.REJECTED: frozenset({DecoderState.IDLE}),
}


@dataclass(frozen=True, slots=True)
class StateTransition:
    src: DecoderState
    dst: DecoderState
    reason: str


class DecoderStateMachine:
    """Explicit state machine enforcing manifest-first & erasure-safe gating."""

    def __init__(self, *, erasure_tau: float = ERASURE_TAU, max_erasure_ratio: float = 0.5) -> None:
        self.state: DecoderState = DecoderState.IDLE
        self.erasure_tau = erasure_tau
        self.max_erasure_ratio = max_erasure_ratio
        self.history: list[StateTransition] = []

    def erasure_gate_allows(self, erasure_count: int, frame_bytes: int) -> bool:
        """Return True iff flagged erasure fraction is within the soft-gate limit."""
        if frame_bytes <= 0:
            return False
        return (erasure_count / frame_bytes) <= self.max_erasure_ratio

    def transition(self, dst: DecoderState, reason: str = "") -> DecoderState:
        if dst not in ALLOWED_TRANSITIONS[self.state]:
            raise ValueError(
                f"Invalid state transition: {self.state.value} -> {dst.value}"
            )
        self.history.append(StateTransition(self.state, dst, reason))
        self.state = dst
        return self.state

    def labels(self) -> tuple[str, ...]:
        return tuple(f"{t.src.value}->{t.dst.value}" for t in self.history)

    def reset(self) -> None:
        self.state = DecoderState.IDLE
        self.history.clear()
