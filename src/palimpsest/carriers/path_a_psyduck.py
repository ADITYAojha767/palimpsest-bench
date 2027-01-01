"""Stubbed/pluggable Path A PSyDUCK adapter (d in {1, 2, 3}, FP32 flag)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from palimpsest.carriers.dct_rs import DctRsCarrier
from palimpsest.types import (
    AdapterConfig,
    CarrierMode,
    EmbedResult,
    ExtractResult,
    NotConfiguredError,
    PSYDUCK_VALID_DEPTHS,
)


class PsyduckAdapter:
    """Gated Path A adapter for PSyDUCK (no fake or downloaded weights)."""

    mode = CarrierMode.PSYDUCK

    def __init__(
        self,
        config: AdapterConfig | None = None,
        *,
        baseline_delta: float = 28.0,
        block_subset: str = "all",
    ) -> None:
        self.config = config or AdapterConfig(depth=1, precision="FP32")
        if self.config.depth not in PSYDUCK_VALID_DEPTHS:
            raise ValueError(
                f"PSyDUCK depth d must be in {sorted(PSYDUCK_VALID_DEPTHS)}, got {self.config.depth}"
            )
        if self.config.precision.upper() != "FP32":
            raise ValueError(
                f"PSyDUCK v1.2 requires FP32 precision, got {self.config.precision!r}"
            )
        self._weights_path = (
            Path(self.config.weights_path) if self.config.weights_path is not None else None
        )
        self._weights_available = self._weights_path is not None and self._weights_path.is_file()
        self._fallback: DctRsCarrier | None = None
        self.effective_mode: CarrierMode = CarrierMode.PSYDUCK

        if not self._weights_available:
            if self.config.fallback_to_baseline:
                self._fallback = DctRsCarrier(delta=baseline_delta, block_subset=block_subset)
                self.effective_mode = CarrierMode.BASELINE_DCT
            else:
                raise NotConfiguredError(
                    "PSyDUCK weights are absent "
                    f"(weights_path={self.config.weights_path!r}). Supply verified FP32 "
                    "weights or enable fallback_to_baseline=True."
                )

    @property
    def is_fallback_active(self) -> bool:
        return self._fallback is not None

    def embed(self, image: np.ndarray, frame_bytes: bytes, *, key: str | bytes) -> EmbedResult:
        if self._fallback is not None:
            res = self._fallback.embed(image, frame_bytes, key=key)
            res.extra.update(
                {
                    "requested_mode": self.mode.value,
                    "effective_mode": self.effective_mode.value,
                    "fallback_active": True,
                    "psyduck_depth": self.config.depth,
                    "precision": "FP32",
                }
            )
            return res
        raise NotConfiguredError(
            f"PSyDUCK runtime inference for '{self._weights_path}' is gated pending verified runtime integration."
        )

    def extract(self, image: np.ndarray, n_bytes: int, *, key: str | bytes) -> ExtractResult:
        if self._fallback is not None:
            res = self._fallback.extract(image, n_bytes, key=key)
            res.extra.update(
                {
                    "requested_mode": self.mode.value,
                    "effective_mode": self.effective_mode.value,
                    "fallback_active": True,
                    "psyduck_depth": self.config.depth,
                    "precision": "FP32",
                }
            )
            return res
        raise NotConfiguredError(
            f"PSyDUCK runtime extraction for '{self._weights_path}' is gated pending verified runtime integration."
        )
