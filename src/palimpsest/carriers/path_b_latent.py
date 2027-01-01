"""Stubbed/pluggable Path B latent adapter (RoSteALS / VINE interface)."""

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
)

SUPPORTED_LATENT_MODELS: frozenset[str] = frozenset({"RoSteALS", "VINE"})


class LatentAdapter:
    """Gated Path B adapter for RoSteALS / VINE (no fake or downloaded weights)."""

    mode = CarrierMode.LATENT

    def __init__(
        self,
        config: AdapterConfig | None = None,
        *,
        baseline_delta: float = 28.0,
        block_subset: str = "all",
    ) -> None:
        self.config = config or AdapterConfig(model_name="RoSteALS")
        model_name = self.config.model_name or "RoSteALS"
        if model_name not in SUPPORTED_LATENT_MODELS:
            raise ValueError(
                f"Unsupported latent model {model_name!r}; expected {sorted(SUPPORTED_LATENT_MODELS)}"
            )
        self.model_name = model_name
        self._weights_path = (
            Path(self.config.weights_path) if self.config.weights_path is not None else None
        )
        self._weights_available = self._weights_path is not None and self._weights_path.is_file()
        self._fallback: DctRsCarrier | None = None
        self.effective_mode: CarrierMode = CarrierMode.LATENT

        if not self._weights_available:
            if self.config.fallback_to_baseline:
                self._fallback = DctRsCarrier(delta=baseline_delta, block_subset=block_subset)
                self.effective_mode = CarrierMode.BASELINE_DCT
            else:
                raise NotConfiguredError(
                    f"Path B latent ({self.model_name}) weights are absent "
                    f"(weights_path={self.config.weights_path!r}). Supply verified weights "
                    "or enable fallback_to_baseline=True."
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
                    "latent_model": self.model_name,
                }
            )
            return res
        raise NotConfiguredError(
            f"Path B latent ({self.model_name}) inference for '{self._weights_path}' is gated pending verified runtime integration."
        )

    def extract(self, image: np.ndarray, n_bytes: int, *, key: str | bytes) -> ExtractResult:
        if self._fallback is not None:
            res = self._fallback.extract(image, n_bytes, key=key)
            res.extra.update(
                {
                    "requested_mode": self.mode.value,
                    "effective_mode": self.effective_mode.value,
                    "fallback_active": True,
                    "latent_model": self.model_name,
                }
            )
            return res
        raise NotConfiguredError(
            f"Path B latent ({self.model_name}) extraction for '{self._weights_path}' is gated pending verified runtime integration."
        )
