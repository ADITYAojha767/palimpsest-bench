"""Evaluation metrics, 5-variant ablation runner, and killswitch gate."""

from palimpsest.eval.ablation import (
    ABLATION_COLUMNS,
    ABLATION_VARIANTS,
    make_synthetic_cover,
    run_ablation_benchmark,
    write_ablation_csv,
)
from palimpsest.eval.killswitch import run_killswitch
from palimpsest.eval.metrics import (
    compute_ber,
    compute_net_goodput_bps,
    compute_psnr,
    compute_ssim,
    naive_detector_accuracy,
)

__all__ = [
    "ABLATION_COLUMNS",
    "ABLATION_VARIANTS",
    "compute_ber",
    "compute_net_goodput_bps",
    "compute_psnr",
    "compute_ssim",
    "make_synthetic_cover",
    "naive_detector_accuracy",
    "run_ablation_benchmark",
    "run_killswitch",
    "write_ablation_csv",
]
