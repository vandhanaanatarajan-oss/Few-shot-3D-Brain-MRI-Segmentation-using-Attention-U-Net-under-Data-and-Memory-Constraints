"""
utils.py — Shared helpers for MRBrainS13 segmentation project.
"""

import os
import random
import logging
import numpy as np
import torch
from pathlib import Path


# ── Label definitions ────────────────────────────────────────────────────────

LABEL_NAMES_DETAILED = {
    0: "Background",
    1: "Cortical Gray Matter",
    2: "Basal Ganglia",
    3: "White Matter",
    4: "WM Lesions",
    5: "CSF",
    6: "Ventricles",
    7: "Cerebellum",
    8: "Brainstem",
}

LABEL_NAMES_COARSE = {
    0: "Background",
    1: "Cortical Gray Matter",
    2: "White Matter",
    3: "CSF",
}

# Colormap for visualisation (one colour per class)
LABEL_COLORS = [
    [0,   0,   0  ],   # 0 Background      – black
    [255, 0,   0  ],   # 1 Cortical GM     – red
    [255, 165, 0  ],   # 2 Basal Ganglia   – orange
    [255, 255, 0  ],   # 3 White Matter    – yellow
    [0,   128, 0  ],   # 4 WM Lesions      – green
    [0,   0,   255],   # 5 CSF             – blue
    [128, 0,   128],   # 6 Ventricles      – purple
    [0,   255, 255],   # 7 Cerebellum      – cyan
    [255, 192, 203],   # 8 Brainstem       – pink
]


def set_seed(seed: int = 42):
    """Ensure reproducibility across all libraries."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_logger(name: str, log_file: str = None) -> logging.Logger:
    """Return a logger that writes to console (and optionally a file)."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    fmt = logging.Formatter(
        "[%(asctime)s] %(levelname)s %(name)s – %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file)
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    return logger


def count_parameters(model: torch.nn.Module) -> int:
    """Return number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def label_to_rgb(label: np.ndarray) -> np.ndarray:
    """
    Convert integer label map [H, W] → RGB image [H, W, 3].
    Useful for visualisation.
    """
    rgb = np.zeros((*label.shape, 3), dtype=np.uint8)
    for cls, color in enumerate(LABEL_COLORS):
        rgb[label == cls] = color
    return rgb


def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)
