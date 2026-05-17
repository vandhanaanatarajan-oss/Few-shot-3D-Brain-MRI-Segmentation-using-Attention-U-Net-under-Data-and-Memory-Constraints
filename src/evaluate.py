"""
evaluate.py — Quantitative evaluation metrics for brain segmentation.

Metrics implemented:
    - Dice Similarity Coefficient (DSC)   – primary metric
    - Hausdorff Distance 95 (HD95)        – surface distance metric
    - Precision & Recall per class

All metrics are computed per-class and averaged over foreground classes.
"""

import torch
import numpy as np
from medpy.metric.binary import hd95 as medpy_hd95

from utils import LABEL_NAMES_DETAILED


# ══════════════════════════════════════════════════════════════════════════════
#  Dice score
# ══════════════════════════════════════════════════════════════════════════════

def dice_score(pred, target, smooth=1e-5):
    """
    Binary Dice between two boolean / 0-1 numpy arrays.
    """
    intersection = (pred & target).sum()
    return (2.0 * intersection + smooth) / (pred.sum() + target.sum() + smooth)


def compute_dice_per_class(pred, target, num_classes=9):
    """
    Per-class Dice from integer label tensors.

    Args:
        pred    : [B, D, H, W] or [D, H, W]  integer predictions
        target  : same shape as pred          integer ground-truth
        num_classes : number of classes

    Returns:
        dice : Tensor [num_classes]
    """
    pred   = pred.cpu()
    target = target.cpu()
    scores = torch.zeros(num_classes)

    for c in range(num_classes):
        p = (pred == c)
        t = (target == c)
        if t.sum() == 0 and p.sum() == 0:
            scores[c] = 1.0       # both empty → perfect
        elif t.sum() == 0:
            scores[c] = 0.0       # GT empty but pred not → FP
        else:
            intersection = (p & t).sum().float()
            scores[c] = (2.0 * intersection + 1e-5) / (p.sum() + t.sum() + 1e-5)

    return scores


# ══════════════════════════════════════════════════════════════════════════════
#  Hausdorff Distance 95
# ══════════════════════════════════════════════════════════════════════════════

def compute_hd95_per_class(pred_np, target_np, num_classes=9, voxel_spacing=(1.0,1.0,1.0)):
    """
    Compute 95th-percentile Hausdorff distance per class.

    Args:
        pred_np   : [D, H, W] numpy int array
        target_np : [D, H, W] numpy int array
        voxel_spacing : physical voxel size in mm

    Returns:
        hd95_scores : np.ndarray [num_classes]  (NaN if class absent)
    """
    scores = np.full(num_classes, np.nan)
    for c in range(1, num_classes):       # skip background
        p = (pred_np == c)
        t = (target_np == c)
        if p.sum() == 0 or t.sum() == 0:
            continue
        try:
            scores[c] = medpy_hd95(p, t, voxelspacing=voxel_spacing)
        except Exception:
            pass
    return scores


# ══════════════════════════════════════════════════════════════════════════════
#  Precision & Recall
# ══════════════════════════════════════════════════════════════════════════════

def compute_precision_recall(pred, target, num_classes=9):
    """
    Per-class precision and recall from integer label arrays.

    Returns:
        precision : Tensor [num_classes]
        recall    : Tensor [num_classes]
    """
    pred   = pred.cpu()
    target = target.cpu()
    precision = torch.zeros(num_classes)
    recall    = torch.zeros(num_classes)

    for c in range(num_classes):
        tp = ((pred == c) & (target == c)).sum().float()
        fp = ((pred == c) & (target != c)).sum().float()
        fn = ((pred != c) & (target == c)).sum().float()
        precision[c] = tp / (tp + fp + 1e-5)
        recall[c]    = tp / (tp + fn + 1e-5)

    return precision, recall


# ══════════════════════════════════════════════════════════════════════════════
#  Pretty-print table
# ══════════════════════════════════════════════════════════════════════════════

def print_metrics_table(dice_scores, hd95_scores=None, label_names=None):
    """Print a formatted per-class metric table."""
    if label_names is None:
        label_names = LABEL_NAMES_DETAILED

    header = f"{'Cls':<4} {'Name':<22} {'Dice':>6}"
    if hd95_scores is not None:
        header += f"  {'HD95 (mm)':>10}"
    print("\n" + header)
    print("-" * (len(header) + 4))

    for c in range(1, len(dice_scores)):   # skip background
        name  = label_names.get(c, f"Class {c}")
        dice  = dice_scores[c]
        row   = f"  {c:<2} {name:<22} {dice:>6.4f}"
        if hd95_scores is not None:
            hd = hd95_scores[c]
            row += f"  {hd:>10.2f}" if not np.isnan(hd) else f"  {'N/A':>10}"
        print(row)

    print("-" * (len(header) + 4))
    fg_dice = [dice_scores[c] for c in range(1, len(dice_scores))]
    mean_d = sum(fg_dice) / len(fg_dice)
    print(f"  {'Mean (excl. BG)':<26} {mean_d:>6.4f}")

    if hd95_scores is not None:
        valid_hd = [hd95_scores[c] for c in range(1, len(hd95_scores))
                    if not np.isnan(hd95_scores[c])]
        if valid_hd:
            print(f"  {'Mean HD95':<26} {np.mean(valid_hd):>10.2f} mm")
    print()
