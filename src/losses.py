"""
losses.py — Loss functions for multi-class 3-D medical image segmentation.

Implemented:
    DiceLoss       – soft multi-class Dice
    FocalLoss      – class-frequency-aware cross-entropy variant
    CombinedLoss   – Dice + Cross-Entropy (recommended default)

Helper:
    compute_class_weights – inverse-frequency weighting from training labels
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


# ══════════════════════════════════════════════════════════════════════════════

class DiceLoss(nn.Module):
    """
    Soft multi-class Dice loss (mean over foreground classes).

    Args:
        num_classes       : total number of classes including background
        smooth            : Laplace smoothing to avoid division by zero
        ignore_background : exclude class-0 from the Dice average
    """

    def __init__(self, num_classes=9, smooth=1e-5, ignore_background=True):
        super().__init__()
        self.C = num_classes
        self.smooth = smooth
        self.start = 1 if ignore_background else 0

    def forward(self, logits, targets):
        """
        logits  : [B, C, D, H, W]  raw (unnormalised) logits
        targets : [B, D, H, W]     integer class labels
        """
        probs = F.softmax(logits, dim=1)                        # [B,C,D,H,W]

        # one-hot encode → [B,C,D,H,W]
        t_oh = F.one_hot(targets, self.C).permute(0, 4, 1, 2, 3).float()

        dice_per_class = []
        for c in range(self.start, self.C):
            p = probs[:, c].reshape(-1)
            t = t_oh[:, c].reshape(-1)
            num = 2.0 * (p * t).sum() + self.smooth
            den = p.sum() + t.sum() + self.smooth
            dice_per_class.append(num / den)

        return 1.0 - torch.stack(dice_per_class).mean()


# ══════════════════════════════════════════════════════════════════════════════

class FocalLoss(nn.Module):
    """
    Focal Loss (Lin et al., 2017) for multi-class segmentation.
    Down-weights easy (well-classified) voxels → focuses learning on hard ones.

    Args:
        gamma : focusing parameter (0 = standard CE; typical: 2)
        weight: per-class weight tensor [C] (optional)
    """

    def __init__(self, gamma=2.0, weight=None, reduction="mean"):
        super().__init__()
        self.gamma = gamma
        self.weight = weight
        self.reduction = reduction

    def forward(self, logits, targets):
        ce = F.cross_entropy(logits, targets, weight=self.weight, reduction="none")
        pt = torch.exp(-ce)
        focal = (1 - pt) ** self.gamma * ce
        return focal.mean() if self.reduction == "mean" else focal


# ══════════════════════════════════════════════════════════════════════════════

class CombinedLoss(nn.Module):
    """
    Dice + Cross-Entropy combined loss.
    CE provides dense per-voxel supervision; Dice handles class overlap.
    Standard choice in medical image segmentation.

    Args:
        num_classes      : number of output classes
        dice_weight      : scalar weight for Dice term
        ce_weight        : scalar weight for CE term
        class_weights    : optional [C] tensor for CE weighting
        ignore_background: exclude class-0 from Dice
    """

    def __init__(
        self,
        num_classes=9,
        dice_weight=0.5,
        ce_weight=0.5,
        class_weights=None,
        ignore_background=True,
    ):
        super().__init__()
        self.dice = DiceLoss(num_classes, ignore_background=ignore_background)
        self.ce = nn.CrossEntropyLoss(weight=class_weights)
        self.dw = dice_weight
        self.cw = ce_weight

    def forward(self, logits, targets):
        return self.dw * self.dice(logits, targets) + self.cw * self.ce(logits, targets)


# ══════════════════════════════════════════════════════════════════════════════
#  Helper: compute inverse-frequency class weights
# ══════════════════════════════════════════════════════════════════════════════

def compute_class_weights(label_paths, num_classes=9):
    """
    Compute inverse-frequency class weights from a list of label NIfTI paths.
    Pass to CombinedLoss / CrossEntropyLoss as `weight=`.

    Args:
        label_paths : list of Path objects pointing to SegmentationDetailed.nii
        num_classes : number of classes

    Returns:
        weights : FloatTensor [num_classes] on CPU
    """
    import nibabel as nib

    counts = np.zeros(num_classes, dtype=np.float64)
    for p in label_paths:
        label = nib.load(p).get_fdata().astype(np.int32)
        for c in range(num_classes):
            counts[c] += (label == c).sum()

    # Inverse frequency, normalised so weights sum to num_classes
    freq = counts / counts.sum()
    weights = 1.0 / (freq + 1e-6)
    weights = weights / weights.sum() * num_classes

    return torch.tensor(weights, dtype=torch.float32)


def build_loss(config, class_weights=None):
    """Instantiate loss from config dict."""
    name = config.get("loss", "combined")
    nc   = config.get("num_classes", 9)
    cw   = class_weights.to("cuda") if (
        class_weights is not None and torch.cuda.is_available()
    ) else class_weights

    if name == "dice":
        return DiceLoss(num_classes=nc)
    elif name == "ce":
        return nn.CrossEntropyLoss(weight=cw)
    elif name == "combined":
        return CombinedLoss(
            num_classes=nc,
            dice_weight=config.get("dice_weight", 0.5),
            ce_weight=config.get("ce_weight", 0.5),
            class_weights=cw,
        )
    elif name == "focal":
        return FocalLoss(gamma=2.0, weight=cw)
    else:
        raise ValueError(f"Unknown loss '{name}'")
