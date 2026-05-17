"""
visualize.py — Visualisation utilities for MRBrainS13 segmentation.

Functions:
    plot_subject_slices        – multi-modal MRI + label at a given slice
    plot_prediction_comparison – GT vs prediction side-by-side
    plot_class_distribution    – bar chart of voxel counts per class
    plot_intensity_histograms  – per-modality intensity distribution
    plot_training_curves       – loss & Dice vs epoch
    plot_loocv_summary         – per-fold Dice bar chart
    plot_per_class_dice        – bar chart of per-class Dice scores
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")          # headless – works on servers with no display
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import nibabel as nib

from utils import LABEL_NAMES_DETAILED, LABEL_COLORS, label_to_rgb, ensure_dir


# ── Colour map ────────────────────────────────────────────────────────────────
_COLORS_NORM = np.array(LABEL_COLORS, dtype=np.float32) / 255.0
from matplotlib.colors import ListedColormap
BRAIN_CMAP = ListedColormap(_COLORS_NORM)


def _get_mid_slice(vol, axis=2):
    return vol.shape[axis] // 2


# ══════════════════════════════════════════════════════════════════════════════

def plot_subject_slices(subject_dir, save_path=None, slice_idx=None):
    """
    Plot T1, T1_IR, T2_FLAIR and Segmentation for one subject (axial view).
    """
    p = Path(subject_dir)
    t1    = nib.load(p / "T1_1mm.nii").get_fdata()
    t1_ir = nib.load(p / "T1_IR.nii").get_fdata()
    t2    = nib.load(p / "T2_FLAIR.nii").get_fdata()
    label = nib.load(p / "LabelsForTraining.nii").get_fdata()

    sl = slice_idx if slice_idx is not None else _get_mid_slice(t1)

    fig, axes = plt.subplots(1, 4, figsize=(18, 5))
    for ax, vol, title, cmap in zip(
        axes,
        [t1, t1_ir, t2, label],
        ["T1", "T1 IR", "T2 FLAIR", "Segmentation"],
        ["gray", "gray", "gray", BRAIN_CMAP],
    ):
        vmin, vmax = (0, 8) if title == "Segmentation" else (None, None)
        ax.imshow(vol[:, :, sl].T, cmap=cmap, origin="lower", vmin=vmin, vmax=vmax)
        ax.set_title(title, fontsize=12)
        ax.axis("off")

    # Legend for segmentation
    patches = [
        mpatches.Patch(color=_COLORS_NORM[c], label=LABEL_NAMES_DETAILED[c])
        for c in range(9)
    ]
    axes[-1].legend(handles=patches, loc="lower right", fontsize=7,
                    framealpha=0.7, ncol=1)

    plt.suptitle(f"Subject: {p.name}  |  Axial slice {sl}", fontsize=14)
    plt.tight_layout()
    _save_or_show(fig, save_path)
    return fig


def plot_prediction_comparison(t1_vol, gt_vol, pred_vol,
                               slice_idx=None, subject_id=None, save_path=None):
    """
    Side-by-side: T1 | Ground Truth | Prediction | Error map.
    """
    sl   = slice_idx if slice_idx is not None else _get_mid_slice(t1_vol)
    err  = (gt_vol[:, :, sl] != pred_vol[:, :, sl]).astype(np.uint8)

    fig, axes = plt.subplots(1, 4, figsize=(20, 5))

    axes[0].imshow(t1_vol[:, :, sl].T, cmap="gray", origin="lower")
    axes[0].set_title("T1 Input")

    axes[1].imshow(gt_vol[:, :, sl].T, cmap=BRAIN_CMAP,
                   origin="lower", vmin=0, vmax=8)
    axes[1].set_title("Ground Truth")

    axes[2].imshow(pred_vol[:, :, sl].T, cmap=BRAIN_CMAP,
                   origin="lower", vmin=0, vmax=8)
    axes[2].set_title("Prediction")

    axes[3].imshow(err.T, cmap="Reds", origin="lower", vmin=0, vmax=1)
    axes[3].set_title("Error Map (red = wrong)")

    for ax in axes:
        ax.axis("off")

    title = f"Subject {subject_id}  |  Slice {sl}" if subject_id else f"Slice {sl}"
    plt.suptitle(title, fontsize=14)
    plt.tight_layout()
    _save_or_show(fig, save_path)
    return fig


def plot_class_distribution(label_paths, num_classes=9, save_path=None):
    """
    Bar chart: voxel counts per class across all provided subjects.
    Reveals class imbalance clearly.
    """
    counts = np.zeros(num_classes)
    for p in label_paths:
        label = nib.load(p).get_fdata().astype(np.int32)
        for c in range(num_classes):
            counts[c] += (label == c).sum()

    names  = [LABEL_NAMES_DETAILED[c] for c in range(num_classes)]
    colors = [_COLORS_NORM[c] for c in range(num_classes)]

    fig, axes = plt.subplots(1, 2, figsize=(16, 5))

    # Absolute counts
    axes[0].bar(names, counts, color=colors, edgecolor="black", linewidth=0.5)
    axes[0].set_title("Voxel Count per Class")
    axes[0].set_ylabel("Voxels")
    axes[0].tick_params(axis="x", rotation=40)

    # Percentage (log scale to show small classes)
    pct = 100 * counts / counts.sum()
    axes[1].bar(names, pct, color=colors, edgecolor="black", linewidth=0.5)
    axes[1].set_title("Class Distribution (%)")
    axes[1].set_ylabel("% of all voxels")
    axes[1].set_yscale("log")
    axes[1].tick_params(axis="x", rotation=40)

    plt.suptitle("MRBrainS13 Class Imbalance", fontsize=14)
    plt.tight_layout()
    _save_or_show(fig, save_path)
    return fig


def plot_intensity_histograms(subject_dir, save_path=None):
    """
    Per-modality brain-voxel intensity histograms (background excluded).
    """
    p     = Path(subject_dir)
    label = nib.load(p / "LabelsForTraining.nii").get_fdata()
    brain_mask = label > 0

    modalities = ["T1_1mm.nii", "T1_IR.nii", "T2_FLAIR.nii"]
    fig, axes  = plt.subplots(1, 3, figsize=(15, 4))

    for ax, mod in zip(axes, modalities):
        vol    = nib.load(p / mod).get_fdata()
        values = vol[brain_mask]
        ax.hist(values, bins=120, color="steelblue", alpha=0.8, edgecolor="none")
        ax.set_title(f"{mod.replace('.nii','')}\n"
                     f"mean={values.mean():.1f}  std={values.std():.1f}")
        ax.set_xlabel("Intensity")
        ax.set_ylabel("Voxel count")

    plt.suptitle(f"Intensity Distributions – Subject {p.name}", fontsize=13)
    plt.tight_layout()
    _save_or_show(fig, save_path)
    return fig


def plot_training_curves(log_dict, fold_id=None, save_path=None):
    """
    Plot train/val loss and mean Dice over epochs.

    log_dict = {
        "train_loss": [...],
        "val_loss":   [...],
        "val_dice":   [...],
    }
    """
    epochs = range(1, len(log_dict["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(epochs, log_dict["train_loss"], label="Train Loss", color="royalblue")
    axes[0].plot(epochs, log_dict["val_loss"],   label="Val Loss",   color="tomato")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Loss Curves")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, log_dict["val_dice"], color="seagreen", label="Val Dice (FG)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Mean Dice")
    axes[1].set_title("Validation Dice")
    axes[1].set_ylim(0, 1)
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    title = f"Training Curves — Fold {fold_id}" if fold_id else "Training Curves"
    plt.suptitle(title, fontsize=13)
    plt.tight_layout()
    _save_or_show(fig, save_path)
    return fig


def plot_loocv_summary(loocv_results, save_path=None):
    """
    Bar chart of best Dice per LOOCV fold.
    loocv_results = {fold_id: dice_value}
    """
    folds  = [f"Fold {k}" for k in loocv_results]
    values = list(loocv_results.values())
    mean   = np.mean(values)

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(folds, values, color="steelblue", edgecolor="black", linewidth=0.7)
    ax.axhline(mean, color="tomato", linestyle="--", label=f"Mean = {mean:.4f}")

    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.005,
                f"{val:.3f}", ha="center", va="bottom", fontsize=10)

    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Best Dice (excl. background)")
    ax.set_title("LOOCV Results")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    _save_or_show(fig, save_path)
    return fig


def plot_per_class_dice(dice_scores, title="Per-Class Dice", save_path=None):
    """
    Horizontal bar chart of per-class Dice scores.
    dice_scores : array-like [num_classes]
    """
    names  = [LABEL_NAMES_DETAILED[c] for c in range(1, 9)]  # skip background
    values = [dice_scores[c] for c in range(1, 9)]
    colors = [_COLORS_NORM[c] for c in range(1, 9)]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.barh(names, values, color=colors, edgecolor="black", linewidth=0.5)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Dice Score")
    ax.set_title(title)
    ax.axvline(np.mean(values), color="red", linestyle="--",
               label=f"Mean = {np.mean(values):.3f}")
    ax.legend()

    for bar, val in zip(bars, values):
        ax.text(val + 0.01, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", fontsize=9)

    plt.tight_layout()
    _save_or_show(fig, save_path)
    return fig


# ── Internal helper ───────────────────────────────────────────────────────────

def _save_or_show(fig, save_path):
    if save_path:
        ensure_dir(Path(save_path).parent)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()
