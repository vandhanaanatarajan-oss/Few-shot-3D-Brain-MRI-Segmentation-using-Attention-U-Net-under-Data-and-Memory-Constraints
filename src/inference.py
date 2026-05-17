"""
inference.py — Sliding-window full-volume inference for MRBrainS13.

Uses MONAI's sliding_window_inference with Gaussian patch weighting to
reduce border artefacts when stitching patches back together.

Usage (standalone):
    python inference.py --checkpoint outputs/best_fold1_unet3d.pth \
                        --subject_id 1 \
                        --output_dir outputs/predictions
"""

import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torchio as tio
import yaml
from monai.inferers import sliding_window_inference

from model  import build_model
from utils  import get_logger, ensure_dir


# ══════════════════════════════════════════════════════════════════════════════

def load_model_from_checkpoint(ckpt_path, device):
    """Load model architecture + weights from a saved checkpoint."""
    ckpt   = torch.load(ckpt_path, map_location=device)
    config = ckpt["config"]

    model = build_model(
        model_name   = config.get("model", "unet3d"),
        in_channels  = config.get("in_channels", 3),
        num_classes  = config["num_classes"],
        base_filters = config.get("base_filters", 32),
    )
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    return model, config


def preprocess_subject(subject_path):
    """Load and preprocess a single subject from its folder path."""
    p = Path(subject_path)
    subject = tio.Subject(
        T1    = tio.ScalarImage(p / "T1.nii"),
        T1_IR = tio.ScalarImage(p / "T1_IR.nii"),
        T2    = tio.ScalarImage(p / "T2_FLAIR.nii"),
    )
    transform = tio.Compose([
        tio.ToCanonical(),
        tio.Resample(1.0),
        tio.ZNormalization(masking_method=tio.ZNormalization.mean),
    ])
    return transform(subject)


def predict_volume(model, subject, patch_size=(64,64,64),
                   sw_batch_size=4, overlap=0.5, device="cuda"):
    """
    Run sliding-window inference on a full preprocessed volume.

    Args:
        model        : trained model in eval mode
        subject      : preprocessed TorchIO Subject
        patch_size   : (D, H, W)
        sw_batch_size: how many patches to process at once
        overlap      : fraction of overlap between patches (0–1)
        device       : 'cuda' or 'cpu'

    Returns:
        pred_np : numpy [D, H, W] integer segmentation mask
        prob_np : numpy [C, D, H, W] softmax probabilities
    """
    t1    = subject["T1"]["data"].float()
    t1_ir = subject["T1_IR"]["data"].float()
    t2    = subject["T2"]["data"].float()
    image = torch.cat([t1, t1_ir, t2], dim=0).unsqueeze(0).to(device)  # [1,3,D,H,W]

    with torch.no_grad():
        logits = sliding_window_inference(
            inputs        = image,
            roi_size      = patch_size,
            sw_batch_size = sw_batch_size,
            predictor     = model,
            overlap       = overlap,
            mode          = "gaussian",   # smooth stitch at patch boundaries
        )
        probs = torch.softmax(logits, dim=1)   # [1, C, D, H, W]
        pred  = probs.argmax(dim=1).squeeze(0) # [D, H, W]

    return pred.cpu().numpy().astype(np.int16), probs.squeeze(0).cpu().numpy()


def save_prediction(pred_np, reference_nifti_path, save_path):
    """
    Save prediction as NIfTI using the original image's affine/header.
    This ensures the output aligns correctly with the input in any viewer.
    """
    ref  = nib.load(reference_nifti_path)
    nimg = nib.Nifti1Image(pred_np, affine=ref.affine, header=ref.header)
    nib.save(nimg, save_path)


# ══════════════════════════════════════════════════════════════════════════════
#  Batch inference over multiple subjects
# ══════════════════════════════════════════════════════════════════════════════

def run_inference(checkpoint_path, data_root, subject_ids, output_dir,
                  patch_size=(64,64,64), overlap=0.5):
    """
    Predict segmentations for a list of subjects and save as NIfTI.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger = get_logger("Inference")
    ensure_dir(output_dir)

    model, config = load_model_from_checkpoint(checkpoint_path, device)
    logger.info(f"Loaded {config['model']} from {checkpoint_path}")

    for sid in subject_ids:
        subject_path = Path(data_root) / str(sid)
        logger.info(f"Processing subject {sid} ...")

        subject  = preprocess_subject(subject_path)
        pred_np, prob_np = predict_volume(
            model, subject,
            patch_size    = patch_size,
            overlap       = overlap,
            device        = device,
        )

        # Save NIfTI prediction
        out_path = Path(output_dir) / f"pred_subject{sid}.nii.gz"
        ref_path = subject_path / "T1.nii"
        save_prediction(pred_np, ref_path, str(out_path))
        logger.info(f"  Saved → {out_path}")

        # Evaluate if ground-truth is available
        gt_path = subject_path / "SegmentationDetailed.nii"
        if gt_path.exists():
            from evaluate import compute_dice_per_class, print_metrics_table
            gt_np = nib.load(gt_path).get_fdata().astype(np.int64)
            pred_t = torch.from_numpy(pred_np).long()
            gt_t   = torch.from_numpy(gt_np).long()
            dice   = compute_dice_per_class(pred_t, gt_t, config["num_classes"])
            print_metrics_table(dice.numpy())


# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint",  required=True)
    parser.add_argument("--data_root",   default="data/raw/TrainingData")
    parser.add_argument("--subject_ids", nargs="+", type=int, default=[1,2,3,4,5])
    parser.add_argument("--output_dir",  default="outputs/predictions")
    parser.add_argument("--overlap",     type=float, default=0.5)
    args = parser.parse_args()

    run_inference(
        checkpoint_path = args.checkpoint,
        data_root       = args.data_root,
        subject_ids     = args.subject_ids,
        output_dir      = args.output_dir,
        overlap         = args.overlap,
    )
