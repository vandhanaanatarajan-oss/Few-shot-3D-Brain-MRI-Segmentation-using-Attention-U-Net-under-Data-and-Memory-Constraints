"""
train.py — Full training pipeline with LOOCV for MRBrainS13.

Usage:
    python train.py                        # use default configs/config.yaml
    python train.py --config configs/config.yaml --model attunet3d
"""

import argparse
import time
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from dataset  import MRBrainsDataset
from model    import build_model
from losses   import build_loss, compute_class_weights
from evaluate import compute_dice_per_class, print_metrics_table
from utils    import set_seed, get_logger, count_parameters, ensure_dir


# ══════════════════════════════════════════════════════════════════════════════
#  Single epoch helpers
# ══════════════════════════════════════════════════════════════════════════════

def train_one_epoch(model, loader, optimizer, criterion, device, scaler=None):
    model.train()
    total_loss = 0.0

    for images, labels in tqdm(loader, desc="  train", leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()

        if scaler is not None:
            with torch.cuda.amp.autocast():
                logits = model(images)
                loss   = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(images)
            loss   = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        total_loss += loss.item()

    return total_loss / max(len(loader), 1)


@torch.no_grad()
def validate_one_epoch(model, loader, criterion, device, num_classes):
    model.eval()
    total_loss = 0.0
    all_dice   = []

    for images, labels in tqdm(loader, desc="  val  ", leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = model(images)
        loss   = criterion(logits, labels)
        total_loss += loss.item()

        preds = logits.argmax(dim=1)
        dice  = compute_dice_per_class(preds, labels, num_classes)
        all_dice.append(dice)

    mean_dice = torch.stack(all_dice).mean(dim=0)       # [num_classes]
    return total_loss / max(len(loader), 1), mean_dice


# ══════════════════════════════════════════════════════════════════════════════
#  Single fold training
# ══════════════════════════════════════════════════════════════════════════════

def train_fold(fold_id, train_ids, val_ids, config, device, logger):
    """Train one LOOCV fold and return best val Dice (excl. background)."""

    # ── Datasets ──────────────────────────────────────────────────────────────
    train_ds = MRBrainsDataset(
        root_dir     = config["data_root"],
        subject_ids  = train_ids,
        patch_size   = tuple(config["patch_size"]),
        num_patches  = config["num_patches_train"],
        mode         = "train",
        label_type   = config.get("label_type", "detailed"),
        aug_config   = config.get("augmentation", {}),
    )
    val_ds = MRBrainsDataset(
        root_dir     = config["data_root"],
        subject_ids  = val_ids,
        patch_size   = tuple(config["patch_size"]),
        num_patches  = config["num_patches_val"],
        mode         = "val",
        label_type   = config.get("label_type", "detailed"),
    )

    train_loader = DataLoader(
        train_ds,
        batch_size         = config["batch_size"],
        shuffle            = True,
        num_workers        = 0,      # ← was 4, set 0 on Windows
        pin_memory         = True,
        persistent_workers = False,  # ← set False when num_workers=0
    )
    val_loader = DataLoader(
        val_ds,
        batch_size         = 1,
        shuffle            = False,
        num_workers        = 0,      # ← was 2, set 0 on Windows
        pin_memory         = True,
    )

    # ── Class weights (optional) ──────────────────────────────────────────────
    class_weights = None
    if config.get("use_class_weights", False):
        label_paths = [
            Path(config["data_root"]) / str(sid) / "LabelsForTraining.nii"
            for sid in train_ids
        ]
        class_weights = compute_class_weights(label_paths, config["num_classes"])
        logger.info(f"  Class weights: {class_weights.numpy().round(3)}")

    # ── Model ─────────────────────────────────────────────────────────────────
    model = build_model(
        model_name   = config.get("model", "unet3d"),
        in_channels  = config.get("in_channels", 3),
        num_classes  = config["num_classes"],
        base_filters = config.get("base_filters", 32),
    ).to(device)

    logger.info(f"  Model: {config['model']} | "
                f"params: {count_parameters(model)/1e6:.2f}M")

    # ── Optimiser & scheduler ─────────────────────────────────────────────────
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr           = config["lr"],
        weight_decay = config["weight_decay"],
    )
    # Warmup for first 5 epochs then cosine decay
# This prevents unstable early updates wasting epochs
    from torch.optim.lr_scheduler import SequentialLR, LinearLR, CosineAnnealingLR

    warmup = LinearLR(
        optimizer,
        start_factor = 0.1,   # start at lr/10
        end_factor   = 1.0,   # ramp up to full lr
        total_iters  = 5      # over 5 epochs
    )
    cosine = CosineAnnealingLR(
        optimizer,
        T_max   = config["epochs"] - 5,
        eta_min = 1e-6
    )
    scheduler = SequentialLR(
        optimizer,
        schedulers  = [warmup, cosine],
        milestones  = [5]
    )
        
    criterion = build_loss(config, class_weights=class_weights)

    # Mixed precision scaler
    scaler = torch.cuda.amp.GradScaler() if device.type == "cuda" else None

    # ── TensorBoard writer ────────────────────────────────────────────────────
    log_dir = Path(config["log_dir"]) / config["model"] / f"fold_{fold_id}"
    writer  = SummaryWriter(log_dir)

    # ── Training loop ─────────────────────────────────────────────────────────
    best_dice  = 0.0
    ckpt_path  = Path(config["output_dir"]) / f"best_fold{fold_id}_{config['model']}.pth"
    ensure_dir(config["output_dir"])

    for epoch in range(1, config["epochs"] + 1):
        t0 = time.time()

        t_loss = train_one_epoch(model, train_loader, optimizer, criterion, device, scaler)
        v_loss, v_dice = validate_one_epoch(model, val_loader, criterion, device, config["num_classes"])
        scheduler.step()

        mean_fg_dice = v_dice[1:].mean().item()   # foreground classes only
        elapsed      = time.time() - t0

        # Logging
        writer.add_scalar("Loss/train",    t_loss,       epoch)
        writer.add_scalar("Loss/val",      v_loss,       epoch)
        writer.add_scalar("Dice/mean_fg",  mean_fg_dice, epoch)
        writer.add_scalar("LR",            scheduler.get_last_lr()[0], epoch)
        for c in range(1, config["num_classes"]):
            writer.add_scalar(f"Dice_per_class/class_{c}", v_dice[c].item(), epoch)

        logger.info(
            f"  Epoch {epoch:3d}/{config['epochs']} | "
            f"Train {t_loss:.4f} | Val {v_loss:.4f} | "
            f"Dice {mean_fg_dice:.4f} | {elapsed:.1f}s"
        )

        # Save checkpoint
        if mean_fg_dice > best_dice:
            best_dice = mean_fg_dice
            torch.save({
                "epoch":       epoch,
                "model_state": model.state_dict(),
                "optim_state": optimizer.state_dict(),
                "dice":        mean_fg_dice,
                "config":      config,
            }, ckpt_path)
            logger.info(f"  ✓ New best Dice {best_dice:.4f} → saved {ckpt_path}")

    writer.close()
    return best_dice, v_dice


# ══════════════════════════════════════════════════════════════════════════════
#  LOOCV driver
# ══════════════════════════════════════════════════════════════════════════════

def run_loocv(config):
    set_seed(config.get("seed", 42))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    log_file = Path(config["log_dir"]) / "loocv.log"
    ensure_dir(config["log_dir"])
    logger = get_logger("LOOCV", log_file=str(log_file))

    logger.info(f"Device: {device}")
    logger.info(f"Model : {config['model']}")
    logger.info(f"Loss  : {config['loss']}")

    all_ids = config["all_subject_ids"]
    loocv_results = {}    # {val_id: best_fold_dice}
    fold_dice_per_class   = {}

    for val_id in all_ids:
        train_ids = [s for s in all_ids if s != val_id]
        logger.info(f"\n{'='*55}")
        logger.info(f"Fold  val={val_id}  |  train={train_ids}")
        logger.info(f"{'='*55}")

        best_dice, final_dice = train_fold(
            fold_id   = val_id,
            train_ids = train_ids,
            val_ids   = [val_id],
            config    = config,
            device    = device,
            logger    = logger,
        )
        loocv_results[val_id]      = best_dice
        fold_dice_per_class[val_id] = final_dice

    # ── Summary ───────────────────────────────────────────────────────────────
    logger.info("\n" + "="*55)
    logger.info("LOOCV Summary")
    logger.info("="*55)
    for fid, dice in loocv_results.items():
        logger.info(f"  Fold {fid}: best mean Dice = {dice:.4f}")
    mean_cv = sum(loocv_results.values()) / len(loocv_results)
    logger.info(f"  Overall CV Dice: {mean_cv:.4f}")

    # Per-class average across folds
    stacked = torch.stack(list(fold_dice_per_class.values()))   # [5, num_classes]
    mean_per_class = stacked.mean(dim=0)
    logger.info("\nPer-class Dice (averaged over folds):")
    print_metrics_table(mean_per_class.numpy())

    return loocv_results


# ══════════════════════════════════════════════════════════════════════════════
#  Entry point
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--model",  default=None,
                        help="Override model name from config")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    if args.model:
        config["model"] = args.model

    run_loocv(config)
