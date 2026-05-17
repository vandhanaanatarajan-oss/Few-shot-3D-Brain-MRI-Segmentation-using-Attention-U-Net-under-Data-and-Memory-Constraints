"""
dataset.py — MRBrainS13 Dataset with TorchIO-based preprocessing & augmentation.

MRBrainS13 structure (per subject):
    T1.nii              – T1-weighted MRI
    T1_IR.nii           – Inversion Recovery T1
    T2_FLAIR.nii        – FLAIR sequence
    SegmentationDetailed.nii  – 9-class ground truth
    SegmentationCoarse.nii    – 4-class ground truth
"""

import torch
import numpy as np
from pathlib import Path
from torch.utils.data import Dataset
import torchio as tio

from utils import LABEL_NAMES_DETAILED, LABEL_NAMES_COARSE


class MRBrainsDataset(Dataset):
    """
    Patch-based Dataset for MRBrainS13.

    Each __getitem__ returns one randomly sampled 3-D patch from a subject.
    During training, online augmentation is applied after preprocessing.

    Args:
        root_dir      : path to TrainingData/ folder
        subject_ids   : list of int subject IDs, e.g. [1,2,3,4]
        patch_size    : (D, H, W) patch dimensions
        num_patches   : patches sampled per subject per epoch
        mode          : 'train' | 'val'
        label_type    : 'detailed' (9-class) | 'coarse' (4-class)
        aug_config    : dict of augmentation probabilities (from config.yaml)
    """

    def __init__(
        self,
        root_dir,
        subject_ids,
        patch_size=(64, 64, 64),
        num_patches=16,
        mode="train",
        label_type="detailed",
        aug_config=None,
    ):
        self.root_dir = Path(root_dir)
        self.subject_ids = list(subject_ids)
        self.patch_size = patch_size
        self.num_patches = num_patches
        self.mode = mode
        self.label_file = (
            "LabelsForTraining.nii"
            if label_type == "detailed"
            else "LabelsForTesting.nii"
        )
        self.aug_config = aug_config or {}
        self.num_classes = 9 if label_type == "detailed" else 4
        self.label_names = (
            LABEL_NAMES_DETAILED if label_type == "detailed" else LABEL_NAMES_COARSE
        )

        self.subjects = self._load_subjects()
        self.preprocess_tf = self._build_preprocess()
        self.augment_tf = self._build_augmentation()

    # ── Subject loading ──────────────────────────────────────────────────────

    def _load_subjects(self):
    # Apply resampling immediately at load time to ensure all
    # modalities share the same voxel space before any other transform
        resample_tf = tio.Compose([
            tio.ToCanonical(),
            tio.Resample("T1"),   # resample all others to T1 space
        ])
        subjects = []
        for sid in self.subject_ids:
            p = self.root_dir / str(sid)
            if not p.exists():
                raise FileNotFoundError(f"Subject folder not found: {p}")

            subject = tio.Subject(
                T1=tio.ScalarImage(p / "T1_1mm.nii"),
                T1_IR=tio.ScalarImage(p / "T1_IR.nii"),
                T2=tio.ScalarImage(p / "T2_FLAIR.nii"),
                label=tio.LabelMap(p / self.label_file),
                subject_id=sid,
            )
            subject = resample_tf(subject)   # fix space immediately
            subjects.append(subject)
        return subjects

    # ── Transforms ───────────────────────────────────────────────────────────

    def _build_preprocess(self):
        return tio.Compose([
            tio.ZNormalization(
                masking_method=tio.ZNormalization.mean
            ),
        ])

    def _build_augmentation(self):
        """Stochastic augmentation applied only during training."""
        cfg = self.aug_config
        return tio.Compose([
            tio.RandomFlip(axes=(0,), p=cfg.get("flip_prob", 0.5)),
            tio.RandomAffine(
                scales=(0.9, 1.1),
                degrees=15,
                translation=5,
                p=cfg.get("affine_prob", 0.5),
            ),
            tio.RandomElasticDeformation(
                num_control_points=7,
                max_displacement=7.5,
                p=cfg.get("elastic_prob", 0.3),
            ),
            tio.RandomGamma(
                p=cfg.get("gamma_prob", 0.3),
            ),
            tio.RandomBiasField(
                coefficients=0.5,
                p=cfg.get("bias_field_prob", 0.3),
            ),
            tio.RandomNoise(
                std=(0, 0.1),
                p=cfg.get("noise_prob", 0.3),
            ),
        ])

    # ── Dataset interface ────────────────────────────────────────────────────

    def __len__(self):
        return len(self.subjects) * self.num_patches

    def __getitem__(self, idx):
        subj_idx = idx // self.num_patches
        subject = self.subjects[subj_idx]

        # Preprocessing (deterministic)
        subject = self.preprocess_tf(subject)

        # Augmentation (only training)
        if self.mode == "train":
            subject = self.augment_tf(subject)

        # Random patch sampling
        sampler = tio.data.UniformSampler(self.patch_size)
        patch = next(iter(sampler(subject)))

        # Stack modalities → [3, D, H, W]
        t1 = patch["T1"]["data"].float()      # [1, D, H, W]
        t1_ir = patch["T1_IR"]["data"].float()
        t2 = patch["T2"]["data"].float()
        image = torch.cat([t1, t1_ir, t2], dim=0)   # [3, D, H, W]

        label = patch["label"]["data"].long().squeeze(0)  # [D, H, W]

        return image, label

    # ── Utility ──────────────────────────────────────────────────────────────

    def get_full_subject(self, subject_id):
        """
        Return a preprocessed full-volume TorchIO subject.
        Used for sliding-window inference.
        """
        idx = self.subject_ids.index(subject_id)
        subject = self.subjects[idx]
        return self.preprocess_tf(subject)


class MRBrainsTestDataset:
    """
    Thin wrapper for the 15 test subjects (no labels during inference).
    Returns preprocessed TorchIO subjects for sliding-window inference.
    """

    def __init__(self, test_root, subject_ids=None):
        self.test_root = Path(test_root)
        self.subject_ids = subject_ids or list(range(1, 16))
        self.preprocess_tf = tio.Compose([
            tio.ToCanonical(),
            tio.Resample(1.0),
            tio.ZNormalization(masking_method=tio.ZNormalization.mean),
        ])
        self.subjects = self._load_subjects()

    def _load_subjects(self):
        subjects = []
        for sid in self.subject_ids:
            p = self.test_root / str(sid)
            if not p.exists():
                continue
            subject = tio.Subject(
                T1=tio.ScalarImage(p / "T1.nii"),
                T1_IR=tio.ScalarImage(p / "T1_IR.nii"),
                T2=tio.ScalarImage(p / "T2_FLAIR.nii"),
                subject_id=sid,
            )
            subjects.append(subject)
        return subjects

    def __len__(self):
        return len(self.subjects)

    def __getitem__(self, idx):
        return self.preprocess_tf(self.subjects[idx])
