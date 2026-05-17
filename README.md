python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121# ECS795P CW3 — Few-shot 3D Brain Tissue Segmentation
**MRBrainS13 Dataset | Deep Learning | 3D U-Net variants**

---

## Project Structure

```
mrbrains_project/
├── configs/
│   └── config.yaml          # All hyperparameters — edit this
├── data/
│   ├── raw/
│   │   ├── TrainingData/    # ← PUT DOWNLOADED DATA HERE
│   │   └── TestData/
│   └── processed/
├── src/
│   ├── dataset.py           # MRBrainsDataset (TorchIO-based)
│   ├── model.py             # UNet3D | ResUNet3D | AttentionUNet3D
│   ├── losses.py            # Dice | CE | Combined | Focal
│   ├── train.py             # LOOCV training loop
│   ├── inference.py         # Sliding-window full-volume prediction
│   ├── evaluate.py          # Dice, HD95, Precision/Recall
│   ├── visualize.py         # All plots & visualisations
│   └── utils.py             # Helpers: seed, logger, label colours
├── notebooks/
│   ├── 01_eda.ipynb         # Exploratory data analysis
│   ├── 02_baseline.ipynb    # Baseline training
│   └── 03_improvements.ipynb# Ablation experiments
├── logs/                    # TensorBoard logs (auto-created)
├── outputs/                 # Predictions, figures (auto-created)
│   └── figures/
└── requirements.txt
```

---

## Setup

### 1. Create conda environment
```bash
conda create -n mrbrains python=3.10
conda activate mrbrains
```

### 2. Install PyTorch (with CUDA 12.1)
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### 3. Install project dependencies
```bash
pip install -r requirements.txt
```

### 4. Download data
- Register at https://mrbrains13.isi.uu.nl/
- Download and extract to `data/raw/`
- Structure should be `data/raw/TrainingData/1/T1.nii` etc.

---

## Usage

### Run EDA first
```bash
jupyter notebook notebooks/01_eda.ipynb
```

### Train baseline (LOOCV)
```bash
cd src
python train.py --config ../configs/config.yaml --model unet3d
```

### Train improved model
```bash
cd src
python train.py --config ../configs/config.yaml --model attunet3d
```

### Monitor training
```bash
tensorboard --logdir logs/
# Open http://localhost:6006
```

### Run inference on test subjects
```bash
cd src
python inference.py \
    --checkpoint ../outputs/best_fold1_attunet3d.pth \
    --data_root ../data/raw/TrainingData \
    --subject_ids 1 2 3 4 5 \
    --output_dir ../outputs/predictions
```

---

## Models

| Model | Description | Params (base_filters=32) |
|-------|-------------|--------------------------|
| `unet3d` | Vanilla 3D U-Net (baseline) | ~19M |
| `resunet3d` | Residual blocks in encoder | ~19M |
| `attunet3d` | Attention gates on skip connections | ~20M |

Switch model via `--model` flag or `config.yaml`.

---

## Label Classes (Detailed, 9-class)

| ID | Class |
|----|-------|
| 0 | Background |
| 1 | Cortical Gray Matter |
| 2 | Basal Ganglia |
| 3 | White Matter |
| 4 | WM Lesions |
| 5 | CSF |
| 6 | Ventricles |
| 7 | Cerebellum |
| 8 | Brainstem |

---

## Submission Checklist

- [ ] `outputs/` — predictions on all 5 training subjects
- [ ] `logs/` — TensorBoard logs with timestamps
- [ ] `outputs/figures/` — all visualisation figures
- [ ] `report/report.pdf` — 6-page double-column LaTeX report
- [ ] Zip everything **except** model weights and raw data
