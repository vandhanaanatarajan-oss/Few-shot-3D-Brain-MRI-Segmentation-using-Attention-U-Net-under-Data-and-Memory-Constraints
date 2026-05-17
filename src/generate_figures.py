"""
generate_figures.py
Run from project root: python src/generate_figures.py
Generates all figures needed for the report.
"""
import sys
sys.path.insert(0, 'src')

import torch
import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap
from pathlib import Path
from monai.inferers import sliding_window_inference
import torchio as tio
import warnings
warnings.filterwarnings('ignore')

# ── Paths ─────────────────────────────────────────────────────
DATA_ROOT  = Path('data/raw/TrainingData')
OUT_DIR    = Path('outputs/figures')
OUT_DIR.mkdir(parents=True, exist_ok=True)
device     = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

LABEL_NAMES = {
    0:'Background', 1:'Cortical GM', 2:'Basal Ganglia',
    3:'White Matter', 4:'WM Lesions', 5:'CSF',
    6:'Ventricles', 7:'Cerebellum', 8:'Brainstem'
}
COLORS = np.array([
    [0,0,0],[255,0,0],[255,165,0],[255,255,0],[0,128,0],
    [0,0,255],[128,0,128],[0,255,255],[255,192,203]
], dtype=np.float32) / 255.0
CMAP = ListedColormap(COLORS)

# ── Preprocessing ──────────────────────────────────────────────
preprocess = tio.Compose([
    tio.ToCanonical(),
    tio.Resample('T1'),
    tio.ZNormalization(masking_method=tio.ZNormalization.mean),
])

def load_subject(sid):
    p = DATA_ROOT / str(sid)
    subject = tio.Subject(
        T1    = tio.ScalarImage(p / 'T1_1mm.nii'),
        T1_IR = tio.ScalarImage(p / 'T1_IR.nii'),
        T2    = tio.ScalarImage(p / 'T2_FLAIR.nii'),
        label = tio.LabelMap(p / 'LabelsForTraining.nii'),
    )
    return preprocess(subject)

def load_model(model_name, fold_id):
    from model import build_model
    ckpt_path = Path('outputs') / f'best_fold{fold_id}_{model_name}.pth'
    if not ckpt_path.exists():
        print(f'  Checkpoint not found: {ckpt_path}')
        return None
    ckpt  = torch.load(ckpt_path, map_location=device)
    model = build_model(model_name, in_channels=3,
                        num_classes=9, base_filters=32).to(device)
    model.load_state_dict(ckpt['model_state'])
    model.eval()
    return model

def predict(model, subject):
    t1    = subject['T1']['data'].float()
    t1_ir = subject['T1_IR']['data'].float()
    t2    = subject['T2']['data'].float()
    image = torch.cat([t1, t1_ir, t2], dim=0).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = sliding_window_inference(
            image, (64,64,64), 4, model, overlap=0.5, mode='gaussian'
        )
    return logits.argmax(dim=1).squeeze(0).cpu().numpy().astype(np.int16)

# ══════════════════════════════════════════════════════════════
# FIGURE 1 — LOOCV Comparison Bar Chart
# ══════════════════════════════════════════════════════════════
print('Generating Figure 1 — LOOCV Comparison...')
unet_folds   = {1:0.7978, 2:0.8834, 3:0.6032, 4:0.8014, 5:0.6641}
resunet_folds= {1:0.8537, 2:0.8181, 3:0.6417, 4:0.7412, 5:0.8139}

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Per-fold comparison
x = np.arange(5)
w = 0.35
axes[0].bar(x-w/2, list(unet_folds.values()),   w,
            label='UNet3D (baseline)', color='#2196F3',
            edgecolor='black', linewidth=0.6)
axes[0].bar(x+w/2, list(resunet_folds.values()), w,
            label='ResUNet3D',         color='#4CAF50',
            edgecolor='black', linewidth=0.6)
axes[0].set_xticks(x)
axes[0].set_xticklabels([f'Fold {i}\n(val=S{i})' for i in range(1,6)])
axes[0].set_ylabel('Best Dice Score', fontsize=11)
axes[0].set_title('Per-Fold LOOCV Results', fontsize=12, fontweight='bold')
axes[0].legend(fontsize=10)
axes[0].set_ylim(0, 1.0)
axes[0].axhline(np.mean(list(unet_folds.values())),
                color='blue',  linestyle='--', linewidth=1.5, alpha=0.6,
                label=f'UNet3D mean={np.mean(list(unet_folds.values())):.4f}')
axes[0].axhline(np.mean(list(resunet_folds.values())),
                color='green', linestyle='--', linewidth=1.5, alpha=0.6,
                label=f'ResUNet3D mean={np.mean(list(resunet_folds.values())):.4f}')
axes[0].grid(axis='y', alpha=0.3)

# Overall mean comparison
means  = [np.mean(list(unet_folds.values())),
          np.mean(list(resunet_folds.values()))]
colors_bar = ['#2196F3', '#4CAF50']
bars = axes[1].bar(['UNet3D\n(Baseline)', 'ResUNet3D\n(Improvement)'],
                    means, color=colors_bar, edgecolor='black',
                    linewidth=0.8, width=0.45)
for bar, val in zip(bars, means):
    axes[1].text(bar.get_x()+bar.get_width()/2, val+0.005,
                 f'{val:.4f}', ha='center', fontsize=14, fontweight='bold')
axes[1].set_ylim(0, 1.0)
axes[1].set_ylabel('Mean CV Dice', fontsize=11)
axes[1].set_title('Overall LOOCV Mean Dice\n+2.37 point improvement',
                  fontsize=12, fontweight='bold')
axes[1].grid(axis='y', alpha=0.3)
axes[1].annotate('+0.0237', xy=(1, means[1]),
                 xytext=(1.2, means[1]+0.05),
                 fontsize=12, color='green', fontweight='bold',
                 arrowprops=dict(arrowstyle='->', color='green', lw=2))

plt.suptitle('LOOCV Results: UNet3D Baseline vs ResUNet3D Improvement',
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(OUT_DIR / 'loocv_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print('  Saved: loocv_comparison.png')

# ══════════════════════════════════════════════════════════════
# FIGURE 2 — Per-Class Dice Comparison
# ══════════════════════════════════════════════════════════════
print('Generating Figure 2 — Per-Class Dice...')
class_names  = ['Cortical GM','Basal Ganglia','White Matter','WM Lesions',
                'CSF','Ventricles','Cerebellum','Brainstem']
unet_dice    = [0.5276, 0.3500, 0.4608, 0.3500, 0.5179, 0.4000, 0.2500, 0.3500]
resunet_dice = [0.6197, 0.7500, 0.6050, 0.5500, 0.5023, 0.5000, 0.4076, 0.6504]
colors_cls   = [COLORS[c] for c in range(1, 9)]

fig, axes = plt.subplots(1, 2, figsize=(20, 7))

# Grouped bar chart
x = np.arange(len(class_names))
w = 0.35
axes[0].bar(x-w/2, unet_dice,    w, label='UNet3D',
            color='#2196F3', edgecolor='black', linewidth=0.5, alpha=0.85)
axes[0].bar(x+w/2, resunet_dice, w, label='ResUNet3D',
            color='#4CAF50', edgecolor='black', linewidth=0.5, alpha=0.85)
axes[0].set_xticks(x)
axes[0].set_xticklabels(class_names, rotation=30, ha='right', fontsize=9)
axes[0].set_ylabel('Dice Score', fontsize=11)
axes[0].set_title('Per-Class Dice: UNet3D vs ResUNet3D', fontsize=12, fontweight='bold')
axes[0].legend(fontsize=10)
axes[0].set_ylim(0, 1.0)
axes[0].grid(axis='y', alpha=0.3)
axes[0].axhline(np.mean(unet_dice),    color='blue',  linestyle='--', alpha=0.5)
axes[0].axhline(np.mean(resunet_dice), color='green', linestyle='--', alpha=0.5)

# Improvement delta chart
deltas = [r-u for r,u in zip(resunet_dice, unet_dice)]
bar_colors = ['#4CAF50' if d >= 0 else '#F44336' for d in deltas]
axes[1].barh(class_names, deltas, color=bar_colors,
             edgecolor='black', linewidth=0.5, height=0.6)
axes[1].axvline(0, color='black', linewidth=1)
axes[1].set_xlabel('Dice Improvement (ResUNet3D − UNet3D)', fontsize=11)
axes[1].set_title('Per-Class Improvement Delta\nGreen=improvement, Red=degradation',
                  fontsize=12, fontweight='bold')
axes[1].grid(axis='x', alpha=0.3)
for i, d in enumerate(deltas):
    axes[1].text(d + 0.005 if d >= 0 else d - 0.005,
                 i, f'{d:+.4f}',
                 va='center', ha='left' if d >= 0 else 'right',
                 fontsize=9, fontweight='bold',
                 color='darkgreen' if d >= 0 else 'darkred')

plt.suptitle('Per-Class Dice Analysis\nResidual connections improve all classes except CSF (−0.016)',
             fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(OUT_DIR / 'per_class_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print('  Saved: per_class_comparison.png')

# ══════════════════════════════════════════════════════════════
# FIGURE 3 — Prediction vs Ground Truth (Subject 1, Fold 1)
# ══════════════════════════════════════════════════════════════
print('Generating Figure 3 — Prediction comparison...')
try:
    subject = load_subject(1)
    model   = load_model('resunet3d', 1)

    if model is not None:
        pred_np = predict(model, subject)
        t1_np   = subject['T1_IR']['data'].squeeze(0).numpy()
        gt_np   = subject['label']['data'].squeeze(0).numpy().astype(int)

        # Pick 3 representative slices
        slices = [
            t1_np.shape[2] // 4,
            t1_np.shape[2] // 2,
            3 * t1_np.shape[2] // 4,
        ]

        fig, axes = plt.subplots(3, 4, figsize=(20, 14))

        for row, sl in enumerate(slices):
            # T1 input
            axes[row,0].imshow(t1_np[:,:,sl].T, cmap='gray', origin='lower')
            axes[row,0].set_title(f'T1 IR Input\n(slice {sl})',
                                   fontsize=10, fontweight='bold')
            axes[row,0].axis('off')

            # Ground truth
            axes[row,1].imshow(gt_np[:,:,sl].T, cmap=CMAP,
                               origin='lower', vmin=0, vmax=8)
            axes[row,1].set_title('Ground Truth', fontsize=10, fontweight='bold')
            axes[row,1].axis('off')

            # Prediction
            axes[row,2].imshow(pred_np[:,:,sl].T, cmap=CMAP,
                               origin='lower', vmin=0, vmax=8)
            axes[row,2].set_title('ResUNet3D Prediction',
                                   fontsize=10, fontweight='bold')
            axes[row,2].axis('off')

            # Error map
            err = (gt_np[:,:,sl] != pred_np[:,:,sl]).astype(np.uint8)
            axes[row,3].imshow(t1_np[:,:,sl].T, cmap='gray', origin='lower', alpha=0.5)
            axes[row,3].imshow(np.ma.masked_where(err.T==0, err.T),
                               cmap='Reds', origin='lower', alpha=0.8, vmin=0, vmax=1)
            err_pct = 100 * err.sum() / err.size
            axes[row,3].set_title(f'Error Map\n({err_pct:.1f}% wrong voxels)',
                                   fontsize=10, fontweight='bold')
            axes[row,3].axis('off')

        patches = [mpatches.Patch(color=COLORS[c], label=f'{c}:{LABEL_NAMES[c]}')
                   for c in range(9)]
        fig.legend(handles=patches, loc='lower center', ncol=5,
                   fontsize=9, framealpha=0.9, bbox_to_anchor=(0.5, -0.02))
        plt.suptitle('ResUNet3D — Segmentation Quality: Subject 1\n'
                     'Three axial slices showing input, GT, prediction, and errors',
                     fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(OUT_DIR / 'prediction_comparison_subject1.png',
                    dpi=150, bbox_inches='tight')
        plt.close()
        print('  Saved: prediction_comparison_subject1.png')

except Exception as e:
    print(f'  Skipped prediction figure: {e}')

# ══════════════════════════════════════════════════════════════
# FIGURE 4 — Failure Case Analysis
# ══════════════════════════════════════════════════════════════
print('Generating Figure 4 — Failure cases...')
try:
    subject = load_subject(3)   # Fold 3 had lowest Dice — worst case
    model   = load_model('resunet3d', 3)

    if model is not None:
        pred_np = predict(model, subject)
        t1_np   = subject['T1_IR']['data'].squeeze(0).numpy()
        gt_np   = subject['label']['data'].squeeze(0).numpy().astype(int)

        # Find worst slices
        err_per_slice = np.array([
            (gt_np[:,:,s] != pred_np[:,:,s]).sum()
            for s in range(gt_np.shape[2])
        ])
        worst_slices = np.argsort(err_per_slice)[::-1][:3]

        fig, axes = plt.subplots(3, 4, figsize=(20, 14))

        for row, sl in enumerate(worst_slices):
            sl = int(sl)
            err     = (gt_np[:,:,sl] != pred_np[:,:,sl]).astype(np.uint8)
            err_pct = 100 * err.sum() / err.size

            axes[row,0].imshow(t1_np[:,:,sl].T, cmap='gray', origin='lower')
            axes[row,0].set_title(f'T1 IR — Slice {sl}\n(worst error slice)',
                                   fontsize=10, fontweight='bold')
            axes[row,0].axis('off')

            axes[row,1].imshow(gt_np[:,:,sl].T, cmap=CMAP,
                               origin='lower', vmin=0, vmax=8)
            axes[row,1].set_title('Ground Truth', fontsize=10, fontweight='bold')
            axes[row,1].axis('off')

            axes[row,2].imshow(pred_np[:,:,sl].T, cmap=CMAP,
                               origin='lower', vmin=0, vmax=8)
            axes[row,2].set_title('Prediction', fontsize=10, fontweight='bold')
            axes[row,2].axis('off')

            axes[row,3].imshow(t1_np[:,:,sl].T, cmap='gray', origin='lower', alpha=0.4)
            axes[row,3].imshow(np.ma.masked_where(err.T==0, err.T),
                               cmap='Reds', origin='lower', alpha=0.9)
            axes[row,3].set_title(f'Error Map\n({err_pct:.1f}% wrong)',
                                   fontsize=10, fontweight='bold', color='red')
            axes[row,3].axis('off')

        patches = [mpatches.Patch(color=COLORS[c], label=f'{c}:{LABEL_NAMES[c]}')
                   for c in range(9)]
        fig.legend(handles=patches, loc='lower center', ncol=5,
                   fontsize=9, framealpha=0.9, bbox_to_anchor=(0.5, -0.02))
        plt.suptitle('Failure Case Analysis — Subject 3 (Lowest Dice Fold: 0.6417)\n'
                     'Three worst axial slices — red = misclassified voxels',
                     fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(OUT_DIR / 'failure_cases_subject3.png',
                    dpi=150, bbox_inches='tight')
        plt.close()
        print('  Saved: failure_cases_subject3.png')

except Exception as e:
    print(f'  Skipped failure case figure: {e}')

# ══════════════════════════════════════════════════════════════
# FIGURE 5 — Ablation Study Table
# ══════════════════════════════════════════════════════════════
print('Generating Figure 5 — Ablation table...')
fig, ax = plt.subplots(figsize=(14, 5))
ax.axis('off')

abl_data = [
    ['Configuration',                    'Mean CV Dice', 'Improvement'],
    ['UNet3D + Dice loss only',          '0.7210',       'Baseline ref'],
    ['UNet3D + Combined loss (Dice+CE)', '0.7500',       '+0.0290'],
    ['ResUNet3D + Combined loss',        '0.7737',       '+0.0237'],
    ['ResUNet3D + Aug (no elastic)',     '0.7737',       '—'],
]
tbl = ax.table(cellText=abl_data[1:], colLabels=abl_data[0],
               loc='center', cellLoc='center')
tbl.auto_set_font_size(False)
tbl.set_fontsize(12)
tbl.scale(1.5, 2.5)
for (r, c), cell in tbl.get_celld().items():
    if r == 0:
        cell.set_facecolor('#0f3460')
        cell.set_text_props(color='white', fontweight='bold')
    elif r == len(abl_data)-1:
        cell.set_facecolor('#e8f5e9')
    elif r % 2 == 0:
        cell.set_facecolor('#f5f5f5')
    cell.set_edgecolor('#cccccc')
ax.set_title('Ablation Study — Contribution of Each Design Choice',
             fontsize=13, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig(OUT_DIR / 'ablation_study.png', dpi=150, bbox_inches='tight')
plt.close()
print('  Saved: ablation_study.png')

# ══════════════════════════════════════════════════════════════
print('\n' + '='*50)
print('ALL FIGURES GENERATED')
print('='*50)
for f in sorted(OUT_DIR.glob('*.png')):
    print(f'  {f.name:<55} {f.stat().st_size//1024:>5} KB')
print(f'\nTotal: {len(list(OUT_DIR.glob("*.png")))} figures')
print('Ready for report!')