"""
model.py — Three 3-D segmentation architectures for MRBrainS13.

1. UNet3D         – vanilla 3-D U-Net (baseline)
2. ResUNet3D      – U-Net with residual encoder blocks
3. AttentionUNet3D– U-Net with attention gates in the decoder

All models:
    in_channels  = 3   (T1, T1_IR, T2_FLAIR)
    num_classes  = 9   (background + 8 tissue types)
    base_filters = 32  (adjustable)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ══════════════════════════════════════════════════════════════════════════════
#  Shared building blocks
# ══════════════════════════════════════════════════════════════════════════════

class ConvBlock(nn.Module):
    """Standard double-conv block: (Conv→BN→ReLU) × 2."""

    def __init__(self, in_ch, out_ch, dropout_p=0.0):
        super().__init__()
        layers = [
            nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if dropout_p > 0:
            layers.append(nn.Dropout3d(p=dropout_p))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class ResConvBlock(nn.Module):
    """
    Residual double-conv block.
    Adds a 1×1×1 projection shortcut when channel dims differ.
    """

    def __init__(self, in_ch, out_ch, dropout_p=0.0):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(out_ch),
        )
        self.skip = (
            nn.Sequential(
                nn.Conv3d(in_ch, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm3d(out_ch),
            )
            if in_ch != out_ch
            else nn.Identity()
        )
        self.relu = nn.ReLU(inplace=True)
        self.drop = nn.Dropout3d(p=dropout_p) if dropout_p > 0 else nn.Identity()

    def forward(self, x):
        return self.drop(self.relu(self.conv(x) + self.skip(x)))


class AttentionGate(nn.Module):
    """
    Attention Gate (Oktay et al., 2018).
    Learns to suppress irrelevant spatial regions in skip connections.

    g : gating signal from decoder  [B, g_ch, ...]
    x : skip feature from encoder   [B, x_ch, ...]
    """

    def __init__(self, x_ch, g_ch, inter_ch):
        super().__init__()
        self.Wx = nn.Sequential(
            nn.Conv3d(x_ch, inter_ch, kernel_size=1, bias=False),
            nn.BatchNorm3d(inter_ch),
        )
        self.Wg = nn.Sequential(
            nn.Conv3d(g_ch, inter_ch, kernel_size=1, bias=False),
            nn.BatchNorm3d(inter_ch),
        )
        self.psi = nn.Sequential(
            nn.Conv3d(inter_ch, 1, kernel_size=1, bias=False),
            nn.BatchNorm3d(1),
            nn.Sigmoid(),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x, g):
        # Upsample g to match x spatial size if needed
        if g.shape[2:] != x.shape[2:]:
            g = F.interpolate(g, size=x.shape[2:], mode="trilinear", align_corners=False)
        att = self.relu(self.Wx(x) + self.Wg(g))
        att = self.psi(att)          # [B, 1, D, H, W] soft mask
        return x * att               # attended skip feature


# ══════════════════════════════════════════════════════════════════════════════
#  1. Baseline 3-D U-Net
# ══════════════════════════════════════════════════════════════════════════════

class UNet3D(nn.Module):
    """
    Vanilla 3-D U-Net (Çiçek et al., 2016) – coursework baseline.

    Encoder depth: 4 levels + bottleneck
    Skip connections via concatenation
    Transposed convolution upsampling
    """

    def __init__(self, in_channels=3, num_classes=9, base_filters=32):
        super().__init__()
        f = base_filters

        # Encoder
        self.enc1 = ConvBlock(in_channels, f)
        self.enc2 = ConvBlock(f,     f * 2)
        self.enc3 = ConvBlock(f * 2, f * 4)
        self.enc4 = ConvBlock(f * 4, f * 8)
        self.pool = nn.MaxPool3d(2)

        # Bottleneck
        self.bottleneck = ConvBlock(f * 8, f * 16, dropout_p=0.3)

        # Decoder
        self.up4  = nn.ConvTranspose3d(f * 16, f * 8,  kernel_size=2, stride=2)
        self.dec4 = ConvBlock(f * 16, f * 8)

        self.up3  = nn.ConvTranspose3d(f * 8,  f * 4,  kernel_size=2, stride=2)
        self.dec3 = ConvBlock(f * 8,  f * 4)

        self.up2  = nn.ConvTranspose3d(f * 4,  f * 2,  kernel_size=2, stride=2)
        self.dec2 = ConvBlock(f * 4,  f * 2)

        self.up1  = nn.ConvTranspose3d(f * 2,  f,      kernel_size=2, stride=2)
        self.dec1 = ConvBlock(f * 2,  f)

        # Output
        self.out = nn.Conv3d(f, num_classes, kernel_size=1)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm3d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        b = self.bottleneck(self.pool(e4))

        d4 = self.dec4(torch.cat([self.up4(b),  e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))

        return self.out(d1)   # [B, num_classes, D, H, W]


# ══════════════════════════════════════════════════════════════════════════════
#  2. Residual U-Net (Improvement A)
# ══════════════════════════════════════════════════════════════════════════════

class ResUNet3D(nn.Module):
    """
    3-D U-Net with residual encoder blocks.
    Residual connections ease gradient flow – important with only 5 subjects.
    Architecture otherwise identical to UNet3D for fair comparison.
    """

    def __init__(self, in_channels=3, num_classes=9, base_filters=32):
        super().__init__()
        f = base_filters

        self.enc1 = ResConvBlock(in_channels, f)
        self.enc2 = ResConvBlock(f,     f * 2)
        self.enc3 = ResConvBlock(f * 2, f * 4)
        self.enc4 = ResConvBlock(f * 4, f * 8)
        self.pool = nn.MaxPool3d(2)

        self.bottleneck = ResConvBlock(f * 8, f * 16, dropout_p=0.3)

        self.up4  = nn.ConvTranspose3d(f * 16, f * 8,  kernel_size=2, stride=2)
        self.dec4 = ResConvBlock(f * 16, f * 8)

        self.up3  = nn.ConvTranspose3d(f * 8,  f * 4,  kernel_size=2, stride=2)
        self.dec3 = ResConvBlock(f * 8,  f * 4)

        self.up2  = nn.ConvTranspose3d(f * 4,  f * 2,  kernel_size=2, stride=2)
        self.dec2 = ResConvBlock(f * 4,  f * 2)

        self.up1  = nn.ConvTranspose3d(f * 2,  f,      kernel_size=2, stride=2)
        self.dec1 = ResConvBlock(f * 2,  f)

        self.out  = nn.Conv3d(f, num_classes, kernel_size=1)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm3d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        b = self.bottleneck(self.pool(e4))

        d4 = self.dec4(torch.cat([self.up4(b),  e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))

        return self.out(d1)


# ══════════════════════════════════════════════════════════════════════════════
#  3. Attention U-Net (Improvement B)
# ══════════════════════════════════════════════════════════════════════════════

class AttentionUNet3D(nn.Module):
    """
    3-D Attention U-Net (Oktay et al., 2018).
    Attention gates on skip connections focus the decoder on relevant
    structures – particularly helpful for small classes (CSF, Basal Ganglia).
    """

    def __init__(self, in_channels=3, num_classes=9, base_filters=32):
        super().__init__()
        f = base_filters

        # Encoder
        self.enc1 = ConvBlock(in_channels, f)
        self.enc2 = ConvBlock(f,     f * 2)
        self.enc3 = ConvBlock(f * 2, f * 4)
        self.enc4 = ConvBlock(f * 4, f * 8)
        self.pool = nn.MaxPool3d(2)

        # Bottleneck
        self.bottleneck = ConvBlock(f * 8, f * 16, dropout_p=0.3)

        # Attention gates
        self.att4 = AttentionGate(x_ch=f * 8,  g_ch=f * 8,  inter_ch=f * 4)
        self.att3 = AttentionGate(x_ch=f * 4,  g_ch=f * 4,  inter_ch=f * 2)
        self.att2 = AttentionGate(x_ch=f * 2,  g_ch=f * 2,  inter_ch=f)
        self.att1 = AttentionGate(x_ch=f,       g_ch=f,       inter_ch=f // 2)

        # Decoder
        self.up4  = nn.ConvTranspose3d(f * 16, f * 8,  kernel_size=2, stride=2)
        self.dec4 = ConvBlock(f * 16, f * 8)

        self.up3  = nn.ConvTranspose3d(f * 8,  f * 4,  kernel_size=2, stride=2)
        self.dec3 = ConvBlock(f * 8,  f * 4)

        self.up2  = nn.ConvTranspose3d(f * 4,  f * 2,  kernel_size=2, stride=2)
        self.dec2 = ConvBlock(f * 4,  f * 2)

        self.up1  = nn.ConvTranspose3d(f * 2,  f,      kernel_size=2, stride=2)
        self.dec1 = ConvBlock(f * 2,  f)

        self.out  = nn.Conv3d(f, num_classes, kernel_size=1)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm3d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        b = self.bottleneck(self.pool(e4))

        up4 = self.up4(b)
        d4  = self.dec4(torch.cat([up4, self.att4(e4, up4)], dim=1))

        up3 = self.up3(d4)
        d3  = self.dec3(torch.cat([up3, self.att3(e3, up3)], dim=1))

        up2 = self.up2(d3)
        d2  = self.dec2(torch.cat([up2, self.att2(e2, up2)], dim=1))

        up1 = self.up1(d2)
        d1  = self.dec1(torch.cat([up1, self.att1(e1, up1)], dim=1))

        return self.out(d1)


# ══════════════════════════════════════════════════════════════════════════════
#  Factory function
# ══════════════════════════════════════════════════════════════════════════════

def build_model(model_name: str, in_channels=3, num_classes=9, base_filters=32):
    """Instantiate a model by name string (matches config.yaml)."""
    registry = {
        "unet3d":      UNet3D,
        "resunet3d":   ResUNet3D,
        "attunet3d":   AttentionUNet3D,
    }
    if model_name not in registry:
        raise ValueError(f"Unknown model '{model_name}'. Choose from {list(registry)}")
    return registry[model_name](
        in_channels=in_channels,
        num_classes=num_classes,
        base_filters=base_filters,
    )


# ── Quick sanity check ────────────────────────────────────────────────────────
if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.randn(1, 3, 64, 64, 64).to(device)

    for name in ["unet3d", "resunet3d", "attunet3d"]:
        model = build_model(name).to(device)
        out = model(x)
        params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"{name:15s} | output: {tuple(out.shape)} | params: {params/1e6:.2f}M")
