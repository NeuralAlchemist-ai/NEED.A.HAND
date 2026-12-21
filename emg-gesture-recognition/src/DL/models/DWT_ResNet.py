import torch
import torch.nn as nn
import torch.nn.functional as F


class DWT1D(nn.Module):
    """1D Discrete Wavelet Transform downsampling (Haar or Daubechies-4)."""
    def __init__(self, channels: int, wavelet: str = "db4"):
        super().__init__()
        self.channels = channels
        if wavelet == "haar":
            low = [0.7071067811865475, 0.7071067811865475]
            high = [-0.7071067811865475, 0.7071067811865475]
        elif wavelet == "db4":
            low = [
                -0.010597401785069032, 0.0328830116668852,
                0.030841381835560764, -0.18703481171909309,
                -0.027983769416859854, 0.6308807679298589,
                0.7148465705529157, 0.2303778133088965
            ]
            high = [
                -0.2303778133088965, 0.7148465705529157,
                -0.6308807679298589, -0.027983769416859854,
                0.18703481171909309, 0.030841381835560764,
                -0.0328830116668852, -0.010597401785069032
            ]
        else:
            raise ValueError(f"Unsupported wavelet: {wavelet}")

        self.k_len = len(low)
        kernel = torch.tensor([low, high], dtype=torch.float32).unsqueeze(1)  # [2, 1, K]
        self.register_buffer("weight", kernel.repeat(channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pad_total = self.k_len - 2
        pad_left = pad_total // 2
        pad_right = pad_total - pad_left + (x.size(-1) % 2)
        x = F.pad(x, (pad_left, pad_right), mode="reflect")
        return F.conv1d(x, self.weight, stride=2, groups=self.channels)


class SEBlock1D(nn.Module):
    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        mid = max(4, channels // reduction)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(channels, mid),
            nn.SiLU(),
            nn.Linear(mid, channels),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.se(x).unsqueeze(-1)


class ResBlock1D(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 5, dropout: float = 0.2,
                 use_se: bool = True, se_reduction: int = 4):
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, padding=pad, bias=False)
        self.bn1 = nn.BatchNorm1d(channels)
        self.act = nn.SiLU()
        self.drop = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, padding=pad, bias=False)
        self.bn2 = nn.BatchNorm1d(channels)
        self.se = SEBlock1D(channels, reduction=se_reduction) if use_se else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn1(self.conv1(x)))
        out = self.drop(out)
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        return self.act(out + x)


class EMG_DWT_ResNet(nn.Module):
    def __init__(self, model_cfg: dict):
        super().__init__()
        base_ch = model_cfg.get("base_channels", 32)
        k1, k2, k3 = model_cfg.get("kernel_sizes", [5, 5, 3])
        wavelet = model_cfg.get("wavelet", "db4")
        use_se = model_cfg.get("use_se", True)
        se_red = model_cfg.get("se_reduction", 4)
        dropout = model_cfg.get("dropout", 0.35)
        n_classes = model_cfg.get("n_classes", 8)
        n_ch = model_cfg.get("n_channels", 6)

        self.stem = nn.Sequential(
            nn.Conv1d(n_ch, base_ch, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(base_ch),
            nn.SiLU()
        )

        self.stage1 = ResBlock1D(base_ch, kernel_size=k1, dropout=dropout * 0.5, use_se=use_se, se_reduction=se_red)
        self.dwt1 = DWT1D(base_ch, wavelet=wavelet)

        self.stage2 = ResBlock1D(base_ch * 2, kernel_size=k2, dropout=dropout * 0.5, use_se=use_se, se_reduction=se_red)
        self.dwt2 = DWT1D(base_ch * 2, wavelet=wavelet)

        self.stage3 = ResBlock1D(base_ch * 4, kernel_size=k3, dropout=dropout * 0.5, use_se=use_se, se_reduction=se_red)
        self.dwt3 = DWT1D(base_ch * 4, wavelet=wavelet)

        feat_dim = base_ch * 8 * 2
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feat_dim, n_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.dwt1(self.stage1(x))
        x = self.dwt2(self.stage2(x))
        x = self.dwt3(self.stage3(x))

        avg_p = F.adaptive_avg_pool1d(x, 1).squeeze(-1)
        max_p = F.adaptive_max_pool1d(x, 1).squeeze(-1)
        return self.head(torch.cat([avg_p, max_p], dim=1))
