import torch
import torch.nn as nn

class SEBlock1D(nn.Module):
    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(channels, channels // reduction),
            nn.ReLU(),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        return x * self.se(x).unsqueeze(-1)


class EMG_CNN_GRU(nn.Module):
    def __init__(self, n_ch: int, n_classes: int, model_cfg: dict): 
        super().__init__()
        c1, c2, c3 = model_cfg["conv_channels"]
        k1, k2, k3 = model_cfg["kernel_sizes"]
        dropout = model_cfg["dropout"]

        self.layer_1 = nn.Sequential(
            nn.Conv1d(n_ch, c1, kernel_size=k1, padding=k1 // 2),
            nn.BatchNorm1d(c1),
            nn.ReLU(),
            nn.MaxPool1d(2)
        )

        layer_2_modules = [
            nn.Conv1d(c1, c2, kernel_size=k2, padding=k2 // 2),
            nn.BatchNorm1d(c2),
            nn.ReLU(),
            nn.MaxPool1d(2),
        ]
        if model_cfg.get("use_se", True):
            layer_2_modules.append(SEBlock1D(c2, reduction=model_cfg.get("se_reduction", 4)))
        self.layer_2 = nn.Sequential(*layer_2_modules)

        self.layer_3 = nn.Sequential(
            nn.Conv1d(c2, c3, kernel_size=k3, padding=k3 // 2),
            nn.BatchNorm1d(c3),
            nn.ReLU(),
            nn.MaxPool1d(2) 
        )

        gru_hidden = model_cfg["gru_hidden"]
        bidirectional = model_cfg["bidirectional"]

        self.gru = nn.GRU(
            input_size=c3,
            hidden_size=gru_hidden,
            num_layers=model_cfg["gru_layers"],
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if model_cfg["gru_layers"] > 1 else 0.0
        )

        out_dim = gru_hidden * (2 if bidirectional else 1)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(out_dim, n_classes)
        )

    def forward(self, x):
        x = self.layer_1(x)
        x = self.layer_2(x)
        x = self.layer_3(x)
        x = x.permute(0, 2, 1)
        out, _ = self.gru(x)
        return self.head(out.mean(dim=1))


def build_model(cfg: dict) -> nn.Module:
    n_ch = cfg["data"]["n_channels"]
    n_classes = cfg["data"]["n_classes"]
    arch = cfg["model"]["arch"]

    if arch == "EMG_CNN_GRU":
        return EMG_CNN_GRU(n_ch, n_classes, cfg["model"])
    raise ValueError(f"Unknown architecture: {arch}")
