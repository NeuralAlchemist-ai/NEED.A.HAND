import torch.nn as nn
import torch
class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.in_features = cfg["input_size"]
        self.hid1 = cfg["hidden_size_1"]
        self.hid2 = cfg["hidden_size_2"]
        self.hid3 = cfg["hidden_size_3"]
        self.n_classes = cfg["n_classes"]
        self.dropout = cfg["dropout"]


        self.net = nn.Sequential(
            nn.Linear(self.in_features, self.hid1),
            nn.BatchNorm1d(self.hid1),
            nn.SiLU(),
            nn.Dropout(self.dropout),

            nn.Linear(self.hid1, self.hid2),
            nn.BatchNorm1d(self.hid2),
            nn.SiLU(),
            nn.Dropout(self.dropout),

            nn.Linear(self.hid2, self.hid3),
            nn.BatchNorm1d(self.hid3),
            nn.SiLU(),
            nn.Dropout(self.dropout * 0.5),

            nn.Linear(self.hid3, self.n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)