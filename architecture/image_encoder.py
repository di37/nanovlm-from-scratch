import os, sys
from os.path import dirname as up

sys.path.append(os.path.abspath(os.path.join(up(__file__), os.pardir)))

import torch, torch.nn as nn, torch.nn.functional as F

class ImageEncoder(nn.Module):
    def __init__(self, embed_dim):
        super().__init__()
        self.convolutions = nn.Sequential(
            nn.Conv2d(3, 32, 3, 2, 1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, 2, 1),
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, 2, 1),
            nn.ReLU(),
            nn.Conv2d(128, 256, 3, 2, 1),
            nn.ReLU(),
        )

        self.projection = nn.Linear(256, embed_dim)
        self.layernorm1 = nn.LayerNorm(embed_dim)

    def forward(self, x):
        x = self.convolutions(x)
        x = x.mean(dim=[2, 3])
        x = self.projection(x)
        x = F.normalize(self.layernorm1(x), dim=-1)
        return x
