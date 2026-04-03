import torch
import torch.nn as nn

class Encoder(nn.Module):
    def __init__(self, in_channels=3, latent_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 128, kernel_size=5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv2d(128, 192, kernel_size=5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv2d(192, latent_dim, kernel_size=5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv2d(latent_dim, latent_dim, kernel_size=3, stride=1, padding=1),
            nn.GELU()
        )

    def forward(self, x):
        return self.net(x)
