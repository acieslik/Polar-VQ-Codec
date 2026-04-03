import torch
import torch.nn as nn

class Decoder(nn.Module):
    def __init__(self, latent_dim=256, out_channels=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(latent_dim, latent_dim, kernel_size=3, stride=1, padding=1),
            nn.GELU(),
            nn.ConvTranspose2d(latent_dim, 192, kernel_size=5, stride=2, padding=2, output_padding=1),
            nn.GELU(),
            nn.ConvTranspose2d(192, 128, kernel_size=5, stride=2, padding=2, output_padding=1),
            nn.GELU(),
            nn.ConvTranspose2d(128, out_channels, kernel_size=5, stride=2, padding=2, output_padding=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x)
