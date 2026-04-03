import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_msssim import ms_ssim

class RateDistortionLoss(nn.Module):
    def __init__(self, target_lambda=0.01, use_msssim=False, alpha=0.84):
        super().__init__()
        self.target_lambda = target_lambda
        self.use_msssim = use_msssim
        self.alpha = alpha

    def forward(self, original, reconstructed, estimated_bpp):
        rate_loss = self.target_lambda * estimated_bpp

        if not self.use_msssim:
            distortion = F.mse_loss(reconstructed, original)
        else:
            msssim_val = ms_ssim(reconstructed, original, data_range=1.0, size_average=True)
            l1_val = F.l1_loss(reconstructed, original)
            distortion = self.alpha * (1.0 - msssim_val) + (1.0 - self.alpha) * l1_val

        return rate_loss + distortion, rate_loss, distortion
