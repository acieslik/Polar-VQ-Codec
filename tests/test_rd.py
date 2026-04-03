import torch
from polar_vq.losses import RateDistortionLoss

def test_rd_loss():
    loss_fn = RateDistortionLoss(target_lambda=0.01)
    
    orig = torch.rand(2, 3, 64, 64)
    rec = torch.rand(2, 3, 64, 64)
    bpp = torch.tensor(0.5)
    
    total, r_loss, d_loss = loss_fn(orig, rec, bpp)
    
    assert r_loss.item() > 0
    assert d_loss.item() >= 0
    assert abs(total.item() - (r_loss.item() + d_loss.item())) < 1e-6

def test_rd_loss_msssim():
    loss_fn = RateDistortionLoss(target_lambda=0.01, use_msssim=True)
    
    # MS-SSIM requires at least 256x256 image with normal scale factors
    orig = torch.rand(1, 3, 256, 256)
    rec = torch.rand(1, 3, 256, 256)
    bpp = torch.tensor(0.5)
    
    total, r_loss, d_loss = loss_fn(orig, rec, bpp)
    
    assert total.item() > 0
