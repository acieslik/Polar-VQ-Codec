"""Training script for Polar-VQ Codec with multi-stage curriculum.

Stage A (epochs 0–stage_a_end):   Geometric foundation. MSE only, λ≈0.
        Context model trains on detached latents (no rate gradient to encoder).
Stage B (stage_a_end–stage_b_end): R-D optimization. λ warmup over 15 epochs.
Stage C (stage_b_end–end):         Perceptual fine-tuning. MS-SSIM + L1 loss.
"""

import argparse
import csv
import glob
import math
import os
import sys

import torch
import torch.backends.cudnn
import torch.nn.functional as F
from torch.amp import GradScaler, autocast
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader
from PIL import Image
from torchvision import datasets, transforms
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from polar_vq.codec import PolarVQCodec
from polar_vq.losses import RateDistortionLoss


def get_args():
    p = argparse.ArgumentParser(description='Polar-VQ Codec Training')
    p.add_argument('--data-dir', type=str, default='data/train',
                   help='Training data directory (ImageFolder layout)')
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--target-lambda', type=float, default=0.01,
                   help='Target λ for Stage B (MSE scale)')
    p.add_argument('--checkpoint-dir', type=str, default='checkpoints')
    p.add_argument('--resume', type=str, default=None,
                   help='Path to checkpoint to resume from')
    p.add_argument('--device', type=str, default='auto')
    p.add_argument('--stage-a-end', type=int, default=10)
    p.add_argument('--stage-b-end', type=int, default=60)
    p.add_argument('--warmup-steps', type=int, default=500)
    p.add_argument('--dead-restart-interval', type=int, default=100,
                   help='Restart dead codebook entries every N steps')
    p.add_argument('--val-dir', type=str, default=None,
                   help='Validation image directory (e.g. Kodak). Skipped if not set.')
    p.add_argument('--val-interval', type=int, default=5,
                   help='Run validation every N epochs')
    return p.parse_args()


def get_dataloader(data_dir, batch_size):
    transform = transforms.Compose([
        transforms.Resize(256, interpolation=transforms.InterpolationMode.LANCZOS),
        transforms.RandomCrop(256),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ToTensor(),
    ])
    dataset = datasets.ImageFolder(data_dir, transform=transform)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True,
                      num_workers=4, pin_memory=True, drop_last=True,
                      persistent_workers=True)


def get_stage_config(epoch, args):
    """Return training stage configuration for current epoch."""
    if epoch < args.stage_a_end:
        return {
            'name': 'A',
            'use_msssim': False,
            'lam': 1e-6,
            'train_context': True,   # train on detached latents
            'detach_bpp': True,      # no rate gradient to encoder
        }
    elif epoch < args.stage_b_end:
        # Linear λ warmup over 15 epochs of Stage B
        warmup_epochs = 15
        progress = min(1.0, (epoch - args.stage_a_end) / warmup_epochs)
        return {
            'name': 'B',
            'use_msssim': False,
            'lam': args.target_lambda * progress,
            'train_context': True,
            'detach_bpp': False,
        }
    else:
        # Stage C: MS-SSIM scale requires λ / ~20
        return {
            'name': 'C',
            'use_msssim': True,
            'lam': args.target_lambda / 20.0,
            'train_context': True,
            'detach_bpp': False,
        }


@torch.no_grad()
def validate(model, val_dir, device):
    """Run eval on validation images, return avg PSNR and BPP."""
    model.eval()
    to_tensor = transforms.ToTensor()
    exts = ('*.png', '*.jpg', '*.jpeg', '*.bmp')
    paths = []
    for ext in exts:
        paths.extend(glob.glob(os.path.join(val_dir, ext)))
    if not paths:
        return None, None

    total_psnr = 0.0
    total_bpp = 0.0
    for p in paths:
        img = Image.open(p).convert('RGB')
        x = to_tensor(img).unsqueeze(0).to(device)
        # Pad to multiple of 64 for encoder
        _, _, h, w = x.shape
        pad_h = (64 - h % 64) % 64
        pad_w = (64 - w % 64) % 64
        if pad_h or pad_w:
            x_pad = F.pad(x, (0, pad_w, 0, pad_h), mode='reflect')
        else:
            x_pad = x
        with autocast('cuda'):
            rec, info = model(x_pad)
        rec = rec[:, :, :h, :w].clamp(0, 1)
        mse = torch.mean((x - rec) ** 2).item()
        img_psnr = 10 * math.log10(1.0 / max(mse, 1e-10))
        total_psnr += img_psnr
        total_bpp += info['bpp'].item()
    n = len(paths)
    return total_psnr / n, total_bpp / n


def train(args):
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    print(f"Device: {device}")

    # Performance flags
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision('high')  # enable TF32

    model = PolarVQCodec().to(device=device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    # Cosine decay with linear warmup
    warmup_sched = LinearLR(optimizer, start_factor=0.01,
                            total_iters=args.warmup_steps)
    # Rough estimate of total steps for cosine period
    cosine_sched = CosineAnnealingLR(optimizer,
                                      T_max=max(1, args.epochs * 500))
    scheduler = SequentialLR(optimizer, [warmup_sched, cosine_sched],
                             milestones=[args.warmup_steps])

    start_epoch = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        if 'scheduler' in ckpt:
            scheduler.load_state_dict(ckpt['scheduler'])
        start_epoch = ckpt['epoch']
        print(f"Resumed from epoch {start_epoch}")

    scaler = GradScaler('cuda')

    dataloader = get_dataloader(args.data_dir, args.batch_size)
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    global_step = start_epoch * len(dataloader)

    for epoch in range(start_epoch, args.epochs):
        cfg = get_stage_config(epoch, args)
        criterion = RateDistortionLoss(
            target_lambda=cfg['lam'], use_msssim=cfg['use_msssim'])

        model.train()

        # Freeze / unfreeze context model
        for p in model.context_model.parameters():
            p.requires_grad = cfg['train_context']

        epoch_loss = 0.0
        epoch_bpp = 0.0
        epoch_distortion = 0.0
        log_interval = 20

        pbar = tqdm(dataloader,
                    desc=f"[Stage {cfg['name']}] Epoch {epoch+1}/{args.epochs}")

        for batch_idx, (imgs, _) in enumerate(pbar):
            imgs = imgs.to(device, non_blocking=True,
                          memory_format=torch.channels_last)
            optimizer.zero_grad(set_to_none=True)

            with autocast('cuda'):
                reconstructed, info = model(imgs)

                bpp = info['bpp']
                # Stage A: detach BPP so rate gradient doesn't reach encoder
                if cfg.get('detach_bpp'):
                    bpp_for_loss = bpp.detach()
                else:
                    bpp_for_loss = bpp
                loss, r_loss, d_loss = criterion(imgs, reconstructed, bpp_for_loss)
                total_loss = loss + info['commitment_loss']

            scaler.scale(total_loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            epoch_loss += total_loss.detach()
            epoch_bpp += bpp.detach()
            epoch_distortion += d_loss.detach()
            global_step += 1

            # Only sync GPU→CPU for progress bar periodically
            if batch_idx % log_interval == 0 or batch_idx == len(dataloader) - 1:
                pbar.set_postfix({
                    'loss': f'{total_loss.item():.4f}',
                    'bpp': f'{bpp.item():.3f}',
                    'D': f'{d_loss.item():.4f}',
                    'λ': f'{cfg["lam"]:.5f}',
                })

            # Restart dead codebook entries (Stage A only)
            if cfg['name'] == 'A' and (batch_idx + 1) % args.dead_restart_interval == 0:
                with torch.no_grad():
                    latents = model.encoder(imgs)
                    flat = latents.permute(0, 2, 3, 1).reshape(
                        -1, latents.size(1))
                    model.quantizer.restart_dead_entries(flat)

        n = len(dataloader)
        avg_loss = (epoch_loss / n).item()
        avg_bpp = (epoch_bpp / n).item()
        avg_distortion = (epoch_distortion / n).item()
        print(f"Epoch {epoch+1} | Stage {cfg['name']} | "
              f"Loss: {avg_loss:.4f} | BPP: {avg_bpp:.3f} | D: {avg_distortion:.4f}")

        # Log metrics to lightweight CSV
        metrics_path = os.path.join(args.checkpoint_dir, 'metrics.csv')
        write_header = not os.path.exists(metrics_path)
        with open(metrics_path, 'a', newline='') as f:
            writer = csv.writer(f)
            if write_header:
                writer.writerow(['epoch', 'stage', 'loss', 'bpp', 'distortion', 'lambda'])
            writer.writerow([epoch + 1, cfg['name'],
                             f'{avg_loss:.6f}', f'{avg_bpp:.4f}',
                             f'{avg_distortion:.6f}', f'{cfg["lam"]:.6f}'])

        # Periodic validation
        if args.val_dir and (epoch + 1) % args.val_interval == 0:
            val_psnr, val_bpp = validate(model, args.val_dir, device)
            if val_psnr is not None:
                print(f"  Val PSNR: {val_psnr:.2f} dB | Val BPP: {val_bpp:.3f}")

        # Save only latest.pth (overwrite previous to save disk)
        ckpt_data = {
            'epoch': epoch + 1,
            'model': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict(),
            'args': vars(args),
        }
        torch.save(ckpt_data,
                    os.path.join(args.checkpoint_dir, 'latest.pth'))


if __name__ == '__main__':
    train(get_args())
