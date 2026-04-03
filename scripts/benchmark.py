"""Benchmark Polar-VQ codec against JPEG, PNG, and WebP on the Kodak dataset.

Produces:
  - CSV with per-image BPP / PSNR / MS-SSIM for each codec
  - Rate-Distortion curve plots saved to results/rd_curves/
  - Visual comparison grids saved to results/visual_comparisons/
"""

import argparse
import csv
import io
import math
import os
import sys

import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from pytorch_msssim import ms_ssim

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from polar_vq.codec import PolarVQCodec


def psnr(img1, img2):
    """Compute PSNR between two [0,1] float tensors."""
    mse = torch.mean((img1 - img2) ** 2).item()
    if mse < 1e-10:
        return 100.0
    return 10 * math.log10(1.0 / mse)


def compute_msssim(img1, img2):
    """Compute MS-SSIM between two [0,1] float tensors [1,3,H,W]."""
    return ms_ssim(img1, img2, data_range=1.0, size_average=True).item()


def bpp_from_bytes(size_bytes, height, width):
    return (size_bytes * 8) / (height * width)


# ------------------------------------------------------------------ #
#  Baseline codecs                                                     #
# ------------------------------------------------------------------ #

def compress_baseline(img_pil, codec, quality):
    """Compress with a PIL-supported codec, return (bpp, reconstructed_tensor)."""
    buf = io.BytesIO()
    fmt_map = {'jpeg': 'JPEG', 'webp': 'WebP', 'png': 'PNG'}
    fmt = fmt_map[codec]

    save_kwargs = {'format': fmt}
    if codec != 'png':
        save_kwargs['quality'] = quality

    img_pil.save(buf, **save_kwargs)
    size = buf.tell()

    buf.seek(0)
    rec_pil = Image.open(buf).convert('RGB')
    to_tensor = transforms.ToTensor()
    rec_t = to_tensor(rec_pil).unsqueeze(0)

    w, h = img_pil.size
    return bpp_from_bytes(size, h, w), rec_t


def evaluate_baselines(img_pil, img_tensor):
    """Run JPEG / WebP / PNG baselines at multiple quality levels."""
    rows = []
    quality_levels = [5, 10, 20, 30, 50, 75, 90, 95]

    for codec in ['jpeg', 'webp']:
        for q in quality_levels:
            bpp, rec = compress_baseline(img_pil, codec, q)
            p = psnr(img_tensor, rec)
            ms = compute_msssim(img_tensor, rec)
            rows.append({
                'codec': codec.upper(), 'quality': q,
                'bpp': bpp, 'psnr': p, 'msssim': ms,
            })

    # PNG: single lossless point
    bpp, rec = compress_baseline(img_pil, 'png', None)
    p = psnr(img_tensor, rec)
    ms = compute_msssim(img_tensor, rec)
    rows.append({
        'codec': 'PNG', 'quality': 'lossless',
        'bpp': bpp, 'psnr': p, 'msssim': ms,
    })

    return rows


# ------------------------------------------------------------------ #
#  Polar-VQ evaluation                                                 #
# ------------------------------------------------------------------ #

def evaluate_polar_vq(model, img_tensor, device):
    """Evaluate Polar-VQ codec on a single image."""
    model.eval()
    x = img_tensor.to(device)

    with torch.no_grad():
        reconstructed, info = model(x)
        bpp = info['bpp'].item()
        rec_cpu = reconstructed.cpu()

    p = psnr(img_tensor, rec_cpu)
    ms = compute_msssim(img_tensor, rec_cpu)

    return {'codec': 'Polar-VQ', 'quality': 'trained',
            'bpp': bpp, 'psnr': p, 'msssim': ms}, rec_cpu


# ------------------------------------------------------------------ #
#  R-D curve plotting                                                  #
# ------------------------------------------------------------------ #

def plot_rd_curves(all_results, output_dir):
    """Plot BPP vs PSNR and BPP vs MS-SSIM curves."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available, skipping plots")
        return

    os.makedirs(output_dir, exist_ok=True)

    codecs = {}
    for r in all_results:
        codec = r['codec']
        if codec not in codecs:
            codecs[codec] = {'bpp': [], 'psnr': [], 'msssim': []}
        codecs[codec]['bpp'].append(r['bpp'])
        codecs[codec]['psnr'].append(r['psnr'])
        codecs[codec]['msssim'].append(r['msssim'])

    colors = {'JPEG': '#e74c3c', 'WEBP': '#3498db', 'PNG': '#2ecc71',
              'Polar-VQ': '#9b59b6'}
    markers = {'JPEG': 's', 'WEBP': '^', 'PNG': 'D', 'Polar-VQ': 'o'}

    for metric, ylabel in [('psnr', 'PSNR (dB)'), ('msssim', 'MS-SSIM')]:
        fig, ax = plt.subplots(figsize=(10, 7))
        for codec, data in sorted(codecs.items()):
            bpps = data['bpp']
            vals = data[metric]
            order = np.argsort(bpps)
            bpps = np.array(bpps)[order]
            vals = np.array(vals)[order]
            ax.plot(bpps, vals,
                    marker=markers.get(codec, 'x'),
                    color=colors.get(codec, '#333'),
                    label=codec, linewidth=2, markersize=6)

        ax.set_xlabel('Bits Per Pixel (BPP)', fontsize=13)
        ax.set_ylabel(ylabel, fontsize=13)
        ax.set_title(f'Rate-Distortion Curve — {ylabel} vs BPP', fontsize=15)
        ax.legend(fontsize=12)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(output_dir, f'rd_{metric}.png'), dpi=150)
        plt.close(fig)
        print(f"  Saved {output_dir}/rd_{metric}.png")


# ------------------------------------------------------------------ #
#  Main                                                                #
# ------------------------------------------------------------------ #

def main():
    parser = argparse.ArgumentParser(
        description='Benchmark Polar-VQ codec against JPEG/PNG/WebP')
    parser.add_argument('--dataset', type=str, default='data/kodak',
                        help='Path to Kodak image directory')
    parser.add_argument('--weights', type=str, default=None,
                        help='Path to trained Polar-VQ weights')
    parser.add_argument('--output-dir', type=str, default='results',
                        help='Output directory for results')
    parser.add_argument('--device', type=str, default='auto')
    args = parser.parse_args()

    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)

    os.makedirs(os.path.join(args.output_dir, 'rd_curves'), exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, 'metrics'), exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, 'visual_comparisons'),
                exist_ok=True)

    to_tensor = transforms.ToTensor()

    # Collect image paths
    img_files = sorted([
        f for f in os.listdir(args.dataset)
        if f.lower().endswith(('.png', '.jpg', '.jpeg'))
    ])

    if not img_files:
        print(f"No images found in {args.dataset}")
        return

    print(f"Benchmarking {len(img_files)} images from {args.dataset}")

    # Load model if weights provided
    model = None
    if args.weights:
        model = PolarVQCodec().to(device)
        ckpt = torch.load(args.weights, map_location=device,
                          weights_only=False)
        state = ckpt.get('model', ckpt)
        model.load_state_dict(state)
        print(f"Loaded weights from {args.weights}")

    all_results = []

    for img_name in img_files:
        print(f"\n--- {img_name} ---")
        img_pil = Image.open(
            os.path.join(args.dataset, img_name)).convert('RGB')
        img_tensor = to_tensor(img_pil).unsqueeze(0)

        # Baselines
        baseline_rows = evaluate_baselines(img_pil, img_tensor)
        for r in baseline_rows:
            r['image'] = img_name
        all_results.extend(baseline_rows)

        # Polar-VQ
        if model is not None:
            pvq_row, _ = evaluate_polar_vq(model, img_tensor, device)
            pvq_row['image'] = img_name
            all_results.append(pvq_row)
            print(f"  Polar-VQ: BPP={pvq_row['bpp']:.4f}  "
                  f"PSNR={pvq_row['psnr']:.2f}  "
                  f"MS-SSIM={pvq_row['msssim']:.4f}")

    # Save CSV
    csv_path = os.path.join(args.output_dir, 'metrics', 'benchmark.csv')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(
            f, fieldnames=['image', 'codec', 'quality', 'bpp', 'psnr',
                           'msssim'])
        writer.writeheader()
        writer.writerows(all_results)
    print(f"\nSaved metrics to {csv_path}")

    # Average across images for R-D curves
    avg_results = {}
    for r in all_results:
        key = (r['codec'], r['quality'])
        if key not in avg_results:
            avg_results[key] = {'bpp': [], 'psnr': [], 'msssim': []}
        avg_results[key]['bpp'].append(r['bpp'])
        avg_results[key]['psnr'].append(r['psnr'])
        avg_results[key]['msssim'].append(r['msssim'])

    averaged = []
    for (codec, quality), data in avg_results.items():
        averaged.append({
            'codec': codec, 'quality': quality,
            'bpp': np.mean(data['bpp']),
            'psnr': np.mean(data['psnr']),
            'msssim': np.mean(data['msssim']),
        })

    plot_rd_curves(averaged, os.path.join(args.output_dir, 'rd_curves'))
    print("\nBenchmark complete!")


if __name__ == '__main__':
    main()
