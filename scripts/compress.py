"""Compress a single image to .pvq format using a trained Polar-VQ model."""

import argparse
import os
import sys

import torch
from PIL import Image
from torchvision import transforms

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from polar_vq.codec import PolarVQCodec


def compress_image(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = PolarVQCodec().to(device)

    if args.weights:
        ckpt = torch.load(args.weights, map_location=device,
                          weights_only=False)
        state = ckpt.get('model', ckpt)
        model.load_state_dict(state)
        print(f"Loaded weights from {args.weights}")
    else:
        print("WARNING: No weights specified, using random model weights!")

    model.eval()

    img = Image.open(args.input).convert('RGB')
    W_orig, H_orig = img.size

    # Pad to multiples of 8
    H_pad = (8 - H_orig % 8) % 8
    W_pad = (8 - W_orig % 8) % 8
    if H_pad or W_pad:
        import torch.nn.functional as F
        x = transforms.ToTensor()(img).unsqueeze(0)
        x = F.pad(x, (0, W_pad, 0, H_pad), mode='reflect')
        print(f"Padded {H_orig}x{W_orig} → {H_orig+H_pad}x{W_orig+W_pad}")
    else:
        x = transforms.ToTensor()(img).unsqueeze(0)

    x = x.to(device)

    # Compress to .pvq bytes
    pvq_bytes = model.compress(x, lambda_idx=args.lambda_idx)

    with open(args.output, 'wb') as f:
        f.write(pvq_bytes)

    bpp = (len(pvq_bytes) * 8) / (H_orig * W_orig)
    print(f"Compressed {args.input} → {args.output}")
    print(f"  Original: {H_orig}x{W_orig}")
    print(f"  File size: {len(pvq_bytes):,} bytes")
    print(f"  BPP: {bpp:.4f}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Compress an image to .pvq format')
    parser.add_argument('input', type=str, help='Input image path')
    parser.add_argument('output', type=str, help='Output .pvq file path')
    parser.add_argument('--weights', type=str, default=None,
                        help='Trained model weights (.pth)')
    parser.add_argument('--lambda-idx', type=int, default=0,
                        help='Quality level index (0-4)')
    args = parser.parse_args()
    compress_image(args)
