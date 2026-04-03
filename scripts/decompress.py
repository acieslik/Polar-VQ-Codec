"""Decompress a .pvq file back to an image using a trained Polar-VQ model."""

import argparse
import os
import sys

import torch
from PIL import Image
from torchvision import transforms

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from polar_vq.codec import PolarVQCodec


def decompress_image(args):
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

    with open(args.input, 'rb') as f:
        pvq_bytes = f.read()

    # Read header to get original dimensions
    header = PolarVQCodec.read_header(pvq_bytes)
    W_orig, H_orig = header['width'], header['height']
    print(f"Decompressing {args.input}")
    print(f"  Original size: {W_orig}x{H_orig}")

    # Decompress
    with torch.no_grad():
        image = model.decompress(pvq_bytes, device=device)

    # Crop to original size (remove padding)
    image = image[:, :, :H_orig, :W_orig]

    # Save as image
    to_pil = transforms.ToPILImage()
    img_pil = to_pil(image.squeeze(0).cpu().clamp(0, 1))
    img_pil.save(args.output)

    print(f"  Saved to: {args.output}")
    file_size = os.path.getsize(args.input)
    bpp = (file_size * 8) / (H_orig * W_orig)
    print(f"  Compressed size: {file_size:,} bytes ({bpp:.4f} BPP)")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Decompress a .pvq file to an image')
    parser.add_argument('input', type=str, help='Input .pvq file path')
    parser.add_argument('output', type=str, help='Output image path')
    parser.add_argument('--weights', type=str, default=None,
                        help='Trained model weights (.pth)')
    args = parser.parse_args()
    decompress_image(args)
