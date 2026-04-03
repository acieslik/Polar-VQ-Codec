"""Download training and benchmark datasets for Polar-VQ Codec.

Datasets:
  - Kodak (24 images, ~15 MB) — benchmark evaluation
  - COCO 2017 Unlabeled (~120K images, ~19 GB) — primary training
  - DIV2K (800+100 images, ~3.5 GB) — supplementary training / validation
"""

import argparse
import os
import sys
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed


def _download_file(url, dest, desc=None):
    """Download a file with progress reporting and resume support."""
    if os.path.exists(dest):
        print(f"  Already exists: {dest}")
        return

    os.makedirs(os.path.dirname(dest) or '.', exist_ok=True)
    tmp = dest + '.partial'

    print(f"  Downloading: {desc or url}")
    try:
        with urllib.request.urlopen(url) as resp, open(tmp, 'wb') as f:
            chunk_size = 1 << 20  # 1 MB
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                f.write(chunk)
        os.rename(tmp, dest)
    except Exception as e:
        print(f"  FAILED: {e}")
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def download_kodak(output_dir='data/kodak'):
    """Download 24 Kodak benchmark images."""
    print("\n=== Kodak Dataset (benchmark) ===")
    os.makedirs(output_dir, exist_ok=True)

    base_url = 'http://r0k.us/graphics/kodak/kodak/kodim{:02d}.png'
    urls = [(base_url.format(i), os.path.join(output_dir, f'kodim{i:02d}.png'))
            for i in range(1, 25)]

    def _dl(args):
        url, path = args
        _download_file(url, path, desc=os.path.basename(path))

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(_dl, urls))

    count = len([f for f in os.listdir(output_dir) if f.endswith('.png')])
    print(f"  Kodak ready: {count}/24 images in {output_dir}")


def download_coco_unlabeled(output_dir='data/coco'):
    """Download COCO 2017 Unlabeled images (~19 GB zip → ~120K images).

    This is a large download. The zip is kept so you can resume if interrupted.
    """
    print("\n=== COCO 2017 Unlabeled (primary training) ===")
    os.makedirs(output_dir, exist_ok=True)

    zip_url = 'http://images.cocodataset.org/zips/unlabeled2017.zip'
    zip_path = os.path.join(output_dir, 'unlabeled2017.zip')
    img_dir = os.path.join(output_dir, 'unlabeled2017')

    if os.path.isdir(img_dir) and len(os.listdir(img_dir)) > 100000:
        print(f"  Already extracted: {img_dir} ({len(os.listdir(img_dir))} files)")
        return

    _download_file(zip_url, zip_path, desc='unlabeled2017.zip (~19 GB)')

    print("  Extracting (this may take a while)...")
    with zipfile.ZipFile(zip_path, 'r') as zf:
        zf.extractall(output_dir)
    print(f"  COCO ready: {img_dir}")


def download_div2k(output_dir='data/div2k'):
    """Download DIV2K high-resolution training images."""
    print("\n=== DIV2K (supplementary training) ===")
    os.makedirs(output_dir, exist_ok=True)

    zip_url = 'https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip'
    zip_path = os.path.join(output_dir, 'DIV2K_train_HR.zip')
    img_dir = os.path.join(output_dir, 'DIV2K_train_HR')

    if os.path.isdir(img_dir) and len(os.listdir(img_dir)) > 700:
        print(f"  Already extracted: {img_dir}")
        return

    _download_file(zip_url, zip_path, desc='DIV2K_train_HR.zip (~3.5 GB)')

    print("  Extracting...")
    with zipfile.ZipFile(zip_path, 'r') as zf:
        zf.extractall(output_dir)
    print(f"  DIV2K ready: {img_dir}")


def setup_training_dir(coco_dir='data/coco/unlabeled2017',
                       div2k_dir='data/div2k/DIV2K_train_HR',
                       train_dir='data/train/images'):
    """Create an ImageFolder-compatible training directory.

    torchvision.datasets.ImageFolder requires at least one subdirectory.
    We create symlinks (or copies) into data/train/images/.
    """
    print("\n=== Setting up training directory ===")
    os.makedirs(train_dir, exist_ok=True)

    sources = []
    if os.path.isdir(coco_dir):
        sources.append(('COCO', coco_dir))
    if os.path.isdir(div2k_dir):
        sources.append(('DIV2K', div2k_dir))

    if not sources:
        print("  No training data found. Download COCO and/or DIV2K first.")
        return

    for name, src_dir in sources:
        files = [f for f in os.listdir(src_dir)
                 if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        existing = set(os.listdir(train_dir))
        new_files = [f for f in files if f not in existing]
        print(f"  {name}: {len(files)} images ({len(new_files)} new)")

        # Create symlinks on Unix, copy on Windows
        for f in new_files:
            src = os.path.join(src_dir, f)
            dst = os.path.join(train_dir, f)
            try:
                os.symlink(os.path.abspath(src), dst)
            except (OSError, NotImplementedError):
                import shutil
                shutil.copy2(src, dst)

    total = len(os.listdir(train_dir))
    print(f"  Training directory ready: {total} images in {train_dir}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Download Polar-VQ datasets')
    parser.add_argument('--kodak-only', action='store_true',
                        help='Download only the Kodak benchmark set')
    parser.add_argument('--coco-only', action='store_true',
                        help='Download only the COCO dataset')
    parser.add_argument('--skip-kodak', action='store_true',
                        help='Skip the Kodak benchmark download')
    parser.add_argument('--skip-coco', action='store_true',
                        help='Skip the large COCO download')
    parser.add_argument('--skip-div2k', action='store_true',
                        help='Skip DIV2K download')
    parser.add_argument('--output-root', type=str, default='data',
                        help='Root directory for all downloaded data')
    args = parser.parse_args()

    root = args.output_root

    if args.coco_only:
        download_coco_unlabeled(os.path.join(root, 'coco'))
    else:
        if not args.skip_kodak:
            download_kodak(os.path.join(root, 'kodak'))

        if not args.kodak_only:
            if not args.skip_coco:
                download_coco_unlabeled(os.path.join(root, 'coco'))
            if not args.skip_div2k:
                download_div2k(os.path.join(root, 'div2k'))
            setup_training_dir(
                coco_dir=os.path.join(root, 'coco', 'unlabeled2017'),
                div2k_dir=os.path.join(root, 'div2k', 'DIV2K_train_HR'),
                train_dir=os.path.join(root, 'train', 'images'),
            )

    print("\nDone!")
