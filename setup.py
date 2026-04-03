from setuptools import setup, find_packages

setup(
    name='polar-vq-codec',
    version='0.1.0',
    description='Polar-VQ Neural Image Codec',
    packages=find_packages(),
    python_requires='>=3.8',
    install_requires=[
        'torch>=2.0',
        'torchvision>=0.15',
        'pillow>=9.0',
        'numpy>=1.24',
        'matplotlib>=3.7',
        'pytorch-msssim>=1.0',
        'tqdm>=4.65',
    ],
    extras_require={
        'full': [
            'torchac>=0.9.3',
            'datasets>=2.14',
            'tensorboard>=2.14',
        ],
    },
)
