import torch
from polar_vq.codec import PolarVQCodec


def test_codec_train_forward():
    codec = PolarVQCodec(
        in_channels=3, latent_dim=128, codebook_size=32,
        num_stages=2, num_heads=4)
    x = torch.randn(2, 3, 64, 64)

    codec.train()
    rec, info = codec(x)

    assert rec.shape == x.shape
    assert 'bpp' in info
    assert info['bpp'].shape == ()
    assert info['bpp'].item() >= 0
    assert 'commitment_loss' in info
    assert info['indices'].shape == (2, 8, 8, 2, 4)


def test_codec_eval_forward():
    codec = PolarVQCodec(
        in_channels=3, latent_dim=128, codebook_size=32,
        num_stages=2, num_heads=4)
    x = torch.randn(1, 3, 64, 64)

    codec.eval()
    with torch.no_grad():
        rec, info = codec(x)

    assert rec.shape == x.shape


def test_codec_encode_decode_indices():
    codec = PolarVQCodec(
        in_channels=3, latent_dim=128, codebook_size=32,
        num_stages=2, num_heads=4)
    x = torch.randn(1, 3, 64, 64)

    codec.eval()
    r_idx, indices = codec.encode_image(x)

    assert r_idx.shape == (1, 8, 8)
    assert indices.shape == (1, 8, 8, 2, 4)

    rec = codec.decode_indices(r_idx, indices)
    assert rec.shape == x.shape


def test_pvq_header_roundtrip():
    stream_lengths = [100, 200, 300, 250, 150, 500, 400, 350, 120]
    header_bytes = PolarVQCodec.write_header(
        width=768, height=512, lambda_idx=2, num_stages=4,
        stream_lengths=stream_lengths)

    hdr = PolarVQCodec.read_header(header_bytes)
    assert hdr['width'] == 768
    assert hdr['height'] == 512
    assert hdr['lambda_idx'] == 2
    assert hdr['stages'] == 4
    assert hdr['num_streams'] == 9
    assert hdr['stream_lengths'] == stream_lengths


def test_codec_backward():
    """Verify gradients flow through the full pipeline."""
    codec = PolarVQCodec(
        in_channels=3, latent_dim=128, codebook_size=32,
        num_stages=2, num_heads=4)
    x = torch.randn(1, 3, 64, 64)

    codec.train()
    rec, info = codec(x)

    loss = torch.nn.functional.mse_loss(rec, x) + info['commitment_loss']
    loss.backward()

    # Check encoder has gradients
    for p in codec.encoder.parameters():
        assert p.grad is not None, "Encoder should have gradients"
        break


def test_codec_compress_decompress_roundtrip():
    """Verify compress → decompress produces valid output with correct indices."""
    torchac = None
    try:
        import torchac
    except ImportError:
        return  # skip if torchac not installed

    codec = PolarVQCodec(
        in_channels=3, latent_dim=128, codebook_size=32,
        num_stages=2, num_heads=4)
    x = torch.rand(1, 3, 64, 64)  # [0,1] range

    codec.eval()

    # Compress
    pvq_bytes = codec.compress(x, lambda_idx=1)
    assert isinstance(pvq_bytes, bytes)
    assert len(pvq_bytes) > 0

    # Verify header
    hdr = PolarVQCodec.read_header(pvq_bytes)
    assert hdr['width'] == 64
    assert hdr['height'] == 64
    assert hdr['lambda_idx'] == 1
    assert hdr['stages'] == 2
    assert hdr['num_streams'] == 1 + 2 * 2  # radius + 2*stages

    # Decompress
    rec = codec.decompress(pvq_bytes, device='cpu')
    assert rec.shape == x.shape
    assert rec.min() >= 0.0
    assert rec.max() <= 1.0

    # Verify decompress matches encode→decode path
    with torch.no_grad():
        r_idx, indices = codec.encode_image(x)
        rec_direct = codec.decode_indices(r_idx, indices)

    # Decompress result should match direct decode from indices
    assert torch.allclose(rec.clamp(0, 1), rec_direct.clamp(0, 1), atol=1e-5), \
        "Decompress output should match direct encode→decode"
