import torch
from polar_vq.quantizer import PolarVQQuantizer, RadiusQuantizer


def test_radius_quantizer():
    rq = RadiusQuantizer()
    x = torch.randn(10, 1).abs()

    # Eval mode: should return indices
    rq.eval()
    q, r_idx = rq(x)
    assert q.shape == x.shape
    assert r_idx is not None
    assert r_idx.shape == x.shape

    # Train mode: noise proxy, but still returns indices for context model
    rq.train()
    q, r_idx = rq(x)
    assert q.shape == x.shape
    assert r_idx is not None
    assert r_idx.shape == x.shape

    # Decode round-trip (eval)
    rq.eval()
    q, r_idx = rq(x)
    decoded = rq.decode_radius(r_idx)
    assert decoded.shape == x.shape


def test_polar_vq_quantizer_shapes():
    q = PolarVQQuantizer(dim=256, codebook_size=32, num_stages=2, num_heads=4)
    x = torch.randn(2, 256, 8, 8, requires_grad=True)

    q.train()
    out, info = q(x)

    assert out.shape == x.shape, f"Expected {x.shape}, got {out.shape}"
    assert 'indices' in info
    assert info['indices'].shape == (2, 8, 8, 2, 4)
    assert 'commitment_loss' in info

    # STE: gradients should flow through (requires_grad on input simulates encoder output)
    loss = out.sum() + info['commitment_loss']
    loss.backward()
    assert x.grad is not None, "STE should pass gradients to input"


def test_polar_vq_decode_from_indices():
    q = PolarVQQuantizer(dim=256, codebook_size=32, num_stages=2, num_heads=4)
    x = torch.randn(1, 256, 8, 8)

    q.eval()
    out, info = q(x)
    r_idx = info['r_idx']
    indices = info['indices']

    # Decode from indices only
    decoded = q.decode_from_indices(r_idx, indices)
    assert decoded.shape == x.shape, f"Expected {x.shape}, got {decoded.shape}"


def test_dead_entry_restart():
    q = PolarVQQuantizer(dim=64, codebook_size=8, num_stages=2, num_heads=2)
    flat = torch.randn(100, 64)

    # Should not crash
    q.restart_dead_entries(flat)
    assert (q.usage_count == 0).all()
