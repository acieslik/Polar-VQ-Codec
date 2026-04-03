import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class RadiusStabilizer(nn.Module):
    """EMA mean-scaling to anchor radius distribution at ~1.0.
    
    Prevents boundary starvation where all radius values collapse into 1-2 bins.
    """

    def __init__(self, momentum=0.99):
        super().__init__()
        self.momentum = momentum
        self.register_buffer('ema_mean', torch.ones(1))
        self.gamma = nn.Parameter(torch.ones(1))

    def forward(self, radius):
        if self.training:
            batch_mean = radius.mean().detach()
            self.ema_mean.mul_(self.momentum).add_(batch_mean * (1 - self.momentum))
            scale_factor = batch_mean + 1e-6
        else:
            scale_factor = self.ema_mean + 1e-6
        return (radius / scale_factor) * self.gamma

    def inverse(self, stabilized_radius):
        """Invert stabilization to recover original radius scale."""
        return (stabilized_radius / (self.gamma + 1e-8)) * (self.ema_mean + 1e-6)


class RadiusQuantizer(nn.Module):
    """4-bit radius quantization with uniform noise proxy (training) and midpoint (eval).
    
    Follows Ballé et al. 2017: training uses additive uniform noise for smooth
    gradients; inference uses hard argmin + midpoint reconstruction.
    """

    def __init__(self, num_levels=16):
        super().__init__()
        self.num_levels = num_levels
        self.stabilizer = RadiusStabilizer()
        self.boundaries = nn.Parameter(torch.linspace(0.0, 2.0, num_levels))

    def _midpoints(self):
        padded = F.pad(self.boundaries, (0, 1),
                       value=(self.boundaries[-1] * 1.1).item())
        return (self.boundaries + padded[1:]) / 2.0

    def forward(self, radius):
        stable_radius = self.stabilizer(radius)
        log_r = torch.log1p(stable_radius)

        # Always compute hard index (needed for context model cross-entropy)
        dists = torch.abs(log_r.unsqueeze(-1) - self.boundaries)
        r_idx = torch.argmin(dists, dim=-1)

        if self.training:
            bin_width = (self.boundaries[-1] - self.boundaries[0]) / self.num_levels
            noise = torch.empty_like(log_r).uniform_(-0.5, 0.5) * bin_width
            r_quantized = log_r + noise
        else:
            dists = torch.abs(log_r.unsqueeze(-1) - self.boundaries)
            r_idx = torch.argmin(dists, dim=-1)
            r_quantized = self._midpoints()[r_idx]

        return r_quantized, r_idx

    def decode_radius(self, r_idx):
        """Decode radius index → original-scale radius value."""
        log_r = self._midpoints()[r_idx]
        stable_r = torch.expm1(log_r)
        return self.stabilizer.inverse(stable_r)


class PolarVQQuantizer(nn.Module):
    """Polar Vector Quantization with Product Quantization and Residual VQ.

    Stage 1: Hyperspherical (cosine similarity on unit sphere, per PQ group)
    Stages 2+: Cartesian (L2 distance, unconstrained codebooks)
    
    All stages use Product Quantization (8 heads of 32-D each).
    """

    def __init__(self, dim=256, codebook_size=1024, num_stages=4,
                 num_heads=8, commitment_beta=0.25):
        super().__init__()
        self.dim = dim
        self.codebook_size = codebook_size
        self.num_stages = num_stages
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.commitment_beta = commitment_beta

        self.radius_quantizer = RadiusQuantizer()

        # Stage 1: Spherical codebooks (per PQ group), orthogonal init
        self.stage1_codebooks = nn.ParameterList([
            nn.Parameter(self._init_spherical_codebook(codebook_size, self.head_dim))
            for _ in range(num_heads)
        ])

        # Stages 2+: Cartesian codebooks (per PQ group), small init for residuals
        self.cartesian_codebooks = nn.ParameterList()
        for _ in range(num_stages - 1):
            stage_cbs = nn.ParameterList([
                nn.Parameter(torch.randn(codebook_size, self.head_dim) * 0.01)
                for _ in range(num_heads)
            ])
            self.cartesian_codebooks.append(stage_cbs)

        # Usage tracking for dead entry restart
        self.register_buffer(
            'usage_count', torch.zeros(num_stages, num_heads, codebook_size))

    @staticmethod
    def _init_spherical_codebook(codebook_size, dim):
        """Approximate orthogonal initialization projected onto unit sphere."""
        rm = torch.randn(codebook_size, dim)
        if codebook_size <= dim:
            q, _ = torch.linalg.qr(rm.T)
            cb = q.T[:codebook_size]
        else:
            q, _ = torch.linalg.qr(rm[:dim].T)
            rest = F.normalize(rm[dim:], dim=-1)
            cb = torch.cat([q.T, rest], dim=0)
        return F.normalize(cb, dim=-1)

    def restart_dead_entries(self, encoder_outputs_flat):
        """Replace dead codebook entries with perturbed encoder outputs.

        Args:
            encoder_outputs_flat: [N, dim] raw encoder outputs from current batch.
        """
        heads = encoder_outputs_flat.view(-1, self.num_heads, self.head_dim)
        dead_mask = self.usage_count <= 0

        for s in range(self.num_stages):
            for h in range(self.num_heads):
                mask = dead_mask[s, h]
                num_dead = mask.sum().item()
                if num_dead > 0:
                    idx = torch.randint(0, heads.size(0), (num_dead,),
                                        device=heads.device)
                    new = heads[idx, h].clone()
                    noise = 0.01 * torch.randn_like(new)
                    if s == 0:
                        self.stage1_codebooks[h].data[mask] = F.normalize(
                            new + noise, dim=-1)
                    else:
                        self.cartesian_codebooks[s - 1][h].data[mask] = (
                            new * 0.01 + noise)
        self.usage_count.zero_()

    def forward(self, x):
        """Quantize latent tensor.

        Args:
            x: [B, C, H, W] latent tensor from encoder.

        Returns:
            quantized_ste: [B, C, H, W] quantized latent with STE gradients.
            info: dict with 'commitment_loss', 'indices', 'r_idx'.
        """
        B, C, H, W = x.shape
        x_flat = x.permute(0, 2, 3, 1).reshape(-1, C)  # [N, dim]

        # --- Polar Decomposition ---
        radius = x_flat.norm(dim=-1, keepdim=True)       # [N, 1]
        direction = x_flat / (radius + 1e-8)              # [N, dim]

        # --- Quantize Radius ---
        r_quantized, r_idx = self.radius_quantizer(radius)

        # --- Split direction into PQ heads ---
        heads = direction.view(-1, self.num_heads, self.head_dim)  # [N, nH, dH]

        all_indices = []
        q1_heads = []

        # --- Stage 1: Spherical VQ (cosine similarity + fixed PQ scaling) ---
        # Scale factor: each head of a unit direction vector has expected
        # norm 1/sqrt(num_heads). Without this, codebook entries (norm=1)
        # create a massive residual dominated by scale error.
        pq_scale = 1.0 / math.sqrt(self.num_heads)
        for i in range(self.num_heads):
            cb = F.normalize(self.stage1_codebooks[i], dim=-1)
            head_dir = F.normalize(heads[:, i], dim=-1)

            sim = torch.matmul(head_dir, cb.T)      # [N, K]
            idx = sim.argmax(dim=-1)                 # [N]

            if self.training:
                self.usage_count[0, i].scatter_add_(
                    0, idx, torch.ones_like(idx, dtype=torch.float))

            q1_heads.append(cb[idx] * pq_scale)
            all_indices.append(idx)

        q1 = torch.stack(q1_heads, dim=1)   # [N, nH, dH]
        residual = heads - q1                # strictly Euclidean

        # --- Stages 2+: Cartesian VQ (L2 distance) ---
        corrections_sum = torch.zeros_like(q1)
        for s in range(self.num_stages - 1):
            for i in range(self.num_heads):
                cb = self.cartesian_codebooks[s][i]
                res = residual[:, i]

                dists = (res.pow(2).sum(-1, keepdim=True)
                         - 2 * res @ cb.T
                         + cb.pow(2).sum(-1, keepdim=True).T)
                idx = dists.argmin(dim=-1)

                if self.training:
                    self.usage_count[s + 1, i].scatter_add_(
                        0, idx, torch.ones_like(idx, dtype=torch.float))

                correction = cb[idx]
                corrections_sum[:, i] += correction
                residual = residual.clone()
                residual[:, i] = residual[:, i] - correction
                all_indices.append(idx)

        # --- Reconstruct (normalize ONLY at end) ---
        recon_dir = (q1 + corrections_sum).view(-1, C)
        recon_dir = F.normalize(recon_dir, dim=-1)

        # Recover original-scale radius
        radius_decoded = self.radius_quantizer.stabilizer.inverse(
            torch.expm1(r_quantized))

        quantized_vectors = recon_dir * radius_decoded

        # --- Straight-Through Estimator ---
        quantized_ste = x_flat + (quantized_vectors - x_flat).detach()
        quantized_ste = quantized_ste.view(B, H, W, C).permute(0, 3, 1, 2)

        # --- Commitment loss ---
        commitment_loss = self.commitment_beta * F.mse_loss(
            x_flat, quantized_vectors.detach())

        # --- Pack indices: [N, S*nH] → [B, H, W, S, nH] ---
        stacked = torch.stack(all_indices, dim=-1)
        indices = stacked.view(B, H, W, self.num_stages, self.num_heads)

        info = {'commitment_loss': commitment_loss, 'indices': indices}
        if r_idx is not None:
            info['r_idx'] = r_idx.squeeze(-1).view(B, H, W)

        return quantized_ste, info

    def decode_from_indices(self, r_idx, indices):
        """Decode latent tensor from indices only (for decompression).

        Follows spec Section 12 DECODE pseudocode:
        - Stage 1: unit-sphere entries scaled by 1/sqrt(num_heads)
        - Stages 2+: Cartesian corrections accumulated linearly
        - normalize() ONLY at the end
        - Multiply by decoded radius

        Args:
            r_idx:   [B, H, W] radius indices.
            indices: [B, H, W, num_stages, num_heads] direction indices.

        Returns:
            latent: [B, dim, H, W] reconstructed latent tensor.
        """
        B, H, W = r_idx.shape
        N = B * H * W
        flat_idx = indices.view(N, self.num_stages, self.num_heads)

        # Decode radius
        radius = self.radius_quantizer.decode_radius(r_idx.view(N, 1))

        # Stage 1: codebook entries scaled by 1/sqrt(num_heads)
        pq_scale = 1.0 / math.sqrt(self.num_heads)
        q1_parts = []
        for i in range(self.num_heads):
            cb = F.normalize(self.stage1_codebooks[i], dim=-1)
            q1_parts.append(cb[flat_idx[:, 0, i]] * pq_scale)
        accumulated = torch.cat(q1_parts, dim=-1)  # [N, dim]

        # Stages 2+: linear Cartesian accumulation
        for s in range(self.num_stages - 1):
            corr_parts = []
            for i in range(self.num_heads):
                cb = self.cartesian_codebooks[s][i]
                corr_parts.append(cb[flat_idx[:, s + 1, i]])
            accumulated = accumulated + torch.cat(corr_parts, dim=-1)

        # Normalize at end, apply radius
        direction = F.normalize(accumulated, dim=-1)
        vectors = direction * radius

        return vectors.view(B, H, W, self.dim).permute(0, 3, 1, 2)
