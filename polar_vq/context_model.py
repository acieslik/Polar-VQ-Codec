import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class DecoupledContextModel(nn.Module):
    """Checkerboard context model with hierarchical stage conditioning.

    Architecture (per the spec Section 3.3):
    - Spatial CNN (heavy, runs once per checkerboard pass)
    - Per-stage MLPs (lightweight, sequential across RVQ stages)
    - Pass 1 (anchors): uses broadcast learned prior
    - Pass 2 (non-anchors): spatial CNN on reconstructed anchor latents

    Hierarchical factorization:
        P(q1,q2,q3,q4) = P(q1) · P(q2|q1) · P(q3|q1,q2) · P(q4|q<4)
    """

    def __init__(self, spatial_dim=256, context_dim=128, embed_dim=64,
                 codebook_size=1024, num_stages=4, num_heads=8,
                 num_radius_levels=16):
        super().__init__()
        self.context_dim = context_dim
        self.codebook_size = codebook_size
        self.num_stages = num_stages
        self.num_heads = num_heads

        # Spatial CNN for Pass 2
        self.spatial_cnn = nn.Sequential(
            nn.Conv2d(spatial_dim, context_dim, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv2d(context_dim, context_dim, kernel_size=3, padding=1),
            nn.GELU(),
        )

        # Learned prior for Pass 1 — broadcast to any spatial size
        self.anchor_prior = nn.Parameter(torch.zeros(1, context_dim, 1, 1))

        # Per-stage MLPs: predict all heads simultaneously per stage
        self.stage_mlps = nn.ModuleList([
            nn.Sequential(
                nn.Linear(context_dim + embed_dim, context_dim),
                nn.GELU(),
                nn.Linear(context_dim, codebook_size * num_heads),
            )
            for _ in range(num_stages)
        ])

        # Per-stage symbol embeddings (shared across heads within a stage)
        self.stage_embeds = nn.ModuleList([
            nn.Embedding(codebook_size, embed_dim)
            for _ in range(num_stages)
        ])

        # Radius: simple learned prior over radius bins
        self.radius_logits = nn.Parameter(torch.zeros(num_radius_levels))

    def _checkerboard_mask(self, H, W, device):
        """Boolean mask: True at anchor positions where (i+j) % 2 == 0."""
        y = torch.arange(H, device=device)
        x = torch.arange(W, device=device)
        yy, xx = torch.meshgrid(y, x, indexing='ij')
        return ((xx + yy) % 2 == 0)

    def forward(self, quantized_latents, indices, r_idx=None):
        """Compute differentiable BPP estimate via cross-entropy.

        Uses teacher forcing during training: ground-truth indices for
        conditioning on previous stages.

        Args:
            quantized_latents: [B, C, H, W] quantized latent tensor.
            indices: [B, H, W, num_stages, num_heads] direction indices.
            r_idx: [B, H, W] radius indices (optional).

        Returns:
            bpp: scalar tensor (differentiable) — bits per pixel estimate.
        """
        B, C, H, W = quantized_latents.shape
        device = quantized_latents.device
        H_orig, W_orig = H * 8, W * 8

        cb_mask = self._checkerboard_mask(H, W, device)  # [H, W]

        # --- Spatial context ---
        # Pass 1 (anchors): broadcast learned prior
        ctx1 = self.anchor_prior.expand(B, -1, H, W)

        # Pass 2 (non-anchors): spatial CNN on anchor-masked latents
        anchor_float = cb_mask.float().view(1, 1, H, W)
        ctx2 = self.spatial_cnn(quantized_latents * anchor_float)

        # Combine: anchor positions get prior, non-anchor get spatial context
        mask_4d = cb_mask.view(1, 1, H, W).expand(B, self.context_dim, -1, -1)
        spatial_ctx = torch.where(mask_4d, ctx1, ctx2)

        # Flatten to [N, context_dim]
        flat_ctx = spatial_ctx.permute(0, 2, 3, 1).reshape(-1, self.context_dim)
        flat_idx = indices.view(-1, self.num_stages, self.num_heads)
        N = flat_ctx.size(0)

        # --- Hierarchical stage prediction ---
        embed_dim = self.stage_embeds[0].embedding_dim
        accumulated_embed = torch.zeros(N, embed_dim, device=device)

        total_ce = torch.tensor(0.0, device=device)

        for s in range(self.num_stages):
            mlp_in = torch.cat([flat_ctx, accumulated_embed], dim=-1)
            logits = self.stage_mlps[s](mlp_in)  # [N, K * nH]
            logits = logits.view(N, self.num_heads, self.codebook_size)

            # Cross-entropy per head (sum over all positions and heads)
            targets = flat_idx[:, s, :]  # [N, nH]
            for h in range(self.num_heads):
                total_ce = total_ce + F.cross_entropy(
                    logits[:, h, :], targets[:, h], reduction='sum')

            # Accumulate embeddings from all heads in this stage
            for h in range(self.num_heads):
                accumulated_embed = accumulated_embed + self.stage_embeds[s](
                    targets[:, h])

        # --- Radius rate ---
        if r_idx is not None:
            r_logits = self.radius_logits.unsqueeze(0).expand(
                r_idx.numel(), -1)
            total_ce = total_ce + F.cross_entropy(
                r_logits, r_idx.view(-1), reduction='sum')

        # --- Convert nats → BPP ---
        total_bits = total_ce / math.log(2)
        bpp = total_bits / (B * H_orig * W_orig)

        return bpp

    def get_cdf(self, spatial_ctx_flat, accumulated_embed, stage_idx):
        """Get CDF for arithmetic coding at a given stage.

        Args:
            spatial_ctx_flat: [N, context_dim]
            accumulated_embed: [N, embed_dim]
            stage_idx: which RVQ stage

        Returns:
            cdf: [N, num_heads, codebook_size + 1] cumulative probabilities.
        """
        mlp_in = torch.cat([spatial_ctx_flat, accumulated_embed], dim=-1)
        logits = self.stage_mlps[stage_idx](mlp_in)
        logits = logits.view(-1, self.num_heads, self.codebook_size)
        probs = F.softmax(logits, dim=-1)

        # Build CDF: prepend 0, cumsum
        zeros = torch.zeros_like(probs[:, :, :1])
        cdf = torch.cat([zeros, probs.cumsum(dim=-1)], dim=-1)
        # Clamp to ensure CDF ends at exactly 1.0
        cdf = cdf.clamp(max=1.0)
        return cdf
