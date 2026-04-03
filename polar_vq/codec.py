import struct

import torch
import torch.nn as nn

from .encoder import Encoder
from .decoder import Decoder
from .quantizer import PolarVQQuantizer
from .context_model import DecoupledContextModel


class PolarVQCodec(nn.Module):
    """Full Polar-VQ neural image codec pipeline.

    Encoder → Polar-VQ Quantizer → Context Model → Decoder
    """

    def __init__(self, in_channels=3, latent_dim=256, codebook_size=1024,
                 num_stages=4, num_heads=8):
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder = Encoder(in_channels=in_channels, latent_dim=latent_dim)
        self.quantizer = PolarVQQuantizer(
            dim=latent_dim, codebook_size=codebook_size,
            num_stages=num_stages, num_heads=num_heads)
        self.context_model = DecoupledContextModel(
            spatial_dim=latent_dim, codebook_size=codebook_size,
            num_stages=num_stages, num_heads=num_heads)
        self.decoder = Decoder(latent_dim=latent_dim, out_channels=in_channels)

    def forward(self, x):
        """Training forward pass.

        Args:
            x: [B, 3, H, W] input image normalized to [0, 1].

        Returns:
            reconstructed: [B, 3, H, W] reconstructed image.
            info: dict with 'bpp', 'commitment_loss', 'indices', 'r_idx'.
        """
        latents = self.encoder(x)
        quantized_ste, q_info = self.quantizer(latents)

        reconstructed = self.decoder(quantized_ste)

        # Estimate BPP via context model
        bpp = self.context_model(
            quantized_ste, q_info['indices'],
            r_idx=q_info.get('r_idx'))

        info = {
            'bpp': bpp,
            'commitment_loss': q_info['commitment_loss'],
            'indices': q_info['indices'],
        }
        if 'r_idx' in q_info:
            info['r_idx'] = q_info['r_idx']

        return reconstructed, info

    @torch.no_grad()
    def encode_image(self, x):
        """Encode an image to indices (inference, no bitstream yet).

        Args:
            x: [1, 3, H, W] single image tensor, H and W multiples of 8.

        Returns:
            r_idx: [1, H/8, W/8] radius indices.
            indices: [1, H/8, W/8, num_stages, num_heads] direction indices.
        """
        self.eval()
        latents = self.encoder(x)
        _, q_info = self.quantizer(latents)
        return q_info['r_idx'], q_info['indices']

    @torch.no_grad()
    def decode_indices(self, r_idx, indices):
        """Decode from indices to image (inference).

        Args:
            r_idx: [1, H/8, W/8] radius indices.
            indices: [1, H/8, W/8, num_stages, num_heads] direction indices.

        Returns:
            image: [1, 3, H, W] reconstructed image.
        """
        self.eval()
        latents = self.quantizer.decode_from_indices(r_idx, indices)
        return self.decoder(latents)

    # ------------------------------------------------------------------ #
    #  .pvq bitstream format (Section 8.6 of spec)                        #
    # ------------------------------------------------------------------ #

    @staticmethod
    def write_header(width, height, lambda_idx, num_stages, stream_lengths):
        """Write .pvq file header with per-stream byte lengths.

        Args:
            stream_lengths: list of byte lengths, order:
                [radius, anchor_stage_0, ..., anchor_stage_{S-1},
                 non_anchor_stage_0, ..., non_anchor_stage_{S-1}]
        """
        num_streams = len(stream_lengths)
        parts = [struct.pack('<4sHHBBB',
                             b'PVQ1', width, height, lambda_idx,
                             num_stages, num_streams)]
        for sl in stream_lengths:
            parts.append(struct.pack('<I', sl))
        return b''.join(parts)

    @staticmethod
    def read_header(data):
        fixed_fmt = '<4sHHBBB'
        fixed_size = struct.calcsize(fixed_fmt)
        magic, w, h, lam, stages, num_streams = struct.unpack(
            fixed_fmt, data[:fixed_size])
        if magic != b'PVQ1':
            raise ValueError("Invalid .pvq file: bad magic number")
        offset = fixed_size
        stream_lengths = []
        for _ in range(num_streams):
            sl, = struct.unpack('<I', data[offset:offset + 4])
            stream_lengths.append(sl)
            offset += 4
        return {
            'width': w, 'height': h, 'lambda_idx': lam, 'stages': stages,
            'num_streams': num_streams, 'stream_lengths': stream_lengths,
            'header_size': offset,
        }

    def _radius_cdf(self, n_positions):
        """Build CDF for radius indices from learned prior logits."""
        r_logits = self.context_model.radius_logits.unsqueeze(0).expand(
            n_positions, -1)
        r_probs = torch.softmax(r_logits, dim=-1)
        return torch.cat([
            torch.zeros_like(r_probs[:, :1]),
            r_probs.cumsum(dim=-1)
        ], dim=-1).clamp(max=1.0)

    def compress(self, x, lambda_idx=0):
        """Compress image tensor → .pvq bytes.

        Full pipeline: encode → quantize → context model CDF → arithmetic code.
        Streams are organized per RVQ stage, with anchor/non-anchor separation.

        Args:
            x: [1, 3, H, W] input image.
            lambda_idx: quality level index (0-4).

        Returns:
            pvq_bytes: bytes object containing the .pvq bitstream.
        """
        try:
            import torchac
        except ImportError:
            raise ImportError(
                "torchac is required for compression. "
                "Install with: pip install torchac")

        self.eval()
        _, C, H_img, W_img = x.shape
        device = x.device
        S = self.quantizer.num_stages
        nH = self.quantizer.num_heads

        with torch.no_grad():
            latents = self.encoder(x)
            _, q_info = self.quantizer(latents)
            r_idx = q_info['r_idx']       # [1, H, W]
            indices = q_info['indices']   # [1, H, W, S, nH]

        B, H, W = r_idx.shape

        # --- Stream 0: Radius ---
        r_cdf = self._radius_cdf(r_idx.numel()).cpu()
        radius_bytes = torchac.encode_float_cdf(
            r_cdf, r_idx.view(-1).cpu().to(torch.int16))

        # --- Direction streams (per-stage, anchor/non-anchor separate) ---
        cb_mask = self.context_model._checkerboard_mask(H, W, device)
        anchor_mask_flat = cb_mask.view(-1)
        non_anchor_mask_flat = ~anchor_mask_flat

        # Reconstruct quantized latent for spatial context
        with torch.no_grad():
            q_latent = self.quantizer.decode_from_indices(r_idx, indices)

        # Compute spatial contexts (anchor=prior, non-anchor=CNN)
        anchor_float = cb_mask.float().view(1, 1, H, W)
        ctx_pass1 = self.context_model.anchor_prior.expand(1, -1, H, W)
        ctx_pass2 = self.context_model.spatial_cnn(q_latent * anchor_float)

        mask_4d = cb_mask.view(1, 1, H, W).expand(
            1, self.context_model.context_dim, -1, -1)
        spatial_ctx = torch.where(mask_4d, ctx_pass1, ctx_pass2)
        flat_ctx = spatial_ctx.permute(0, 2, 3, 1).reshape(
            -1, self.context_model.context_dim)

        flat_indices = indices.view(-1, S, nH)

        # Split context and indices by anchor/non-anchor
        anchor_ctx = flat_ctx[anchor_mask_flat]
        non_anchor_ctx = flat_ctx[non_anchor_mask_flat]
        anchor_idx = flat_indices[anchor_mask_flat]
        non_anchor_idx = flat_indices[non_anchor_mask_flat]

        embed_dim = self.context_model.stage_embeds[0].embedding_dim
        anchor_embed = torch.zeros(
            anchor_ctx.size(0), embed_dim, device=device)
        non_anchor_embed = torch.zeros(
            non_anchor_ctx.size(0), embed_dim, device=device)

        # Encode per-stage streams: [anchor_s0, ..., anchor_s{S-1},
        #                            non_anchor_s0, ..., non_anchor_s{S-1}]
        anchor_streams = []
        for s in range(S):
            cdf = self.context_model.get_cdf(anchor_ctx, anchor_embed, s)
            cdf_flat = cdf.reshape(-1, cdf.size(-1)).cpu()
            sym_flat = anchor_idx[:, s, :].reshape(-1).cpu().to(torch.int16)
            anchor_streams.append(
                torchac.encode_float_cdf(cdf_flat, sym_flat))
            for h in range(nH):
                anchor_embed = anchor_embed + \
                    self.context_model.stage_embeds[s](anchor_idx[:, s, h])

        non_anchor_streams = []
        for s in range(S):
            cdf = self.context_model.get_cdf(
                non_anchor_ctx, non_anchor_embed, s)
            cdf_flat = cdf.reshape(-1, cdf.size(-1)).cpu()
            sym_flat = non_anchor_idx[:, s, :].reshape(
                -1).cpu().to(torch.int16)
            non_anchor_streams.append(
                torchac.encode_float_cdf(cdf_flat, sym_flat))
            for h in range(nH):
                non_anchor_embed = non_anchor_embed + \
                    self.context_model.stage_embeds[s](
                        non_anchor_idx[:, s, h])

        all_streams = [radius_bytes] + anchor_streams + non_anchor_streams
        stream_lengths = [len(s) for s in all_streams]

        header = self.write_header(
            W_img, H_img, lambda_idx, S, stream_lengths)

        return header + b''.join(all_streams)

    def decompress(self, pvq_bytes, device='cpu'):
        """Decompress .pvq bytes → image tensor.

        Two-pass decode: anchors first (with learned prior), then non-anchors
        (with spatial context from reconstructed anchors). Each pass decodes
        RVQ stages sequentially with hierarchical conditioning.

        Args:
            pvq_bytes: bytes from a .pvq file.
            device: torch device.

        Returns:
            image: [1, 3, H, W] reconstructed image tensor.
        """
        try:
            import torchac
        except ImportError:
            raise ImportError("torchac required for decompression.")

        self.eval()
        hdr = self.read_header(pvq_bytes)
        S = hdr['stages']
        nH = self.quantizer.num_heads
        W_img, H_img = hdr['width'], hdr['height']
        H, W = H_img // 8, W_img // 8
        N = H * W

        # --- Extract all byte streams ---
        offset = hdr['header_size']
        streams = []
        for sl in hdr['stream_lengths']:
            streams.append(pvq_bytes[offset:offset + sl])
            offset += sl

        # --- Stream 0: Decode radius ---
        r_cdf = self._radius_cdf(N)
        r_idx = torchac.decode_float_cdf(r_cdf, streams[0]).long()
        r_idx = r_idx.view(1, H, W).to(device)

        # --- Checkerboard masks ---
        cb_mask = self.context_model._checkerboard_mask(H, W, device)
        anchor_mask_flat = cb_mask.view(-1)
        non_anchor_mask_flat = ~anchor_mask_flat
        N_anchor = anchor_mask_flat.sum().item()
        N_non_anchor = non_anchor_mask_flat.sum().item()
        anchor_positions = anchor_mask_flat.nonzero(as_tuple=True)[0]
        non_anchor_positions = non_anchor_mask_flat.nonzero(as_tuple=True)[0]

        embed_dim = self.context_model.stage_embeds[0].embedding_dim
        indices = torch.zeros(N, S, nH, dtype=torch.long, device=device)

        # --- Pass 1: Decode anchor positions (learned prior) ---
        anchor_ctx = self.context_model.anchor_prior.expand(1, -1, H, W)
        anchor_ctx = anchor_ctx.permute(0, 2, 3, 1).reshape(
            -1, self.context_model.context_dim)
        anchor_ctx = anchor_ctx[anchor_mask_flat]

        anchor_embed = torch.zeros(N_anchor, embed_dim, device=device)

        for s in range(S):
            cdf = self.context_model.get_cdf(anchor_ctx, anchor_embed, s)
            cdf_flat = cdf.reshape(-1, cdf.size(-1))
            stream_idx = 1 + s  # anchor streams at indices 1..S
            a_sym = torchac.decode_float_cdf(cdf_flat, streams[stream_idx])
            a_sym = a_sym.long().view(N_anchor, nH).to(device)
            indices[anchor_positions, s, :] = a_sym
            for h in range(nH):
                anchor_embed = anchor_embed + \
                    self.context_model.stage_embeds[s](a_sym[:, h])

        # --- Reconstruct anchor latents for Pass 2 spatial context ---
        indices_5d = indices.view(1, H, W, S, nH)
        with torch.no_grad():
            q_latent = self.quantizer.decode_from_indices(r_idx, indices_5d)

        # --- Pass 2: Decode non-anchor positions (spatial context) ---
        anchor_float = cb_mask.float().view(1, 1, H, W)
        ctx_pass2 = self.context_model.spatial_cnn(q_latent * anchor_float)
        non_anchor_ctx = ctx_pass2.permute(0, 2, 3, 1).reshape(
            -1, self.context_model.context_dim)
        non_anchor_ctx = non_anchor_ctx[non_anchor_mask_flat]

        non_anchor_embed = torch.zeros(
            N_non_anchor, embed_dim, device=device)

        for s in range(S):
            cdf = self.context_model.get_cdf(
                non_anchor_ctx, non_anchor_embed, s)
            cdf_flat = cdf.reshape(-1, cdf.size(-1))
            stream_idx = 1 + S + s  # non-anchor streams at indices S+1..2S
            na_sym = torchac.decode_float_cdf(
                cdf_flat, streams[stream_idx])
            na_sym = na_sym.long().view(N_non_anchor, nH).to(device)
            indices[non_anchor_positions, s, :] = na_sym
            for h in range(nH):
                non_anchor_embed = non_anchor_embed + \
                    self.context_model.stage_embeds[s](na_sym[:, h])

        # --- Final decode from all indices ---
        indices_5d = indices.view(1, H, W, S, nH)
        with torch.no_grad():
            image = self.decode_indices(r_idx, indices_5d)

        return image.clamp(0, 1)
