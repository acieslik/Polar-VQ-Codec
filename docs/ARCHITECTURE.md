# Architecture

Technical deep-dive into the Polar-VQ Codec design.

## Overview

```
Input Image [B, 3, H, W]
      │
      ▼
┌─────────────┐
│   Encoder   │  CNN: 3→128→192→256 channels, 8× spatial downsample
│   (GELU)    │  Output: [B, 256, H/8, W/8]
└──────┬──────┘
       │
       ▼
┌──────────────────────────────────┐
│         Polar-VQ Quantizer       │
│                                  │
│  1. Polar Decomposition          │
│     v → (radius r, direction d)  │
│                                  │
│  2. Radius Quantization          │
│     r → 4-bit (16 levels)        │
│                                  │
│  3. Product Quantization         │
│     d ∈ ℝ²⁵⁶ → 8 heads × ℝ³²   │
│                                  │
│  4. Residual VQ (4 stages)       │
│     Stage 1: cosine similarity   │
│     Stages 2-4: L2 distance      │
│                                  │
│  Output: quantized latent +      │
│          codebook indices         │
└──────────────┬───────────────────┘
               │
       ┌───────┴───────┐
       ▼               ▼
┌─────────────┐ ┌──────────────┐
│   Decoder   │ │Context Model │
│  (TranspCNN)│ │(Checkerboard)│
│  + Sigmoid  │ │              │
└──────┬──────┘ └──────┬───────┘
       │               │
       ▼               ▼
  Reconstructed    BPP estimate
  Image [B,3,H,W]  (for R-D loss)
```

## 1. Encoder

A straightforward CNN that maps RGB images to a dense latent representation.

```python
Conv2d(3, 128, 5×5, stride=2) + GELU   # 256×256 → 128×128
Conv2d(128, 192, 5×5, stride=2) + GELU  # 128×128 → 64×64
Conv2d(192, 256, 5×5, stride=2) + GELU  # 64×64  → 32×32
Conv2d(256, 256, 3×3, stride=1) + GELU  # 32×32  → 32×32 (refinement)
```

**Design rationale:** 8× downsampling produces a 32×32 latent grid for a 256×256 input. This gives 1024 spatial positions — enough for meaningful spatial context modeling while keeping the latent compact. 16× would be too coarse (poor detail preservation); 4× would be too expensive (memory and compute).

The 4th layer is a resolution-preserving refinement convolution. Without it, the encoder's final representation would be directly "attached" to the aggressive stride-2 operation, limiting its ability to refine features at the target resolution.

## 2. Polar-VQ Quantizer

The core contribution. Every latent vector undergoes a polar decomposition before quantization.

### 2.1 Polar Decomposition

```
v ∈ ℝ²⁵⁶  →  r = ‖v‖ ∈ ℝ⁺,  d = v/‖v‖ ∈ S²⁵⁵
```

**Why polar?** In high-dimensional spaces, the *direction* of a vector encodes semantic content (what texture, what edge, what color pattern), while the *magnitude* encodes activation strength (how confident the encoder is). These two components have fundamentally different statistics:

- **Radius** is low-dimensional (scalar), varies smoothly across spatial positions, and has a well-behaved distribution → efficient scalar quantization
- **Direction** is high-dimensional, captures the actual information content, and lives on a manifold (the unit hypersphere) → requires structured VQ

### 2.2 Radius Quantization

The radius undergoes a three-step process:

1. **EMA Stabilization:** A running mean anchors the radius distribution at ~1.0, preventing all values from collapsing into 1-2 quantization bins during early training.

2. **Log-space mapping:** `log1p(stabilized_radius)` — compresses the dynamic range, matching the Weber-Fechner law (perceptual differences scale logarithmically).

3. **Quantization:**
   - *Training:* Additive uniform noise (Ballé et al. 2017) as a differentiable proxy
   - *Inference:* Hard `argmin` to nearest of 16 learned boundaries + midpoint reconstruction

```python
# Simplified radius quantization
stable_r = radius / ema_mean * gamma      # stabilize
log_r = torch.log1p(stable_r)             # compress range
noise = uniform(-0.5, 0.5) * bin_width    # differentiable proxy
r_quantized = log_r + noise               # training
```

### 2.3 Product Quantization (PQ)

A 256-D unit vector on the hypersphere cannot be meaningfully quantized with a 1024-entry codebook — the expected angular separation between random 256-D unit vectors is ~90°, so most codebook entries would be equidistant from any query.

**Solution:** Split the 256-D direction into **8 sub-vectors of 32 dimensions** each:

```
d ∈ ℝ²⁵⁶ = [d₁ ∈ ℝ³² | d₂ ∈ ℝ³² | ... | d₈ ∈ ℝ³²]
```

Each head is quantized independently with its own codebook of 1024 entries. In 32-D, the codebook provides meaningful angular coverage.

**Critical scaling detail:** When a 256-D unit vector is split into 8 groups, each group is *not* a unit vector. Their squared norms sum to 1, so each has expected norm `1/√8 ≈ 0.354`. Without compensating, Stage 1 codebook entries (which are unit vectors) would introduce a massive scale error that RVQ stages 2-4 would waste capacity correcting.

```python
pq_scale = 1.0 / math.sqrt(num_heads)  # ≈ 0.354
quantized_head = codebook[nearest_idx] * pq_scale
```

### 2.4 Residual VQ (Hybrid Spherical + Cartesian)

After Stage 1 quantizes the direction on the unit sphere, the residual `d - q₁` is a chord *through the interior* of the sphere — it is not a unit vector. Applying cosine similarity to this interior chord would produce geometrically distorted results.

**Solution:** Stage 1 uses spherical geometry; Stages 2-4 use Cartesian (L2) distance.

```
Stage 1 (Spherical):
  For each PQ head: normalize → cosine sim → nearest codebook entry → scale by pq_scale
  q₁ = concat(scaled entries across 8 heads)

Stage 2 (Cartesian):
  residual₁ = direction - q₁
  For each head: L2 distance to cartesian codebook → nearest entry
  c₂ = concat(entries)

Stage 3: residual₂ = residual₁ - c₂ → quantize with L2 → c₃
Stage 4: residual₃ = residual₂ - c₃ → quantize with L2 → c₄

Final reconstruction = normalize(q₁ + c₂ + c₃ + c₄) × quantized_radius
```

**Key constraint:** Residuals are computed via strict subtraction — no intermediate normalization. The reconstruction is normalized *only at the end*. Intermediate re-normalization would bend the target for subsequent stages, breaking the linear error correction chain.

### 2.5 Straight-Through Estimator (STE)

All discrete operations (argmax for codebook lookup, argmin for radius quantization) use the STE for gradient propagation:

```python
quantized_ste = continuous + (quantized - continuous).detach()
```

Forward pass: uses discrete quantized values (correct inference).
Backward pass: gradients flow through as if no quantization happened.

### 2.6 Bit Budget

| Component | Bits per vector | Bits per latent position |
|-----------|-----------------|--------------------------|
| Radius | 4 | 4 |
| RVQ Stage 1 | 8 heads × 10 bits | 80 |
| RVQ Stage 2 | 8 heads × 10 bits | 80 |
| RVQ Stage 3 | 8 heads × 10 bits | 80 |
| RVQ Stage 4 | 8 heads × 10 bits | 80 |
| **Total raw** | | **324 bits** |

For a 256×256 image with 32×32 latent grid: 
`1024 positions × 324 bits = 331,776 bits → 5.06 BPP` (raw, before entropy coding)

The context model's job is to reduce this to the target range (0.1–1.0 BPP) by exploiting:
- Spatial correlations between neighboring positions
- Inter-stage correlations (Stage 2 is heavily conditioned on Stage 1)
- Non-uniform codebook usage distributions

## 3. Context Model

Estimates the probability distribution of each quantization index for entropy coding. Better probability estimates → fewer bits.

### 3.1 Checkerboard Design

```
Pass 1 (anchors):        Pass 2 (non-anchors):
■ □ ■ □ ■ □              □ ■ □ ■ □ ■
□ ■ □ ■ □ ■              ■ □ ■ □ ■ □
■ □ ■ □ ■ □              □ ■ □ ■ □ ■
```

- **Pass 1 (anchors):** Decoded using only a learned prior (no spatial context). This is a broadcast parameter — same prior for every spatial position.
- **Pass 2 (non-anchors):** Decoded conditioned on all reconstructed anchor positions via a 5×5 masked convolution.

This allows 50% of positions to be decoded in parallel per pass (2 passes total), versus fully autoregressive decoding (1024 sequential steps).

### 3.2 Hierarchical Stage Conditioning

The 4 RVQ stage indices per position are not independent. The context model factorizes their joint probability:

$$P(q_1, q_2, q_3, q_4) = P(q_1) \cdot P(q_2 | q_1) \cdot P(q_3 | q_1, q_2) \cdot P(q_4 | q_{<4})$$

**Implementation:** The heavy spatial CNN runs once per checkerboard pass to produce a context vector. Then a lightweight MLP runs 4 times sequentially (one per RVQ stage), consuming the embedded indices from previous stages as additional input.

This decouples the expensive spatial computation (2 CNN passes total) from the cheap sequential stage prediction (4 MLP calls per pass).

### 3.3 Rate Estimation

During training, the context model's output (logits over 1024 codebook entries) is compared against the actual selected indices via cross-entropy loss:

```python
rate = -log₂ P(actual_index | context)  # bits per index
bpp = total_bits / num_pixels
```

This is a differentiable surrogate for the true arithmetic coding bitrate.

## 4. Decoder

Symmetric to the encoder, but uses transposed convolutions for upsampling:

```python
Conv2d(256, 256, 3×3, stride=1) + GELU       # 32×32 refinement
ConvTranspose2d(256, 192, 5×5, stride=2) + GELU  # 32→64
ConvTranspose2d(192, 128, 5×5, stride=2) + GELU  # 64→128
ConvTranspose2d(128, 3, 5×5, stride=2) + Sigmoid  # 128→256
```

**Sigmoid final layer** (not clamp): Naturally constrains output to (0, 1) with smooth gradients everywhere. `torch.clamp()` would kill gradients for out-of-bounds pixels, creating dead zones in the optimization landscape. Sigmoid also ensures valid input for MS-SSIM computation during Stage C.

## 5. Training Curriculum

VQ-based neural codecs are notoriously difficult to train. Applying rate pressure too early causes codebook collapse; too late wastes training budget. The three-stage curriculum addresses this:

### Stage A: Geometric Foundation (epochs 0–10)

- **Loss:** MSE only, λ ≈ 0 (no rate penalty)
- **BPP gradients:** Detached from encoder (no rate pressure on latent space)
- **Context model:** Active but predicting on detached latents
- **Dead restart:** Aggressive monitoring, restart unused codebook entries every 100 steps
- **Goal:** Populate codebooks, establish stable encoder/decoder mapping

### Stage B: Rate-Distortion Optimization (epochs 10–60)

- **Loss:** λ·BPP + MSE, with λ warming up linearly over 15 epochs from 0 → target
- **BPP gradients:** Flow through to encoder (encoder learns to be compressible)
- **Dead restart:** Disabled (would destabilize distributions)
- **Goal:** Compress the representation while maintaining reconstruction quality

### Stage C: Perceptual Fine-tuning (epochs 60–100)

- **Loss:** λ/20 · BPP + [0.84·(1 - MS-SSIM) + 0.16·L1]
- **λ rescaling:** MS-SSIM values are numerically much smaller than MSE, requiring λ division
- **Goal:** Optimize for human perception rather than pixel-level accuracy

## 6. Bitstream Format (.pvq)

The `.pvq` compressed file format uses separate arithmetic-coded streams with lengths recorded in the header.

**Header (22 bytes):**

| Offset | Size | Field | Description |
|--------|------|-------|-------------|
| 0x00 | 4 | Magic | `"PVQ1"` |
| 0x04 | 2 | Width | Original image width |
| 0x06 | 2 | Height | Original image height |
| 0x08 | 1 | Lambda Index | Quality level (0–4) |
| 0x09 | 1 | RVQ Stages | Number of stages |
| 0x0A | 4 | Radius Bytes | Length of radius stream |
| 0x0E | 4 | Anchor Bytes | Length of Pass 1 stream |
| 0x12 | 4 | Non-Anchor Bytes | Length of Pass 2 stream |

**Payload:** Three arithmetic-coded streams (radius indices, anchor RVQ indices, non-anchor RVQ indices).

## 7. Performance Optimizations

The training pipeline includes several optimizations validated during V4 development:

| Optimization | Impact | Notes |
|---|---|---|
| **AMP** (mixed precision) | ~1.5× speedup | GradScaler + autocast for FP16 forward/backward |
| **channels_last** memory format | ~10-15% speedup | NHWC layout is faster for Conv2d on modern GPUs |
| **persistent_workers** | Saves epoch startup | Workers stay alive between epochs |
| **Reduced GPU-CPU sync** | Fewer stalls | tqdm updates every 20 steps, accumulators on GPU |
| **cudnn.benchmark + TF32** | ~5% speedup | Auto-tuned convolution kernels |
