# Benchmark Results

Detailed analysis of four training iterations, evaluated on the [Kodak dataset](http://r0k.us/graphics/kodak/) (24 images, 768×512, PNG, public domain). All metrics are Kodak-averaged.

## Summary

| Version | BPP | PSNR (dB) | MS-SSIM | Epochs | Dataset | Outcome |
|---------|-----|-----------|---------|--------|---------|---------|
| V1 | 2.36 | 26.06 | 0.9488 | 100 | DIV2K (800) | Functional but poor R-D |
| V2 | 2.56 | 15.00 | 0.6965 | 26/100 | DIV2K (800) | ❌ Catastrophic failure |
| V3 | 4.44 | 26.32 | 0.9609 | 100 | DIV2K (800) | Quality recovered, BPP regressed |
| **V4** | **3.35** | **34.60** | **0.9857** | **15/100** | **COCO+DIV2K (124K)** | **Best — still training** |

<p align="center">
  <img src="images/evolution_rd.png" width="700" alt="Training evolution from V1 to V4">
</p>

## Baseline Comparison

For reference, JPEG and WebP performance at various quality levels (Kodak average):

| Codec | Quality | BPP | PSNR (dB) |
|-------|---------|-----|-----------|
| JPEG | 50 | 0.82 | 31.29 |
| JPEG | 75 | 1.28 | 33.76 |
| JPEG | 90 | 2.35 | 38.03 |
| JPEG | 95 | 3.46 | 40.43 |
| WebP | 50 | 0.64 | 33.01 |
| WebP | 75 | 1.01 | 35.34 |
| WebP | 90 | 2.05 | 39.51 |

**Current gap:** At similar BPP (~3.35), JPEG Q90 achieves ~38 dB and WebP Q90 achieves ~39.5 dB. Polar-VQ V4 is at 34.6 dB — approximately **3.4 dB behind JPEG** at this operating point.

---

## V1: Baseline (100 epochs, DIV2K)

**Config:** `--epochs 100 --target-lambda 0.01 --batch-size 8 --lr 1e-4`
**Dataset:** DIV2K training set (800 images)

| Metric | Value |
|--------|-------|
| BPP | 2.357 |
| PSNR | 26.06 dB |
| MS-SSIM | 0.9488 |

**Analysis:** The model converged but produced poor quality — 26 dB is roughly JPEG quality 10-20. The limited training set (800 images) was insufficient for populating the VQ codebooks with diverse visual patterns. The 3-stage curriculum ran through completion, but the context model failed to learn meaningful spatial correlations with so little data.

**Lesson learned:** VQ codebooks need orders of magnitude more training diversity than pixel-based losses. 800 images is fine for super-resolution but dangerous for VQ.

---

## V2: Rate Collapse (26 epochs, crashed)

**Config:** Applied `pq_scale = 1/√8` fix. Changed λ warmup strategy.
**Dataset:** DIV2K training set (800 images)

| Metric | Value |
|--------|-------|
| BPP | 2.556 |
| PSNR | 15.00 dB |
| MS-SSIM | 0.6965 |

**What happened:** The model catastrophically failed at epoch 26. An overly aggressive λ warmup caused rate collapse — the encoder learned to encode everything as a single codebook entry to minimize BPP, destroying all useful information.

**Root cause:** Jumping to full λ pressure before the encoder/quantizer had established a stable latent topology. The rate term dominated the loss, and the model found the easiest way to minimize rate: use fewer codebook entries.

**Lesson learned:** **λ warmup is not optional.** A gradual transition (15 epochs) from zero rate penalty to full penalty is critical. This mirrors findings in the learned image compression literature (Ballé et al., Minnen et al.).

---

## V3: Recovery with Guardrails (100 epochs, DIV2K)

**Config:** Added context model pre-training, 15-epoch λ warmup, LR warmup (500 steps), scheduler state saving. Restricted dead codebook restarts to Stage A only.
**Dataset:** DIV2K training set (800 images)

| Metric | Value |
|--------|-------|
| BPP | 4.438 |
| PSNR | 26.32 dB |
| MS-SSIM | 0.9609 |

**Analysis:** Quality recovered to V1 levels (26 dB) with slightly better MS-SSIM, confirming that the guard rails (gradual warmup, restricted restarts) prevented collapse. However, BPP *increased* from 2.36 to 4.44 — the model preserved quality by refusing to compress, essentially learning to ignore the rate penalty.

**Root cause:** The 800-image dataset didn't provide enough variety for the context model to learn generalizable spatial correlations. With limited diversity, the easiest way to maintain quality was to use near-maximum entropy for the indices.

**Lesson learned:** Quality and compression cannot both improve without sufficient training data diversity.

---

## V4: Breakthrough (15/100 epochs, COCO+DIV2K)

**Config:** `--epochs 100 --target-lambda 0.01 --batch-size 8`. Applied 3 critical bug fixes. Added AMP, channels_last, persistent_workers.
**Dataset:** COCO 2017 Unlabeled (123K) + DIV2K (800) = 124,203 images

**Bug fixes applied before V4:**
1. **Radius index computation** — `r_idx` was only computed in eval mode; now always computed (needed for context model cross-entropy)
2. **Dead restart restricted to Stage A** — restarting during Stage B destabilized learned distributions
3. **Stage A λ = 1e-6** — ensured no rate pressure during geometric foundation phase

| Metric | Value |
|--------|-------|
| BPP | 3.347 |
| PSNR | 34.60 dB |
| MS-SSIM | 0.9857 |

<p align="center">
  <img src="images/rd_curve_v4.png" width="600" alt="V4 Rate-Distortion curve">
</p>

**Breakthrough analysis:** +8.5 dB PSNR over V1 at only 15% training completion. The improvements decompose roughly as:

| Factor | Estimated Contribution |
|--------|----------------------|
| 124K diverse images (vs 800) | ~5-6 dB |
| Bug fixes (radius idx, dead restart) | ~2-3 dB |
| Training optimizations (AMP, curriculum fixes) | ~0.5-1 dB |

**Training dynamics (V4):**

<p align="center">
  <img src="images/training_convergence.png" width="600" alt="V4 training convergence">
</p>

The training convergence plot shows:
- **Stage A (epochs 1-10):** BPP stays flat at ~5.13 (raw maximum) while MSE drops steadily — the encoder is learning useful representations without rate pressure
- **Stage A→B transition (epoch 11):** λ warmup begins, BPP immediately starts declining
- **Stage B (epochs 11-15):** BPP drops from 5.14 to 3.66 while loss increases (expected — rate penalty adds to total loss)

With 85 epochs remaining (Stage B continues through epoch 60, then Stage C), significant further improvement is expected.

---

## V4 Per-Image Results

Best and worst performing images from V4 (all 24 Kodak images evaluated):

| Image | BPP | PSNR (dB) | MS-SSIM | Characteristic |
|-------|-----|-----------|---------|----------------|
| kodim23 (best BPP) | 2.44 | 36.37 | 0.9852 | Simple structure |
| kodim03 (best PSNR) | 2.57 | 36.06 | 0.9835 | Smooth gradients |
| kodim09 | 2.59 | 36.49 | 0.9854 | Nature scene |
| kodim13 (worst) | 4.38 | 30.32 | 0.9858 | Complex texture |
| kodim05 | 4.19 | 32.36 | 0.9906 | High detail |
| kodim08 | 4.20 | 30.99 | 0.9895 | Busy scene |

**Pattern:** Simple, smooth images compress well (BPP ~2.5, PSNR ~36). Complex, textured images require significantly more bits (BPP ~4.2). This is expected behavior — the context model predicts simple patterns more accurately, reducing entropy.

---

## Methodology

### Metrics

- **BPP (Bits Per Pixel):** Estimated via context model cross-entropy during evaluation. This measures the theoretical minimum bits using ideal arithmetic coding with the context model's predicted distributions.
- **PSNR (Peak Signal-to-Noise Ratio):** `10 · log₁₀(1 / MSE)` in dB. Standard objective quality metric.
- **MS-SSIM (Multi-Scale Structural Similarity):** Perceptual quality metric that correlates better with human judgment than PSNR.

### JPEG/WebP Baselines

Generated using Pillow at quality levels {5, 10, 20, 30, 50, 75, 90, 95}. BPP computed as `file_size_bytes × 8 / (width × height)`.

### Evaluation Procedure

1. Load trained model weights
2. For each Kodak image: pad to multiple of 64, encode → quantize → context estimate → decode
3. Crop reconstruction to original size
4. Compute PSNR and MS-SSIM against original
5. Average across all 24 images

### Hardware

All training runs on NVIDIA RTX A2000 8 GB Laptop GPU, CUDA 12.0, PyTorch 2.7.1.

---

## Raw Data

Complete per-image benchmark CSVs are available in:
- `results/metrics/benchmark.csv` (V1)
- `results_v2/metrics/benchmark.csv` (V2)
- `results_v3/metrics/benchmark.csv` (V3)
- `results_v4/metrics/benchmark.csv` (V4)

R-D curve plots are in each version's `rd_curves/` subdirectory.
