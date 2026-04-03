# Roadmap

Where Polar-VQ Codec goes from here — both completing the image codec and exploring higher-impact applications of the core quantization technique.

## 1. Completing the Image Codec

### 1.1 Finish V4 Training

V4 is at epoch 15 of 100. Remaining stages:

- **Stage B (epochs 15–60):** BPP should continue declining. At the current trajectory (5.13 → 3.35 over 5 epochs), we may reach ~1.5–2.0 BPP by epoch 60.
- **Stage C (epochs 60–100):** Switch to MS-SSIM+L1 loss for perceptual fine-tuning. This typically improves visual quality by 0.5–1.0 dB PSNR equivalent at the same BPP.

### 1.2 Multi-λ Training Sweep

Currently, we train at a single λ = 0.01. A full rate-distortion *curve* requires training separate models at different λ values:

| λ | Expected Operating Point |
|---|---|
| 0.001 | High quality, ~1.5 BPP |
| 0.005 | Balanced, ~0.8 BPP |
| 0.01 | Default (current) |
| 0.05 | Aggressive compression, ~0.3 BPP |
| 0.1 | Extreme compression, ~0.1 BPP |

Each training run takes ~4 days on a single GPU. A full sweep requires ~2-3 weeks of compute.

### 1.3 Architecture Improvements

The current CNN is deliberately minimal. Established improvements from the literature that would close the gap with JPEG:

| Improvement | Expected Gain | Complexity | Reference |
|---|---|---|---|
| **Hyperprior network** | 1-2 dB | Medium | Ballé et al., 2018 |
| **Attention modules** | 0.5-1 dB | Medium | Cheng et al., 2020 |
| **Deeper encoder/decoder** | 0.5-1 dB | Low | - |
| **Channel-wise context** | 0.5 dB | Medium | Minnen et al., 2020 |
| **GAN/perceptual loss** | Visual quality | High | Mentzer et al., 2020 |

A hyperprior network would have the largest single impact — it provides a side-channel that helps the context model predict index distributions more accurately, directly reducing BPP.

### 1.4 Inference Optimization

| Optimization | Target | Notes |
|---|---|---|
| ONNX export | CPU decode | Remove PyTorch dependency for decoding |
| INT8 quantization | 2-4× faster decode | Post-training quantization of decoder |
| TorchScript | Production deployment | JIT compilation for faster inference |
| Tiled decode | Arbitrary resolution | Process large images in overlapping tiles |

---

## 2. Transfer Applications

The Polar-VQ approach (polar decomposition → PQ → hybrid RVQ) is a general-purpose vector compression technique. The image codec demonstrates it works; these applications may be where the real value lies.

### 2.1 LLM Weight Compression

**Problem:** Large language models have billions of parameters. A 70B model requires ~140 GB at FP16, making edge deployment expensive.

**Current landscape:** GPTQ, AWQ, and bitsandbytes use *scalar* quantization — they quantize individual weights independently. This discards the *directional* relationships between weights in the same layer.

**Polar-VQ opportunity:** Transformer weight matrices are fundamentally collections of high-dimensional vectors (one per neuron). Polar-VQ would:

1. Decompose each weight vector into radius (neuron sensitivity) + direction (neuron selectivity)
2. Quantize direction via PQ + RVQ on the hypersphere
3. Preserve cosine similarity between weight vectors — critical for attention computations

**Why it could work better:** Cosine similarity between weight vectors determines which inputs a layer responds to. Scalar quantization perturbs this randomly. Polar-VQ explicitly optimizes for angular preservation.

**Fit with current code:** The `PolarVQQuantizer` module can be directly applied to weight matrices by treating each row as a latent vector. No encoder/decoder needed — the quantizer operates standalone.

### 2.2 Vector Database Compression

**Problem:** Vector databases (Pinecone, Weaviate, Milvus) store billions of embeddings. Each 768-D embedding at FP32 consumes ~3 KB. At billion scale: ~3 TB.

**Current landscape:** Product Quantization (PQ via FAISS) is the standard. It compresses embeddings by splitting dimensions and quantizing each sub-group independently — but it doesn't account for the spherical geometry of normalized embeddings.

**Polar-VQ opportunity:** Most embedding similarity searches use *cosine similarity*, which is purely angular. Polar-VQ directly optimizes for angular preservation by quantizing on the unit hypersphere. This should produce higher recall at the same compression ratio.

**Expected advantage:**
- Same compression ratio as PQ (e.g., 64×)
- Higher recall@k because angular distortion is explicitly minimized
- Radius quantization provides a secondary ranking signal

### 2.3 Multispectral / Satellite Imagery

**Problem:** Satellite images have 13+ spectral channels (vs RGB's 3), and each pixel is already a high-dimensional vector. Traditional codecs designed for 3-channel images are suboptimal.

**Polar-VQ advantage:** The PQ head structure and high-dimensional codebook design are built for 256-D vectors. Satellite spectra (13-200 channels) map naturally to this framework — no architectural changes needed, just adjust `in_channels` and potentially `latent_dim`.

**Market context:** Current satellite compression relies on JPEG2000 (from 2000). The geospatial industry would benefit from a modern learned codec, and Google/Meta are not actively pursuing this niche.

### 2.4 Medical Imaging (Pathology)

**Problem:** A single digital pathology slide is 2-5 GB. Hospitals generate millions of slides annually.

**Polar-VQ advantage:** Pathology images have extreme local redundancy (large regions of similar tissue) while requiring lossless preservation of diagnostically relevant features. The polar decomposition naturally separates "tissue intensity" (radius) from "tissue type" (direction), which aligns with pathological analysis.

**Market context:** FDA-regulated, creating a natural moat once certified. Current standard (JPEG2000) has seen minimal innovation in 20+ years.

---

## 3. Research Directions

### 3.1 Learned Radius Distributions

The current 16-level uniform quantizer is simple but may not match the true radius distribution. A learned, non-uniform quantizer (similar to μ-law or A-law in audio) could reduce radius quantization error by 20-30%.

### 3.2 Conditional Codebook Selection

Instead of using the same codebook for all spatial positions, condition the codebook on spatial location or image content. For example, edge regions could use a different codebook than smooth regions, improving per-region quantization accuracy.

### 3.3 Asymmetric Encode/Decode

The encoder can be arbitrarily complex (amortized over training) while the decoder must be fast (runs at inference). Asymmetric designs with a heavy encoder and lightweight decoder could improve the quality-speed trade-off.

### 3.4 Joint Radius-Direction Quantization

The current pipeline quantizes radius and direction independently. A joint model that considers their interaction could capture correlations (e.g., high-radius regions may have more predictable directions).

---

## 4. Practical Next Steps

For someone wanting to build on this project:

1. **Quickest impact:** Finish V4 training (85 epochs remaining) and run the full 100-epoch benchmark. This requires only compute, no code changes.

2. **Moderate effort:** Add a hyperprior network to the context model. This is a well-documented technique (see CompressAI's implementation) that typically provides 1-2 dB improvement.

3. **High effort, high reward:** Apply `PolarVQQuantizer` to LLM weight compression. Fork the quantizer module, remove the image-specific encoder/decoder, and benchmark on LLaMA-7B against GPTQ at 4-bit. This could be a standalone paper.

4. **Production path:** Export the decoder to ONNX, benchmark decode speed on CPU, and compare against WebP. If decode is <100ms per image, the codec becomes practical for server-side deployment.
