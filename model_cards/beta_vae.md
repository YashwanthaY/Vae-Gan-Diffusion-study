---
license: mit
tags:
  - image-generation
  - vae
  - cifar10
  - pytorch
datasets:
  - cifar10
metrics:
  - fid
  - inception-score
---

# Model Card: β-VAE (CIFAR-10)

## Model Description
A convolutional β-VAE (Variational Autoencoder) with GroupNorm + SiLU residual
blocks in both encoder and decoder, and a 128-dimensional KL-regularized
latent space. **Unconditional** — decodes directly from sampled noise, with
no class-label input of any kind.

- **Parameters:** ~16.9M
- **Latent dimension:** 128
- **Base channel width:** 128
- **Input/output resolution:** 32×32×3

## Intended Use
Baseline generative model for a three-way comparative study against
WGAN-GP and DDPM on the same dataset and evaluation protocol. Suitable for
demonstrating VAE-characteristic reconstruction behavior (stable training,
soft/blurry outputs) — not intended for production image generation, where
its FID is substantially worse than the other two models in this study.

## Training Data
CIFAR-10, 50,000 training images, 32×32×3, no class conditioning used during
training.

## Training Procedure
- 60 epochs on a single Kaggle Tesla T4 GPU
- Mixed precision (`torch.amp`)
- EMA (exponential moving average) weights checkpointed and used for
  inference (checkpoint key: `"ema"`)

## Evaluation Results
| Metric | Value |
|---|---|
| FID (lower is better) | 123.28 |
| Inception Score (higher is better) | 3.85 |

Statistical validation: tested across 5 random seeds; paired t-test vs. the
other two architectures gives p < 0.0001. (Note: with only 5 seeds, the
Wilcoxon signed-rank test is mathematically floor-limited to p ≥ 0.0625 and
cannot report significance at conventional thresholds regardless of true
effect size — reported here for transparency rather than omitted.)

## Limitations
- **Blurry outputs are expected, not a bug** — pixel-wise reconstruction
  loss inherently averages over plausible outputs, producing soft images.
  This is a well-documented property of VAEs, not specific to this
  implementation.
- Unconditional only — cannot generate a specific requested class.
- Weakest of the three models by both FID and Inception Score in this
  study.
- Trained and evaluated only at 32×32 resolution on CIFAR-10; behavior at
  other resolutions or datasets is untested.

## Ethical Considerations
Trained exclusively on CIFAR-10, a public benchmark dataset with no
personal or sensitive data. Not evaluated for bias across CIFAR-10's
10 object classes individually (see per-class FID roadmap item).
