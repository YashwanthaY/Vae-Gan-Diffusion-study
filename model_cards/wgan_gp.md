---
license: mit
tags:
  - image-generation
  - gan
  - wgan-gp
  - cifar10
  - pytorch
datasets:
  - cifar10
metrics:
  - fid
  - inception-score
---

# Model Card: WGAN-GP Generator (CIFAR-10)

## Model Description
A convolutional generator trained adversarially with a Wasserstein loss and
gradient penalty (WGAN-GP) against a critic network. **Unconditional** — no
class-label input. Uses `BatchNorm2d(track_running_stats=False)`, meaning
normalization statistics are computed fresh from each generation batch
rather than from a running average accumulated during training.

- **Parameters (generator):** ~3.56M
- **Latent dimension:** 128
- **Base channel width:** 128 (narrows to 64 in the final upsampling block)
- **Output resolution:** 32×32×3

## Intended Use
Second baseline in a three-way comparative study. Demonstrates the
GAN-characteristic quality/stability trade-off: sharper output than the VAE
baseline, at the cost of adversarial training instability during
development (see Training Procedure).

**Important inference detail:** because BatchNorm here does not use running
statistics, generation quality is noticeably better with batch sizes of at
least 8–16 samples per call; batches of 1–2 can produce degraded output
since BatchNorm has very little data to normalize against.

## Training Data
CIFAR-10, 50,000 training images, 32×32×3, no class conditioning.

## Training Procedure
This is the **v3** generator after two earlier training attempts (v1, v2)
diverged due to discriminator dominance. Stabilized with:
- Learning-rate ratio (discriminator:generator) of 1.33× (down from an
  unstable 4× in earlier attempts)
- `n_critic=3` (critic updates per generator update, down from 5)
- Gradient clipping
- 50 epochs on a single Kaggle Tesla T4 GPU
- EMA weights checkpointed and used for inference (checkpoint key:
  `"ema_G"` — note this differs from the `"ema"` key convention used by
  the other two models in this study)

## Evaluation Results
| Metric | Value |
|---|---|
| FID (lower is better) | 77.19 |
| Inception Score (higher is better) | 4.95 |

Statistical validation: tested across 5 random seeds; paired t-test vs. the
other two architectures gives p < 0.0001. (Wilcoxon signed-rank is
floor-limited to p ≥ 0.0625 at n=5 — reported for transparency.)

## Limitations
- Unconditional only — cannot generate a specific requested class.
- Occasional visual artifacts and partial mode collapse, characteristic of
  adversarial training even after stabilization.
- Generation quality is batch-size-sensitive (see Intended Use above) due
  to `track_running_stats=False`.
- Two earlier training runs (v1, v2) diverged entirely before the v3
  hyperparameter fix; this generator represents the stabilized result, not
  the first attempt.

## Ethical Considerations
Trained exclusively on CIFAR-10, a public benchmark dataset with no
personal or sensitive data.
