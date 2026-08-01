---
license: mit
tags:
  - image-generation
  - diffusion
  - ddpm
  - cifar10
  - pytorch
  - classifier-free-guidance
datasets:
  - cifar10
metrics:
  - fid
  - inception-score
---

# Model Card: Class-Conditional DDPM (CIFAR-10)

## Model Description
A U-Net-based Denoising Diffusion Probabilistic Model (DDPM) with AdaGN-style
class conditioning and classifier-free guidance (CFG). **This is the only
class-conditional model of the three in this study** — it can be asked to
generate a specific CIFAR-10 class.

- **Parameters:** ~28.0M
- **State dict tensors:** 247
- **Attention:** self-attention blocks (`nn.Conv1d`-based) at two resolution
  levels
- **Skip connections:** non-standard — two decoder blocks (`dec.7`, `dec.9`)
  skip-connect to intermediate encoder tensors (`pre_enc2`, `h0`) rather
  than following the more common symmetric U-Net pattern
- **Output resolution:** 32×32×3
- **Null/unconditional class index:** 10 (used internally for
  classifier-free guidance)

## Intended Use
The primary model of this study, and the only one suited to
class-targeted generation. Also the model used for the project's
downstream-utility evaluation (see below) — i.e., the one candidate for
"can synthetic data substitute for real data" claims.

## Training Data
CIFAR-10, 50,000 training images, 32×32×3, with class labels used for
conditioning.

## Training Procedure
Training surfaced and fixed a significant numerical bug: the original
cosine noise schedule computed ᾱ(t) via chain-multiplication of per-step
betas, which silently underflowed to zero by t=999 — corrupting the
schedule's late timesteps without raising any error. Fixed by computing
ᾱ(t) directly from the closed-form cosine formula.

- Base training, followed by 200 additional fine-tuning epochs after the
  schedule fix
- Single Kaggle Tesla T4 GPU
- EMA weights checkpointed and used for inference (checkpoint key: `"ema"`)
- Sampling via DDIM; step count is a quality/speed trade-off (see below)

## Evaluation Results
| DDIM steps | FID | Inception Score |
|---|---|---|
| 250 | 12.77 | — |
| 500 (best) | **10.03** | **9.44** |

Pre-fix baseline (same step count, uncorrected schedule): FID 11.70 — the
corrected model beats this baseline.

Statistical validation: tested across 5 random seeds; paired t-test vs. the
other two architectures gives p < 0.0001, with 5/5 seeds agreeing on
direction. (Wilcoxon signed-rank is floor-limited to p ≥ 0.0625 at n=5 —
reported for transparency rather than omitted.)

### Downstream utility (domain-gap analysis)
A ResNet-18 classifier trained on mixtures of real and DDPM-synthetic
images, evaluated on real CIFAR-10 test data (3 seeds per mixture):

| Synthetic % in training data | Test accuracy |
|---|---|
| 0% (real only) | 58.93% ± 2.89% |
| 100% (synthetic only) | 57.10% ± 0.91% |

These are within noise of each other — t-SNE feature visualization confirms
real and corrected-synthetic images occupy fully overlapping feature space,
whereas the pre-fix model showed a clear separation and near-random (21.86%)
downstream accuracy at 100% synthetic.

## Limitations
- Slowest of the three models at inference — iterative denoising means
  generation time scales with DDIM step count (20–500 steps).
- Quality is step-count-dependent; the demo caps steps below 500 for
  responsiveness, so live-demo output is not the same quality as the
  reported best FID.
- CFG scale is a manually tuned trade-off between class fidelity and
  sample diversity; not automatically calibrated per class.
- The pre-fix schedule bug was silent (no crash, no error) — a reminder
  that generative-model correctness cannot be verified by absence of
  errors alone; metric tracking caught what code review did not.

## Ethical Considerations
Trained exclusively on CIFAR-10, a public benchmark dataset with no
personal or sensitive data. The downstream-utility result (synthetic data
statistically matching real data for classifier training) is the basis for
this project's broader claim about privacy-sensitive-domain applicability,
but that claim has only been tested on CIFAR-10 — not yet validated on an
actual privacy-sensitive dataset (e.g. medical imaging), which is a planned
extension.
