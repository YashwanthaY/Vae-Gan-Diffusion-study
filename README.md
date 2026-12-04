<h1 align="center">A Detailed Parametric Study on VAE, GAN and Diffusion Models for Synthetic Data Generation</h1>

<p align="center">
  <strong>A matched-protocol benchmark of β-VAE, WGAN-GP, and class-conditional DDPM on CIFAR-10 — measuring image fidelity, mode coverage, sampling cost, parameter sensitivity, and downstream classifier utility.</strong>
</p>

<p align="center">
  <a href="#hardware-and-software"><img src="https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.11 | 3.12" /></a>
  <a href="#hardware-and-software"><img src="https://img.shields.io/badge/PyTorch-2.10.0%2Bcu128-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch 2.10.0+cu128" /></a>
  <a href="#hardware-and-software"><img src="https://img.shields.io/badge/Kaggle-Tesla%20T4%20(15.6%20GB)-20BEFF?style=flat-square&logo=kaggle&logoColor=white" alt="Kaggle Tesla T4 (15.6 GB)" /></a>
  <a href="https://huggingface.co/Yashwantha123/vae-gan-diffusion-study"><img src="https://img.shields.io/badge/Hugging%20Face-Model%20Weights-FFD21E?style=flat-square&logo=huggingface&logoColor=black" alt="Hugging Face Model Weights" /></a>
  <a href="https://huggingface.co/spaces/Yashwantha123/vae-gan-diffusion-demo"><img src="https://img.shields.io/badge/Hugging%20Face-Live%20Demo-FFD21E?style=flat-square&logo=huggingface&logoColor=black" alt="Hugging Face Live Demo" /></a>
  <a href="https://vae-gan-diffusion-showcase.vercel.app/"><img src="https://img.shields.io/badge/Vercel-Interactive%20Showcase-000000?style=flat-square&logo=vercel&logoColor=white" alt="Vercel Interactive Showcase" /></a>
</p>
<!-- TODO: add LICENSE badge once a LICENSE file is committed to the repository root -->

<p align="center">
  <img src="docs/images/shot_overview.png" alt="Overview screen of the interactive generative model showcase website showing the three 3D model cards and headline benchmark summary" width="850" />
</p>

<p align="center">
  <a href="https://vae-gan-diffusion-showcase.vercel.app/">Website</a> ·
  <a href="https://huggingface.co/spaces/Yashwantha123/vae-gan-diffusion-demo">Demo</a> ·
  <a href="https://huggingface.co/Yashwantha123/vae-gan-diffusion-study">Weights</a> ·
  <a href="#project-report">Report</a> ·
  <a href="#citation">Cite</a>
</p>

---

## TL;DR

- **Best sample fidelity and coverage:** Class-conditional **DDPM** (100 DDIM steps) reaches **FID 11.2** (`11.161`), **Precision 0.796**, and **Recall 0.672**, beating **β-VAE** (`112.37 ± 0.48`) and **WGAN-GP** (`242.47 ± 0.35`) under one matched CIFAR-10 (`32×32`, 5,000-sample) protocol.
- **FID alone hides mode collapse:** **WGAN-GP** scores `Recall = 0.000`, showing complete collapse onto a narrow subset of modes that scalar FID alone does not diagnose.
- **Parameter sensitivity vs run noise:** Across a 21-model β-VAE sweep (7 settings × 3 training seeds), sampling noise is `≈ 0.5` FID, training noise is `≈ 1.4` FID, the β design effect reaches up to `58` FID, and the least significant FID difference at 3 seeds is `≈ 2.8` (smaller gaps cannot be resolved).
- **Downstream ResNet-18 utility:** Adding 500 synthetic images per class in a low-data regime (500 real images per class) raises CIFAR-10 test accuracy from **76.76%** to **81.14%** (**+4.38** percentage points, `p = 0.030`); on the full real training set the `+0.54`-point change is not statistically significant (`p = 0.13`).
- **Compute trade-off:** DDPM requires **524 ms** per image (`1.95 GB` peak GPU memory) on a Tesla T4 — roughly **1,300×** the sampling time of β-VAE (`0.41 ms` per image; WGAN-GP is `0.80 ms` per image).

<details>
<summary><strong>Table of Contents</strong> (click to expand)</summary>

1. [Results at a Glance](#results-at-a-glance)
2. [Samples](#samples)
3. [Why This Study / Research Questions](#why-this-study--research-questions)
4. [Key Findings](#key-findings)
5. [Models and Architectures](#models-and-architectures)
6. [Methodology](#methodology)
7. [Detailed Results](#detailed-results)
8. [Showcase Website and Live Demo](#showcase-website-and-live-demo)
9. [Quickstart](#quickstart)
10. [Reproducibility](#reproducibility)
11. [Repository Structure](#repository-structure)
12. [Limitations and Honest Notes](#limitations-and-honest-notes)
13. [Roadmap](#roadmap)
14. [Project Report](#project-report)
15. [Citation](#citation)
16. [Acknowledgements](#acknowledgements)
17. [License](#license)

</details>

---

## Results at a Glance

Matched evaluation on **CIFAR-10 (`32×32`)**, **5,000 generated images per model** against the same reference set using `2048`-dimensional Inception features (`pytorch-fid` / `torch-fidelity`):

| Model | FID ↓ | Precision ↑ | Recall ↑ | Cost per image (T4) |
| :--- | :---: | :---: | :---: | :---: |
| β-VAE | 112.37 ± 0.48 | 0.526 | 0.096 | **0.41 ms** |
| WGAN-GP | 242.47 ± 0.35 | 0.356 | 0.000 | 0.80 ms |
| **DDPM (100 DDIM steps)** | **11.2** (`11.161`) | **0.796** | **0.672** | 524 ms |

<p align="center">
  <img src="docs/images/fig_4_1_main.png" alt="Bar and summary comparison of beta-VAE, WGAN-GP, and DDPM across FID, precision, recall, and sampling latency on CIFAR-10" width="850" />
  <br />
  <em>Matched comparison of β-VAE, WGAN-GP, and DDPM on CIFAR-10 (5,000 samples per model).</em>
</p>

**How to read this table:**

- **FID ↓ (lower is better)** measures distance between real and generated feature distributions in Inception space, combining visual quality and diversity into one number.
- **Precision ↑ and Recall ↑ (higher is better)** separate realism from variety: **Precision** measures whether generated samples look real, while **Recall** measures whether the generator covers the diversity of the real dataset (`0.000` indicates mode collapse).
- **Cost per image** captures inference speed on an NVIDIA Tesla T4 (`524 ms` at `1.95 GB` peak memory for DDPM vs `0.41 ms` for β-VAE, a ~`1,300×` gap).

---

## Samples

Generated `2×4` CIFAR-10 (`32×32`) sample grids from the study's pre-generated sample cache:

| β-VAE (unconditional, seed 0) | WGAN-GP (unconditional, seed 0) | DDPM (`dog` class, 100 DDIM steps, seed 0) |
| :---: | :---: | :---: |
| <img src="docs/images/sample_vae_seed0.png" alt="8 unconditional CIFAR-10 samples generated by beta-VAE showing soft blurred textures" width="260" /> | <img src="docs/images/sample_wgan_seed0.png" alt="8 unconditional CIFAR-10 samples generated by WGAN-GP showing collapsed repeated modes" width="260" /> | <img src="docs/images/sample_ddpm_dog_seed0.png" alt="8 class-conditional dog CIFAR-10 samples generated by DDPM with 100 DDIM steps" width="260" /> |

---

## Why This Study / Research Questions

Many small-scale generative modelling comparisons report only a single-run FID score and a grid of hand-picked images. That leaves four practical questions unanswered for researchers deciding whether synthetic images are reliable:

1. **Matched comparison:** Under one fixed dataset (`CIFAR-10`), reference set, and sample size (`5,000`), how do β-VAE, WGAN-GP, and class-conditional DDPM trade off fidelity, diversity, and inference cost?
2. **Failure observability:** When adversarial training collapses to a few modes, which evaluation metrics detect the failure clearly rather than masking it behind one aggregate score?
3. **Signal vs noise:** How large must an FID difference be across random training and sampling seeds to represent a real hyperparameter effect (such as changing `β` in a β-VAE) rather than run-to-run variance?
4. **Downstream usefulness:** When DDPM-generated images are used to train a **ResNet-18** classifier on real CIFAR-10 test data, do they measurably improve accuracy in low-data vs full-data regimes?

<p align="center">
  <img src="docs/images/fig_1_2_model_taxonomy.png" alt="Taxonomy diagram contrasting the three generative model families: beta-VAE, WGAN-GP, and DDPM" width="820" />
  <br />
  <em>The three generative families compared in this study: likelihood-based latent compression (β-VAE), adversarial critic-guided synthesis (WGAN-GP), and iterative score/noise reversal (DDPM).</em>
</p>

---

## Key Findings

1. **Diffusion dominates fidelity and mode coverage at 1,300× latency cost:** Class-conditional DDPM (`100` DDIM steps) achieves **FID 11.2 (`11.161`)**, **Precision 0.796**, and **Recall 0.672**, whereas β-VAE reaches **FID 112.37 ± 0.48** in `0.41 ms/img`.
2. **Precision/Recall catches WGAN-GP collapse (`Recall = 0.000`):** WGAN-GP yields **FID 242.47 ± 0.35** and **Precision 0.356**, while `Recall = 0.000` confirms the generator fails to cover the real data manifold.
3. **Hyperparameter sweeps need multi-seed error bars (`LSD ≈ 2.8` FID):** Across 21 β-VAE models (7 settings × 3 training seeds), sampling noise (`≈ 0.5` FID) and training noise (`≈ 1.4` FID) imply FID differences below `≈ 2.8` cannot be separated reliably, whereas `β` changes FID by up to `58`.
4. **Synthetic data helps low-data classification (`+4.38` points) but saturates on full data (`+0.54`, `p = 0.13`):** Adding 500 DDPM samples per class boosts ResNet-18 test accuracy from **76.76%** to **81.14%** (`p = 0.030`) when real data is scarce (500/class), with non-significant gain when all real training images are available.
5. **End-to-end system verification prevents silent pipeline failures:** Reproducible architecture tests (`tests/test_architectures.py`) and paired showcase tooling (`vae-gan-diffusion-showcase`) keep model definitions, checkpoint loading, and evaluation outputs aligned.

<p align="center">
  <img src="docs/images/fig_3_9_system.png" alt="End-to-end architecture connecting Kaggle Tesla T4 training, Hugging Face checkpoint storage, evaluation pipeline, Gradio Space API, and Vercel showcase frontend" width="850" />
  <br />
  <em>End-to-end system of the project: training, evaluation, Hugging Face checkpoints/Space inference, and public web showcase.</em>
</p>

---

## Models and Architectures

All three model classes are defined and regression-tested in [`tests/test_architectures.py`](tests/test_architectures.py) and [`vae-gan-diffusion-demo/models.py`](https://huggingface.co/spaces/Yashwantha123/vae-gan-diffusion-demo/blob/main/models.py).

| Model | Trainable parameters | Notes |
| :--- | :--- | :--- |
| **β-VAE** (convolutional, latent dim `128`) | `16,901,123` | Adam `2e-4`, batch size `128`, EMA weights (`"ema"`), best validation ELBO `430.7`, epoch `195` (early stopping) |
| **WGAN-GP** | Generator `3,557,123` / Critic `4,656,641` | Instance-normalised residual generator (`"ema_G"`); collapsed to a few modes — reported honestly |
| **Class-conditional DDPM** | `28,011,139` | GroupNorm(`32`) UNet (`247` state-dict tensors), class + sinusoidal time embeddings, sampled with `100` DDIM steps in main protocol |

> **Note:** The Hugging Face demo also loads an `RRDBNet` super-resolution checkpoint (`sr_rrdbnet_latest.pt`) strictly for interactive upscaling in the demo UI; it is **not** used in any evaluation metric reported here.

<details>
<summary><strong>Architecture Diagrams: β-VAE, WGAN-GP, and Class-Conditional DDPM UNet</strong></summary>

<p align="center">
  <img src="docs/images/fig_3_2_vae_architecture.png" alt="Convolutional beta-VAE encoder-decoder architecture with GroupNorm residual blocks and 128-dimensional latent bottleneck" width="820" />
  <br />
  <em>β-VAE architecture: 128-dimensional latent space with GroupNorm + SiLU residual encoder/decoder blocks.</em>
</p>

<p align="center">
  <img src="docs/images/fig_3_3_wgan_impl.png" alt="WGAN-GP generator and critic architecture diagrams and adversarial training configuration" width="820" />
  <br />
  <em>WGAN-GP architecture and training settings (3,557,123 generator parameters / 4,656,641 critic parameters).</em>
</p>

<p align="center">
  <img src="docs/images/fig_3_5_unet.png" alt="Class-conditional DDPM UNet architecture diagram showing sinusoidal timestep embedding, class embedding, attention layers, and skip connections" width="820" />
  <br />
  <em>Class-conditional DDPM UNet with AdaGN-style time and class conditioning (28,011,139 parameters).</em>
</p>

</details>

---

## Methodology

- **Dataset:** **CIFAR-10** (`32×32` RGB images, 10 object classes), normalised to `[-1, 1]`.
- **Matched protocol:** All three models are evaluated using `5,000` generated images compared against the same CIFAR-10 reference set using `2048`-dimensional Inception-v3 features (`pytorch-fid` / `torch-fidelity`).
- **Evaluation metrics (plain-English definitions):**
  - **FID ↓:** Measures how close generated images are to real images in Inception feature space (captures both sharpness and variety).
  - **Precision ↑:** Fraction of generated images that fall inside the real data manifold (fidelity / realism).
  - **Recall ↑:** Fraction of real images that fall inside the generated manifold (diversity / coverage; `0.000` means severe collapse).
  - **Density ↑:** Counts how densely generated samples pack around real data points (sensitive to concentration).
  - **Coverage ↑:** Share of real samples that have at least one nearby generated neighbour (guards against isolated outliers).
  - **Inception Score (IS) ↑:** Measures how confidently and diversely an Inception classifier labels generated images.
  - **LPIPS ↓ / SSIM:** Perceptual and structural patch comparisons (reported only where applicable with caveats).
  - **Sampling time & peak memory:** Measured wall-clock latency per image (`ms`) and peak GPU VRAM (`GB`) on Tesla T4.
- **VAE parameter sweep:** `7` hyperparameter settings × `3` training seeds = `21` trained β-VAE models, isolating sampling variance (`≈ 0.5` FID), training-seed variance (`≈ 1.4` FID), and `β` design effect (up to `58` FID).
- **Downstream ResNet-18 protocol:** ResNet-18 trained for 30 epochs across 3 seeds on real, synthetic, and mixed CIFAR-10 training sets, evaluated on the 10,000-image CIFAR-10 real test set (`results/downstream_v2.json`).

### Hardware and Software

Versions below reflect what is recorded in [`notebooks/vae-gan-diffusion-comparative-study.ipynb`](notebooks/vae-gan-diffusion-comparative-study.ipynb), [`.github/workflows/tests.yml`](.github/workflows/tests.yml), [`vae-gan-diffusion-demo/README.md`](https://huggingface.co/spaces/Yashwantha123/vae-gan-diffusion-demo/blob/main/README.md), and [`vae-gan-diffusion-demo/requirements.txt`](https://huggingface.co/spaces/Yashwantha123/vae-gan-diffusion-demo/blob/main/requirements.txt).

| Component | Recorded Specification | Source in Repo |
| :--- | :--- | :--- |
| **Compute GPU** | NVIDIA Tesla T4 (`15.6 GB` VRAM, Kaggle) | `notebooks/vae-gan-diffusion-comparative-study.ipynb` |
| **CUDA** | `12.8` | `notebooks/vae-gan-diffusion-comparative-study.ipynb` |
| **Python** | `3.12.12` (Kaggle), `3.12` (HF Space), `3.11` (CI) | Notebook metadata / Space README / GitHub Actions |
| **PyTorch** | `2.10.0+cu128` | `notebooks/vae-gan-diffusion-comparative-study.ipynb` |
| **Core libraries** | `torch`, `torchvision`, `numpy`, `Pillow`, `huggingface_hub`, `omegaconf`, `tqdm`, `torchmetrics`, `lpips`, `clean-fid`, `matplotlib`, `scikit-learn`, `pytest`, `gradio 6.20.0` | Notebook Cell 1 / `vae-gan-diffusion-demo/requirements.txt` / Space README |

<p align="center">
  <img src="docs/images/fig_3_1_study_workflow.png" alt="Reproducible study workflow diagram showing data preparation, model training, parameter sweeps, evaluation, and statistical analysis" width="850" />
  <br />
  <em>Reproducible study workflow across training, sweeps, and downstream testing.</em>
</p>

<p align="center">
  <img src="docs/images/fig_3_7_protocol.png" alt="Matched 5,000-sample evaluation protocol diagram comparing all three generative architectures on a shared CIFAR-10 reference set" width="850" />
  <br />
  <em>Matched evaluation protocol: 5,000 samples per model evaluated against one shared CIFAR-10 reference distribution.</em>
</p>

```mermaid
flowchart LR
    A[CIFAR-10 32x32 Data] --> B[Train Models on Kaggle T4<br/>Beta-VAE · WGAN-GP · DDPM]
    B --> C[Sample 5,000 Images per Model<br/>Controlled Seeds & DDIM Steps]
    C --> D[Compute Matched Metrics<br/>FID · Precision · Recall · Cost]
    D --> E[Statistical Audit & ResNet-18 Test<br/>Noise Bounds & Downstream Utility]
    E --> F[Publish Checkpoints & Showcase<br/>HF Hub · Space Demo · Vercel Site]
```

---

## Detailed Results

### 1. β-VAE Parameter Sweep (21 Models)

Training `7` configurations across `3` seeds (`21` models total) separates architecture/regularisation choices from random noise: changing `β` drives up to **58 FID** variation, far larger than training-seed noise (`≈ 1.4` FID).

<p align="center">
  <img src="docs/images/fig_vae_sweep.png" alt="Beta-VAE 21-model parameter sweep plots showing FID against beta, latent dimension, and precision-recall trade-offs" width="850" />
  <br />
  <em>β-VAE sweep across 21 trained models (7 settings × 3 seeds): FID vs β, latent size, and precision/recall.</em>
</p>

### 2. Precision, Recall, and Diversity

Measuring Precision alongside Recall separates sample realism from distribution coverage: DDPM achieves both high realism (`Precision = 0.796`) and broad coverage (`Recall = 0.672`), whereas β-VAE achieves moderate Precision (`0.526`) with narrow Recall (`0.096`).

<p align="center">
  <img src="docs/images/fig_4_7_pr.png" alt="Precision and recall comparison chart across beta-VAE, WGAN-GP, and DDPM" width="820" />
  <br />
  <em>Precision and recall breakdown showing DDPM's simultaneous lead in sample fidelity and manifold coverage.</em>
</p>

### 3. Documented Mode Collapse (WGAN-GP)

WGAN-GP attains **FID 242.47 ± 0.35** and **Precision 0.356**, while **Recall drops to `0.000`** — confirming mode collapse onto a small subset of patterns. Reporting both Recall and logged collapse evidence avoids misinterpreting adversarial instability.

<p align="center">
  <img src="docs/images/fig_4_5_gan_collapse.png" alt="Logged evidence and visual samples demonstrating WGAN-GP mode collapse on CIFAR-10" width="820" />
  <br />
  <em>Logged evidence of WGAN-GP mode collapse (`Recall = 0.000`).</em>
</p>

### 4. Seed Variance and Statistical Context

Evaluation across sampling seeds shows sampling variance (`≈ 0.5` FID) is smaller than training-seed variance (`≈ 1.4` FID), establishing a least significant FID difference of **≈ 2.8** at `3` seeds — any difference smaller than `2.8` FID cannot be resolved reliably under 3-seed training.

<p align="center">
  <img src="docs/images/fig_4_2_seeds.png" alt="FID stability chart measured across five sampling seeds" width="820" />
  <br />
  <em>FID variance across five sampling seeds (`≈ 0.5` FID sampling noise).</em>
</p>

<p align="center">
  <img src="docs/images/fig_4_13_stats.png" alt="Statistical variance budget comparing sampling noise, training-seed noise, least significant difference, and beta design effect" width="820" />
  <br />
  <em>Statistical context: sampling noise (`≈ 0.5` FID) vs training noise (`≈ 1.4` FID) vs least significant gap (`≈ 2.8` FID) vs design effect (up to `58` FID).</em>
</p>

### 5. Sampling Cost and Quality–Cost Trade-Off

Single-pass models generate orders of magnitude faster (`0.41 ms/img` for β-VAE, `0.80 ms/img` for WGAN-GP) than 100-step DDIM sampling (`524 ms/img`, `1.95 GB` peak VRAM) — an approximate **1,300×** speed-vs-quality trade-off between β-VAE and DDPM.

<p align="center">
  <img src="docs/images/fig_4_11_time.png" alt="Sampling latency per image measured on Kaggle Tesla T4 GPU for beta-VAE, WGAN-GP, and DDPM" width="820" />
  <br />
  <em>Inference time per image on a Tesla T4 (`0.41 ms` vs `0.80 ms` vs `524 ms`).</em>
</p>

<p align="center">
  <img src="docs/images/fig_quality_cost.png" alt="Quality versus sampling latency trade-off curve comparing beta-VAE, WGAN-GP, and DDPM" width="850" />
  <br />
  <em>Quality–cost Pareto trade-off across all three model families.</em>
</p>

### 6. Downstream Classifier Utility (ResNet-18)

When real training data is scarce (`500` real images per class), adding `500` synthetic DDPM images per class improves ResNet-18 accuracy on the held-out CIFAR-10 test set from **76.76%** to **81.14%** (**+4.38** percentage points, `p = 0.030`). When the full real training set is used, the `+0.54`-point shift is within statistical noise (`p = 0.13`, not significant).

<p align="center">
  <img src="docs/images/fig_downstream.png" alt="ResNet-18 CIFAR-10 test accuracy across six real and synthetic training set configurations" width="850" />
  <br />
  <em>Downstream ResNet-18 accuracy across six real/synthetic training regimes (significant `+4.38`-point gain in the low-data regime, `p = 0.030`).</em>
</p>

### Provisional Metrics

- **DDPM Inception Score:** `9.35` (**provisional** — per-seed evaluation file is missing).
- **DDPM LPIPS:** `0.2233` (**provisional** — per-seed evaluation file is missing).
- **Memorisation:** **Not measured** in this study; no memorisation or privacy leakage metric is claimed.

---

## Showcase Website and Live Demo

The companion interactive web showcase ([vae-gan-diffusion-showcase.vercel.app](https://vae-gan-diffusion-showcase.vercel.app/), source code in [`vae-gan-diffusion-showcase`](https://github.com/YashwanthaY/vae-gan-diffusion-showcase)) connects to the Hugging Face Space backend ([vae-gan-diffusion-demo](https://huggingface.co/spaces/Yashwantha123/vae-gan-diffusion-demo)) and exposes six research inspection views:

- **Live Lab:** Side-by-side `4×4` generation across β-VAE, WGAN-GP, and DDPM with interactive seed lock, DDIM steps, and classifier-free guidance controls.
- **Synthetic Dataset Builder:** Generates labelled CIFAR-10 synthetic batches and exports downloadable `.zip` datasets (`images/`, `labels.csv`, `metadata.json`).
- **Benchmark Table & Charts:** Interactive table, matrix, dot-plot, and Pareto views with CSV and LaTeX export.
- **Model Scorecards:** Per-model summary cards displaying parameter counts, latency, and diversity rails.
- **Evidence Explorer:** Interactive inspection of class-conditional grids, failure evidence, and downstream classifier curves.
- **Diagnostics:** Client-side pixel histogram (`W₁`), PCA scatter against CIFAR-10 reference statistics, and radially averaged 2D FFT spectra.

> **Quota notice:** The live Hugging Face Space runs on a free-tier GPU and can reach its daily ZeroGPU quota; when unavailable, the showcase website falls back automatically to a pre-generated sample gallery.

<details>
<summary><strong>Showcase Website Screenshots</strong> (6 panels — click to expand)</summary>

<table align="center">
  <tr>
    <td align="center">
      <img src="docs/images/shot_livelab.png" alt="Live Lab interface generating 4x4 grids across all three models" width="440" /><br />
      <em>Live Lab (4×4 generation across all three models)</em>
    </td>
    <td align="center">
      <img src="docs/images/shot_builder.png" alt="Synthetic Dataset Builder interface with batch progress and class counters" width="440" /><br />
      <em>Synthetic Dataset Builder</em>
    </td>
  </tr>
  <tr>
    <td align="center">
      <img src="docs/images/shot_benchmark.png" alt="Benchmark comparison view with metric table and controls" width="440" /><br />
      <em>Benchmark View</em>
    </td>
    <td align="center">
      <img src="docs/images/shot_scorecards.png" alt="Model Scorecards comparing beta-VAE, WGAN-GP, and DDPM" width="440" /><br />
      <em>Model Scorecards</em>
    </td>
  </tr>
  <tr>
    <td align="center">
      <img src="docs/images/shot_evidence.png" alt="Evidence Explorer showing class samples and mode collapse panel" width="440" /><br />
      <em>Evidence Explorer</em>
    </td>
    <td align="center">
      <img src="docs/images/shot_diagnostics.png" alt="Client-side image diagnostics displaying pixel histogram, PCA scatter, and FFT spectrum" width="440" /><br />
      <em>Live Diagnostics (Histogram, PCA, FFT)</em>
    </td>
  </tr>
</table>

</details>

---

## Quickstart

All commands below reference files verified to exist in this repository.

### 1. Clone and install dependencies

```bash
git clone https://github.com/YashwanthaY/Vae-Gan-Diffusion-study.git
cd Vae-Gan-Diffusion-study

# Clone the nested Hugging Face Space app repository into vae-gan-diffusion-demo/
git clone https://huggingface.co/spaces/Yashwantha123/vae-gan-diffusion-demo

# Create and activate a virtual environment, then install demo/inference dependencies
pip install -r vae-gan-diffusion-demo/requirements.txt
pip install pytest
```

<!-- TODO: add a root requirements.txt covering evaluation packages (torchmetrics, lpips, clean-fid, omegaconf, scikit-learn) if standalone CLI scripts are extracted from the notebook -->

### 2. Verify model architectures (offline, CPU)

```bash
pytest tests/test_architectures.py -v
```

### 3. Download weights, generate gallery samples, or launch the demo

Checkpoints are hosted on Hugging Face (`Yashwantha123/vae-gan-diffusion-study`) and downloaded automatically by `vae-gan-diffusion-demo/app.py` and `vae-gan-diffusion-demo/scripts/make_gallery_cache.py` via `huggingface_hub.hf_hub_download`:

```bash
# Run offline smoke tests (set HF_TOKEN to enable full checkpoint tests)
python vae-gan-diffusion-demo/test_app.py
python vae-gan-diffusion-demo/test_tile_extraction.py

# Regenerate sample grids (8 samples per grid) using downloaded Hugging Face weights
python vae-gan-diffusion-demo/scripts/make_gallery_cache.py

# Launch the Gradio app locally (requires gradio installed)
python vae-gan-diffusion-demo/app.py
```

<!-- TODO: add standalone CLI evaluation/sampling scripts (`train.py`, `eval.py`) if separated from notebooks/vae-gan-diffusion-comparative-study.ipynb -->

<details>
<summary><strong>Kaggle / Colab Execution Notes</strong> (for full training &amp; 5,000-sample evaluation)</summary>

1. Open [`notebooks/vae-gan-diffusion-comparative-study.ipynb`](notebooks/vae-gan-diffusion-comparative-study.ipynb) on Kaggle with a **Tesla T4 GPU** accelerator enabled.
2. Cell 1 automatically installs the notebook study dependencies (`omegaconf`, `tqdm`, `torchmetrics`, `lpips`, `clean-fid`, `matplotlib`, `scikit-learn`) alongside PyTorch `2.10.0+cu128`.
3. Cell 2–3 expect the CIFAR-10 Python batches under `/kaggle/input/datasets/pankrzysiu/cifar10-python/cifar-10-batches-py` (adjust `cfg.data_root` if running locally or on Google Colab).

</details>

---

## Reproducibility

- **Seeds & sweeps:** Architecture regression tests run deterministically via `pytest tests/test_architectures.py -v`. The downstream ResNet-18 benchmark uses 3 seeds (`results/downstream_v2.json`), and the β-VAE sweep trains 7 settings × 3 seeds (21 models).
- **Hardware & environment:** Trained and timed on a Kaggle free-tier **NVIDIA Tesla T4 (`15.6 GB` VRAM)** with **CUDA `12.8`**, **PyTorch `2.10.0+cu128`**, and **Python `3.12.12`**.
- **Checkpoints on Hugging Face (`Yashwantha123/vae-gan-diffusion-study`):**
  - `checkpoints/vae/vae_epoch_195.pt` (state dict key `"ema"`)
  - `checkpoints/wgan_v3/wgan_v3_epoch_120.pt` (state dict key `"ema_G"`)
  - `checkpoints/ddpm_v3_finetune_phase2/ddpm_v3_finetune_phase2_epoch_0099.pt` (state dict key `"ema"`)
  - `checkpoints/sr_rrdbnet/sr_rrdbnet_latest.pt` (state dict key `"model"` — demo UI upscaling only)
- **Result & diagnostic files in this repository:**
  - `results/downstream_v2.json` — 3-seed ResNet-18 downstream classification accuracies
  - `vae-gan-diffusion-demo/results/ddpm_groups.txt` & `groupnorm_check.json` — verified DDPM GroupNorm(`32`) check
  - `outputs/results/` — archived phase JSON snapshots (`phase5_ddpm_250step_final.json`, `phase5_ddpm_500step_corrected_final.json`, `phase7_domain_gap_multiseed_final.json`)
  <!-- TODO: add exported CSV/TeX tables and matched-protocol PRDC/speed/sweep JSON files if tracked directly in this repo -->

---

## Repository Structure

```text
Vae-Gan-Diffusion-study/
├── .github/workflows/
│   └── tests.yml                             # CI workflow running pytest architecture checks on Python 3.11
├── assets/                                   # Early study comparison grids and t-SNE / training plots
├── docs/
│   ├── IMAGES.md                             # Index and alt-text catalogue of figures and screenshots
│   └── images/                               # Publication figures (fig_*) and showcase screenshots (shot_*)
├── model_cards/
│   ├── beta_vae.md                           # Model card for convolutional β-VAE
│   ├── ddpm.md                               # Model card for class-conditional DDPM
│   └── wgan_gp.md                            # Model card for WGAN-GP generator
├── notebooks/
│   └── vae-gan-diffusion-comparative-study.ipynb  # Primary Kaggle training and evaluation notebook
├── outputs/results/                          # Archived phase JSON outputs
├── results/
│   └── downstream_v2.json                    # 3-seed ResNet-18 downstream evaluation results
├── tests/
│   └── test_architectures.py                 # Shape, tensor-count, and parameter-count regression tests
└── vae-gan-diffusion-demo/
    ├── app.py                                # Gradio ZeroGPU demo application
    ├── models.py                             # Shared β-VAE, WGAN-GP, DDPM UNet, DDIM sampler, RRDBNet
    ├── requirements.txt                      # Demo/inference Python dependencies
    ├── scripts/make_gallery_cache.py         # Script to regenerate cached 2×4 PNG sample grids
    ├── gallery/cache/                        # Cached PNG sample grids (vae, wgan, ddpm_raw, ddpm_sr)
    ├── results/                              # DDPM GroupNorm verification outputs
    ├── test_app.py                           # Architecture & batched-CFG equivalence smoke tests
    └── test_tile_extraction.py               # Byte-for-byte grid tile slicing tests
```

---

## Limitations and Honest Notes

- **Single dataset and resolution:** Trained and evaluated exclusively on **CIFAR-10 at `32×32` resolution**; transfer to higher resolutions or medical/industrial domains is not tested.
- **Limited training seeds:** The released β-VAE and WGAN-GP checkpoints reflect one training run per released model (with the 21-model sweep run separately on β-VAE), while DDPM sampling variance is evaluated across sampling seeds.
- **Provisional perceptual metrics:** DDPM **Inception Score (`9.35`)** and **LPIPS (`0.2233`)** are marked **provisional** because the per-seed evaluation file is missing.
- **Memorisation not measured:** Training-set memorisation (such as nearest-neighbour distance or membership inference checks) was **not measured**; no privacy or non-memorisation claim is made.
- **Inference quota on live demo:** The Hugging Face ZeroGPU demo can exhaust its free-tier daily quota, falling back cleanly to cached galleries on the showcase site.

---

## Roadmap

*Planned extensions only — not completed results:*

- [ ] Measure training-set memorisation (nearest-neighbour cosine/LPIPS distance between synthetic and training images).
- [ ] Extend evaluation beyond `32×32` CIFAR-10 to higher-resolution benchmarks (`64×64+`) and domain-specific datasets.
- [ ] Add multi-seed training runs for WGAN-GP and DDPM alongside full per-seed Inception Score and LPIPS logs.
- [ ] Extract standalone CLI training and evaluation scripts with a pinned root `requirements.txt`.

---

## Project Report

This repository contains the implementation and experimental outputs for our B.E. final-year project report:

| Field | Details |
| :--- | :--- |
| **Report Title** | A Detailed Parametric Study on VAE, GAN and Diffusion Models for Synthetic Data Generation |
| **Team Members** | Ajay M Gouda (`4JK23CI008`), Rohit Talekar (`4JK23CI044`), Sidharth Santosh (`4JK23CI055`), Yashwantha Y (`4JK23CI063`) |
| **Project Guide** | Mrs. Nisha A. Rai, Assistant Professor, Dept. of CSE (AI & ML) |
| **Head of Department** | Dr. Chanchal Antony |
| **Principal** | Dr. Ashok Kumar T |
| **Institution** | A. J. Institute of Engineering and Technology (AJIET), Mangaluru — Visvesvaraya Technological University (VTU), Belagavi |
| **Department & Year** | Department of CSE (AI & ML), Academic Year 2026–27 |

<!-- TODO: link the final project report PDF once added to the repository -->

---

## Citation

If you use this codebase, evaluation protocol, or model weights in academic work, please cite:

```bibtex
@misc{gouda2026parametric,
  title={A Detailed Parametric Study on VAE, GAN and Diffusion Models for Synthetic Data Generation},
  author={Gouda, Ajay M and Talekar, Rohit and Santosh, Sidharth and Y, Yashwantha},
  year={2026},
  institution={A. J. Institute of Engineering and Technology (AJIET), Mangaluru -- Visvesvaraya Technological University (VTU), Belagavi},
  url={https://github.com/YashwanthaY/Vae-Gan-Diffusion-study}
}
```

---

## Acknowledgements

We gratefully acknowledge the guidance and institutional support of **Mrs. Nisha A. Rai** (Project Guide), **Dr. Chanchal Antony** (Head of Department, CSE – AI & ML), **Dr. Ashok Kumar T** (Principal), and **A. J. Institute of Engineering and Technology (AJIET), Mangaluru**. Compute and hosting infrastructure were provided by **Kaggle** (Tesla T4 GPU), **Hugging Face** (Model Hub & ZeroGPU Spaces), and **Vercel** (showcase frontend hosting).

---

## License

<!-- TODO: add LICENSE file to the repository root (no LICENSE file is currently present in the repository) -->
No `LICENSE` file is currently included in this repository. Please check with the authors before reusing weights or code beyond academic review.
