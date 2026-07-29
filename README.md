# Comparative Study of VAE, GAN, and Diffusion Models on CIFAR-10

> A rigorous, from-scratch comparison of three generative model families — **β-VAE**, **WGAN-GP**, and a **class-conditional Denoising Diffusion Probabilistic Model (DDPM)** — trained on CIFAR-10, evaluated with statistical significance testing, and validated for downstream usefulness, not just image quality scores.

<!-- TODO: replace with your actual demo link once deployed -->
🔗 **[Live Demo (HuggingFace Spaces)](#)** — coming soon
**Notebook:** [Run on Kaggle](https://www.kaggle.com/code/yashwanthagastya/vae-gan-diffusion-comparative-study) · [View on GitHub](notebooks/vae-gan-diffusion-comparative-study.ipynb)
🤗 **[Model & Artifact Storage](https://huggingface.co/Yashwantha123/vae-gan-diffusion-study)**

---

## Why this project

Most "I trained a GAN on CIFAR-10" projects stop at a FID number and a grid of sample images. This project asks a further question: **if you actually used these generated images — as training data for a downstream model — would they hold up?** That's a more honest test of generative quality than pixel-statistics metrics alone, and it's the centerpiece of the evaluation here (see [Domain-Gap Analysis](#domain-gap-analysis-do-the-images-actually-work)).

The project also documents every non-obvious bug encountered along the way — including one that silently invalidated an entire evaluation run — because debugging journeys like these are usually where the real engineering judgment shows up, not in the code that worked on the first try.

---

## Results at a Glance

| Architecture | FID ↓ | IS ↑ | Notes |
|---|---|---|---|
| β-VAE | 123.28 ± 0.59 | 3.85 ± 0.03 | 60 epochs |
| WGAN-GP (v3) | 77.19 ± 0.54 | 4.95 ± 0.05 | Stabilized after v1/v2 divergence (see [debugging journey](#the-debugging-journey)) |
| **DDPM (final)** | **10.03** | **9.44** | Class-conditional, 500 DDIM steps, corrected noise schedule |

DDPM outperforms WGAN-GP by roughly **7.7×** on FID and the VAE by roughly **12×**, consistent with what's expected from the generative modeling literature — diffusion models are typically the strongest of the three families on image fidelity, at the cost of slower sampling.

![Model comparison](assets/model_comparison_grid.png)

*DDPM samples generated one per class, 500 DDIM steps, corrected noise schedule:*

![DDPM class samples](assets/ddpm_sample_grid.png)

---

## Statistical Significance

FID differences can look convincing on a single run and still be noise. This project checked that directly:

- **5 independent seeds** per architecture
- **Paired t-test: p < 0.0001** — the FID gap between architectures is not explainable by run-to-run variance
- **5/5 directional agreement** across seeds (every seed ranked the architectures the same way)
- **Honest limitation:** the Wilcoxon signed-rank test is mathematically floor-limited at n=5 (it cannot report p < 0.0625 regardless of effect size). This is stated explicitly rather than omitted — the t-test is the primary evidence here, with Wilcoxon reported for completeness.

---

## Domain-Gap Analysis: Do the images actually work?

This is the project's most distinctive result. A **ResNet-18** classifier was trained on CIFAR-10 with varying proportions of real vs. DDPM-generated training images, then tested on the real held-out test set. If synthetic images are truly high-quality, accuracy shouldn't collapse as synthetic proportion increases.

### Multi-seed result (3 seeds per mixture, corrected DDPM model)

| Synthetic % in training data | Accuracy (mean ± std over 3 seeds) |
|---|---|
| 0% (real only) | 58.93% ± 2.89% |
| 25% | 59.23% ± 3.08% |
| 50% | 58.37% ± 2.22% |
| 75% | 59.05% ± 1.37% |
| 100% (synthetic only) | **57.10% ± 0.91%** |

**Reading this table:** every value sits within roughly 2 points of every other value, and the standard deviations are comparable to (or larger than) the gaps between them. In other words — **there is no meaningful degradation** as synthetic data replaces real data. A classifier trained *entirely* on generated images performs almost identically to one trained on real images.

### t-SNE confirmation (corrected model)

The same conclusion, from a completely different angle: extracting penultimate-layer features from a real-data-trained classifier and projecting real vs. synthetic images into 2D shows **full overlap**, with clustering driven by class identity (planes, cars, birds, etc.), not by real-vs-synthetic origin.

![t-SNE: real vs corrected synthetic](assets/tsne_corrected_500step.png)

### This wasn't always true

Here's the part that makes this result meaningful rather than a foregone conclusion: **an earlier version of the DDPM model, before a noise-schedule bug was fixed, failed this test badly.**

| Metric | Before schedule fix | After schedule fix |
|---|---|---|
| FID | 11.70 (v2 baseline) | **10.03** |
| 100%-synthetic downstream accuracy | **21.86%** (barely above 10% random-chance floor) | **57.10%** (≈ matches real-data training) |
| t-SNE feature space | Fully separate real/synthetic clusters | Fully overlapping |

*Original (pre-fix) domain-gap evidence:*

![Domain gap, pre-fix](assets/tsne_domain_gap.png)
![Per-class breakdown, pre-fix](assets/tsne_perclass.png)
![Accuracy vs synthetic %, pre-fix](assets/phase7_results.png)

The takeaway: a model can produce images that *look* plausible and still be nearly useless as training data — FID alone wouldn't have caught the severity of this gap as clearly as the downstream accuracy test did. Fixing the underlying bug closed the gap almost completely, and three independent measurements (FID, downstream accuracy, t-SNE) all agree on that conclusion.

---

## The Debugging Journey

This project hit several non-obvious bugs. Each one is documented here with its root cause, not just its fix — the "why" mattered more than the patch in every case.

### 1. WGAN-GP training divergence
Early versions (v1, v2) of the WGAN-GP diverged during training. Root cause: an aggressive discriminator/generator learning-rate ratio (4×) combined with `n_critic=5` caused the discriminator to dominate and the generator to collapse. **Fix:** reduced the ratio to 1.33× with `n_critic=3`, plus gradient clipping — stable training followed.

### 2. Reconstructing the DDPM architecture from checkpoint weights alone
The original DDPM training code was never saved — only `.pt` checkpoint files survived. The full 28M-parameter UNet (247 tensors, non-standard skip connections, AdaGN-style conditioning) was reconstructed from tensor shapes alone and verified three independent ways before being trusted:
1. Exact tensor-count match (247/247)
2. Zero-mismatch `strict=True` state-dict load
3. A **behavioral test** — denoising real images at multiple noise levels and confirming high cosine similarity to the originals

Shape-matching and strict loading only prove the sizes are right; the behavioral test is what actually proves the wiring is right.

### 3. The cosine noise-schedule bug
The noise schedule was originally built by chain-multiplying 1,000 per-step betas to get α̅(t). This hit a near-zero denominator at t=999, silently corrupting sampling at the latest timesteps (previously worked around by stopping sampling early, at t=900). **Root cause:** chain multiplication is numerically unstable at this scale. **Fix:** replaced it with a direct closed-form formula for α̅(t) — no chain multiplication, correct at every timestep including the full 0–999 range.

### 4. A misleading small-sample sweep
A CFG-scale sweep run on only 300 images per setting suggested a suboptimal guidance scale was actually the best one. This was **false** — confirmed via a toy simulation that two identical distributions measured at n=300 give a spuriously high Fréchet distance (~2800), while the same comparison at n=5,000 correctly reports near-zero. A properly-sized 5,000-image test recovered the correct answer. **Lesson:** FID is not just noisier at small sample sizes — it's systematically biased, and that bias can flip relative rankings between settings, not just blur absolute numbers.

### 5. DDIM sampling steps mattered more than more training
After the schedule fix, additional fine-tuning epochs showed clearly diminishing returns on FID (14.28 → 13.80 → 13.62). The bigger lever turned out to be **sampling resolution, not training**: increasing DDIM steps from 100 to 250 recovered most of the remaining FID gap for free, because the corrected schedule's reshaped noise curve benefits from finer-grained sampling.

### 6. A filename-collision bug that silently corrupted an evaluation set
The 500-step evaluation used a resumable, per-class-checkpointed generation pipeline (each class's 500 images zipped and pushed to HF Hub as progress was made, to survive Kaggle session limits). **Bug:** the local filename counter reset to 0 on every session restart and was never incremented for classes restored from a checkpoint rather than freshly generated. Across multiple partial-run sessions, different classes' zip files ended up reusing the same filenames. When all 10 zips were merged into one folder, colliding filenames silently overwrote each other — leaving only ~2,000 unique images instead of 5,000, and producing a nonsensically bad FID (41.64) that had nothing to do with actual model quality.

**Fix:** re-extract each class's zip into its own folder, then copy files into the final folder using a **class-derived filename** (`class{N}_{i:04d}.png`) instead of a counter — making collisions structurally impossible. The underlying per-class zips were never corrupted; only the merge step was. Re-running the merge correctly revealed the model's true best result: **FID = 10.03**, the project's headline number.

---

## Key Learnings

- **Shape-matching and strict-mode loading prove sizes are right, not that wiring is right.** Always follow with a behavioral test.
- **Flat training loss can mean genuine convergence — or just an exhausted LR schedule.** Distinguish the two with a fresh LR restart, not just by staring at the curve.
- **FID is systematically biased at small sample sizes**, not just noisier — this can invert relative rankings, not just blur absolute values. Always evaluate at the full intended sample size for any comparison that will inform a real decision.
- **Resumable, cloud-checkpointed pipelines need content-derived filenames**, never counters that reset across sessions — this class of bug is easy to miss because every individual checkpoint looks correct in isolation; the corruption only shows up at merge time.
- **Sampling procedure (e.g. DDIM steps) can matter as much as model training quality** — worth testing before assuming more training is the only lever available.
- **A model can look good on FID and still fail a real downstream-utility test.** Multiple independent evaluation angles (pixel statistics, downstream accuracy, feature-space visualization) catch things any single metric would miss.

---

## Reproducing This Project

**Infrastructure:**
- Compute: Kaggle Notebooks, free-tier Tesla T4 GPU
- Persistent storage: [HuggingFace Hub](https://huggingface.co/Yashwantha123/vae-gan-diffusion-study) (checkpoints, evaluation results, and cached datasets all persist here across Kaggle's session limits)
- Key libraries: PyTorch, `torch-fidelity` (FID/IS), torchvision, scikit-learn (t-SNE)

**Notebook:** [VAE-GAN-Diffusion-Comparative-Study](https://www.kaggle.com/code/yashwanthagastya/vae-gan-diffusion-comparative-study)

---

## Raw Results

Full evaluation output (not just the summarized tables above) is available in [`outputs/results/`](outputs/results/):
- `phase5_ddpm_250step_final.json` — 250-DDIM-step FID/IS
- `phase5_ddpm_500step_corrected_final.json` — final 500-DDIM-step FID/IS (headline result)
- `phase7_domain_gap_multiseed_final.json` — full 3-seed domain-gap accuracy data

---

## Tech Stack

`PyTorch` · `torchvision` · `torch-fidelity` · `scikit-learn` · `HuggingFace Hub` · `Kaggle (Tesla T4)`

---

## What's Next

- HuggingFace Spaces + Gradio demo for live, interactive generation across all three architectures
- Upscale to 64×64 resolution
- Add LDM, StyleGAN2, and VQ-VAE-2 for a broader architecture comparison
- Explore migration to a medical-imaging dataset (e.g. HAM10000 / PathMNIST) as a downstream application of this evaluation methodology

---

## License

<!-- TODO: confirm your preferred license — MIT is a common default for portfolio ML projects -->
MIT

## Author

<!-- TODO: add your name / GitHub / LinkedIn / contact links -->
**Yashwantha** — [GitHub](#) · [LinkedIn](#)