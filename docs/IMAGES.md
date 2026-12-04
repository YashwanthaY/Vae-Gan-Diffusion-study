# Documentation Images Index

Catalogue of all figures, showcase screenshots, and sample grids referenced in [`README.md`](../README.md).

## Figures & Showcase Screenshots (`docs/images/`)

| File | What it shows | Where it is used | Alt text |
| :--- | :--- | :--- | :--- |
| `docs/images/shot_overview.png` | Showcase website landing view and 3D model cards | Hero block | Overview screen of the interactive generative model showcase website showing the three 3D model cards and headline benchmark summary |
| `docs/images/fig_1_2_model_taxonomy.png` | Conceptual taxonomy of VAE, GAN, and Diffusion architectures | Why This Study / Research Questions | Taxonomy diagram contrasting the three generative model families: beta-VAE, WGAN-GP, and DDPM |
| `docs/images/fig_3_9_system.png` | End-to-end training, Hugging Face Hub, Space, and Vercel showcase architecture | Key Findings | End-to-end architecture connecting Kaggle Tesla T4 training, Hugging Face checkpoint storage, evaluation pipeline, Gradio Space API, and Vercel showcase frontend |
| `docs/images/fig_3_1_study_workflow.png` | Reproducible workflow across training, parameter sweeps, and downstream checks | Methodology | Reproducible study workflow diagram showing data preparation, model training, parameter sweeps, evaluation, and statistical analysis |
| `docs/images/fig_3_7_protocol.png` | Matched 5,000-sample CIFAR-10 evaluation protocol across all three models | Methodology | Matched 5,000-sample evaluation protocol diagram comparing all three generative architectures on a shared CIFAR-10 reference set |
| `docs/images/fig_3_2_vae_architecture.png` | Convolutional β-VAE encoder/decoder and 128-d latent architecture | Models and Architectures (collapsible) | Convolutional beta-VAE encoder-decoder architecture with GroupNorm residual blocks and 128-dimensional latent bottleneck |
| `docs/images/fig_3_3_wgan_impl.png` | WGAN-GP generator/critic architecture and training settings | Models and Architectures (collapsible) | WGAN-GP generator and critic architecture diagrams and adversarial training configuration |
| `docs/images/fig_3_5_unet.png` | Class-conditional DDPM UNet with time and class embeddings | Models and Architectures (collapsible) | Class-conditional DDPM UNet architecture diagram showing sinusoidal timestep embedding, class embedding, attention layers, and skip connections |
| `docs/images/fig_4_1_main.png` | Matched comparison across FID, precision, recall, and latency | Results at a Glance | Bar and summary comparison of beta-VAE, WGAN-GP, and DDPM across FID, precision, recall, and sampling latency on CIFAR-10 |
| `docs/images/fig_vae_sweep.png` | 21-model β-VAE sweep showing FID vs β, latent size, and precision/recall | Detailed Results — β-VAE Parameter Sweep | Beta-VAE 21-model parameter sweep plots showing FID against beta, latent dimension, and precision-recall trade-offs |
| `docs/images/fig_4_7_pr.png` | Precision and recall comparison across the three models | Detailed Results — Precision, Recall, and Diversity | Precision and recall comparison chart across beta-VAE, WGAN-GP, and DDPM |
| `docs/images/fig_4_5_gan_collapse.png` | Logged evidence of WGAN-GP mode collapse (`Recall = 0.000`) | Detailed Results — Documented Mode Collapse | Logged evidence and visual samples demonstrating WGAN-GP mode collapse on CIFAR-10 |
| `docs/images/fig_4_2_seeds.png` | FID variation across five random sampling seeds | Detailed Results — Seed Variance and Statistical Context | FID stability chart measured across five sampling seeds |
| `docs/images/fig_4_13_stats.png` | Sampling noise, training noise, LSD threshold, and β effect size | Detailed Results — Seed Variance and Statistical Context | Statistical variance budget comparing sampling noise, training-seed noise, least significant difference, and beta effect size |
| `docs/images/fig_4_11_time.png` | Sampling latency per image measured on Tesla T4 GPU | Detailed Results — Sampling Cost and Quality–Cost Trade-Off | Sampling latency per image measured on Kaggle Tesla T4 GPU for beta-VAE, WGAN-GP, and DDPM |
| `docs/images/fig_quality_cost.png` | Quality-vs-cost Pareto trade-off curve for all three models | Detailed Results — Sampling Cost and Quality–Cost Trade-Off | Quality versus sampling latency trade-off curve comparing beta-VAE, WGAN-GP, and DDPM |
| `docs/images/fig_downstream.png` | Downstream ResNet-18 test accuracy across six real/synthetic splits | Detailed Results — Downstream Classifier Utility | ResNet-18 CIFAR-10 test accuracy across six real and synthetic training set configurations |
| `docs/images/shot_livelab.png` | Live Lab 4×4 generation view on the showcase website | Showcase Website and Live Demo (collapsible) | Live Lab interface generating 4x4 grids across all three models |
| `docs/images/shot_builder.png` | Synthetic Dataset Builder UI with batch progress and export | Showcase Website and Live Demo (collapsible) | Synthetic Dataset Builder interface with batch progress and class counters |
| `docs/images/shot_benchmark.png` | Interactive Benchmark view with matched-protocol metrics | Showcase Website and Live Demo (collapsible) | Benchmark comparison view with metric table and controls |
| `docs/images/shot_scorecards.png` | Per-model scorecards for β-VAE, WGAN-GP, and DDPM | Showcase Website and Live Demo (collapsible) | Model Scorecards comparing beta-VAE, WGAN-GP, and DDPM |
| `docs/images/shot_evidence.png` | Evidence explorer showing class samples and failure panels | Showcase Website and Live Demo (collapsible) | Evidence Explorer showing class samples and mode collapse panel |
| `docs/images/shot_diagnostics.png` | Client-side diagnostics: pixel histogram, PCA scatter, and FFT spectrum | Showcase Website and Live Demo (collapsible) | Client-side image diagnostics displaying pixel histogram, PCA scatter, and FFT spectrum |

## Repository Sample Grids (`vae-gan-diffusion-demo/gallery/cache/`)

| File | What it shows | Where it is used | Alt text |
| :--- | :--- | :--- | :--- |
| `vae-gan-diffusion-demo/gallery/cache/vae/unconditional_seed0.png` | 8 unconditional β-VAE CIFAR-10 samples (2×4 grid, seed 0) | Samples | 8 unconditional CIFAR-10 samples generated by beta-VAE showing soft blurred textures |
| `vae-gan-diffusion-demo/gallery/cache/wgan/unconditional_seed0.png` | 8 unconditional WGAN-GP CIFAR-10 samples (2×4 grid, seed 0) | Samples | 8 unconditional CIFAR-10 samples generated by WGAN-GP showing collapsed repeated modes |
| `vae-gan-diffusion-demo/gallery/cache/ddpm_raw/dog_seed0.png` | 8 class-conditional DDPM `dog` samples (2×4 grid, 100 DDIM steps, seed 0) | Samples | 8 class-conditional dog CIFAR-10 samples generated by DDPM with 100 DDIM steps |
