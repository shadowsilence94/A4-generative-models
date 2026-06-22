# Assignment 4: Generative Models (GANs & Diffusion)

This repository contains the code, Jupyter Notebook, and report for Deep Learning Assignment 4. The assignment explores the training dynamics, failure modes (mode collapse), consistency constraints, and noise schedules across three families of generative models: **Generative Adversarial Networks (GANs)**, **Cycle-Consistent GANs (CycleGANs)**, and **Denoising Diffusion Probabilistic Models (DDPMs)**.

---

## 1. Setup & Execution Guide

### Hardware and Backend Compatibility
The code automatically detects the available environment and select the most optimal backend:
*   **Mac Mini M4 (Apple Silicon)**: Utilizes native `mps` (Metal Performance Shaders) for accelerated training. Dataloaders automatically set `num_workers=0` to prevent macOS multi-processing/socket crashes.
*   **Google Colab**: Autodetects environment, mounts Google Drive to `/content/drive` persistently, and utilizes `cuda` acceleration.
*   **AIT Puffer Server**: Runs using `cuda` GPU acceleration or `cpu` fallback.

### CLI Script (`run.py`) Usage
The file `run.py` is a command-line script supporting all training and evaluation tasks:

```bash
# 1. Train Vanilla GAN on MNIST (Normal D LR = 2e-4)
python3 run.py --model gan --dataset mnist --epochs 20 --train

# 2. Train Collapsed GAN on MNIST (Discriminator LR = 6e-4)
python3 run.py --model gan --dataset mnist --epochs 20 --train --lr-d 6e-4

# 3. Train normal CycleGAN on CelebA (20 epochs, lambda_cyc = 10)
python3 run.py --model cyclegan --dataset celeba --epochs 20 --train

# 4. Train ablated CycleGAN on CelebA (10 epochs, lambda_cyc = 0)
python3 run.py --model cyclegan --dataset celeba --epochs 10 --train --lambda-cyc 0

# 5. Test CycleGAN style transfer with your own face (Normal vs Ablated weights)
python3 run.py --model cyclegan --weights saved/cyclegan_celeba_cyc_10.pt --test-image my_face.jpg --lambda-cyc 10
python3 run.py --model cyclegan --weights saved/cyclegan_celeba_cyc_0.pt --test-image my_face.jpg --lambda-cyc 0

# 6. Train DDPM on MNIST with linear schedule
python3 run.py --model ddpm --dataset mnist --epochs 10 --train --schedule linear

# 7. Train DDPM on MNIST with cosine schedule
python3 run.py --model ddpm --dataset mnist --epochs 10 --train --schedule cosine

# 8. Generate 64 DDPM samples
python3 run.py --model ddpm --weights saved/ddpm_mnist_linear.pt --generate --n 64 --schedule linear
python3 run.py --model ddpm --weights saved/ddpm_mnist_cosine.pt --generate --n 64 --schedule cosine
```

---

## 2. Experimental Results

### Exercise 1: GAN Mode Collapse

#### a) Normal GAN Digit Distribution (D LR = 2e-4)
After training for 20 epochs, 1000 generated images were classified using a pretrained CNN MNIST classifier (trained on-the-fly to $>98\%$ accuracy).

| Digit | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| **Count (out of 1000)** | 34 | 211 | 110 | 107 | 65 | 89 | 55 | 98 | 101 | 130 |

*Observations*: All 10 digits are covered, so no mode collapse occurred. The distribution isn't perfectly flat (digits 1 and 7 are generated most often, while digit 8 is generated the least), which is normal for vanilla GANs.

#### b) Collapsed GAN Digit Distribution (D LR = 6e-4)
I intentionally induced mode collapse by tripling the Discriminator's learning rate to `6e-4`.

| Digit | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| **Count (out of 1000)** | 75 | 148 | 48 | 88 | 96 | 57 | 52 | 105 | 161 | 170 |

*Observations*: Visual quality completely broke down into noisy, repetitive lines. While the classifier still categorizes them due to noise, digits 2, 5, and 8 had very low representation and are visually indistinguishable.

#### c) Mode Collapse Mitigation Techniques
1. **Wasserstein GAN (WGAN)**: Uses Earth Mover's Distance with a 1-Lipschitz constraint (via weight clipping or gradient penalty) to provide smooth, non-saturating gradients even when the discriminator is strong.
2. **Minibatch Discrimination**: Let's the discriminator compare samples in a batch. If the generator starts repeating the same output, the discriminator flags it as fake, forcing diversity.

---

### Exercise 2: CycleGAN Ablation — Cycle Consistency Loss

I re-trained the CycleGAN translation network with cycle consistency disabled (`LAMBDA_CYC = 0`) for 10 epochs and compared it to the default setup (`LAMBDA_CYC = 10`).

| Setting | Visual Quality | Face Structure Preserved? | Notes |
|---|---|---|---|
| **$\lambda_{cyc} = 10$ (Default)** | High-quality, localized hair changes. | Yes | Identity and layout are preserved cleanly. |
| **$\lambda_{cyc} = 0$ (Ablated)** | Poor quality, splotches and bleeding. | No | Distorted faces; identity is lost. |

*Why does removing cycle consistency cause G to "cheat"?*
Without cycle loss, there is no constraint to make sure the model can reconstruct the original image back. G only needs to fool the discriminator into thinking the output looks like the target domain, so it cheats by ignoring the input face details and outputting a generic blonde/dark face.

---

### Exercise 3: Style Transfer on Your Own Face

I tested both trained models on the provided face photo (`my_face.jpg`).

#### Structure Preservation & Loss Terms
*   **Observations**: With $\lambda_{cyc} = 10$, hair color shifted while the face, skin, shirt, and background were preserved. With $\lambda_{cyc} = 0$, the face warped and color bled.
*   **Role of Loss Terms**:
    *   **Cycle Consistency Loss ($\mathcal{L}_{cyc}$)**: Kept the face geometry and layout intact.
    *   **Identity Loss ($\mathcal{L}_{idt}$)**: Preserved skin tone and blue shirt colors.
    *   **Adversarial Loss ($\mathcal{L}_{adv}$)**: Handled the hair color swap.

#### Out-of-Distribution Generalization
For inputs that deviate from CelebA's front-facing, studio-lit images, the model would fail to locate hair boundaries, causing color bleeding and background artifacts. My photo was front-facing and clean, so it worked well, with only minor background bleeding.

---

### Exercise 4: DDPM Noise Schedule Ablation

#### a) Noise Schedule Comparison Plot ($\bar{\alpha}_t$ curves)
The $\bar{\alpha}_t$ curve represents signal retention over timesteps $t \in [0, 1000]$.

*   **Linear Schedule**: $\beta_t$ increases linearly, causing $\bar{\alpha}_t$ to drop rapidly at the start. By $t=200$, most of the image details are already destroyed.
*   **Cosine Schedule**: Retains signal much longer. $\bar{\alpha}_t$ decays smoothly, keeping signal retention above 0.5 until roughly $t=400$, providing a richer training signal during the middle timesteps.

#### b) Quantitative & Qualitative Comparison

| Schedule | Loss at Epoch 10 | Visual Quality (1–5) | Notes |
|---|---|---|---|
| **Linear** | **0.0259** | 3.5 / 5.0 | Denoises digits successfully but suffers from random background noise and thinner lines. |
| **Cosine** | **0.0438** | **4.5 / 5.0** | Produces thicker, cleaner digit contours with much lower background speckle. |

*Why does cosine perform better?*
In the linear schedule, $\bar{\alpha}_t$ drops too fast, so the model mostly trains on pure noise after $t=200$. The cosine schedule decays gradually (staying above 0.5 until $t=400$), keeping more structure in the intermediate steps for the network to learn.

---

## 3. Visualizations

### GAN Results
| Normal GAN Digit Distribution (Ex 1a) | Collapsed GAN Digit Distribution (Ex 1b) |
|:---:|:---:|
| ![Normal Distribution](figures/gan_mode_distribution.png) | ![Collapsed Distribution](figures/gan_mode_distribution_collapsed.png) |
| **Normal Generated MNIST Grid** | **Collapsed Generated MNIST Grid** |
| ![Normal Grid](figures/gan_generated_grid.png) | ![Collapsed Grid](figures/gan_generated_grid_collapsed.png) |

### CycleGAN Results
| Own Face Style Transfer ($\lambda_{cyc}=10$) | Own Face Style Transfer ($\lambda_{cyc}=0$) |
|:---:|:---:|
| ![Own Face Normal](figures/own_face_transfer_cyc_10.png) | ![Own Face Ablated](figures/own_face_transfer_cyc_0.png) |

### DDPM Results
| Noise Schedule $\bar{\alpha}_t$ Comparison (Ex 4b) |
|:---:|
| ![Schedule Comparison](figures/noise_schedule_comparison.png) |
| **Linear Schedule Denoising Trajectory** |
| ![Linear Trajectory](figures/ddpm_denoising_trajectory_linear.png) |
| **Cosine Schedule Denoising Trajectory** |
| ![Cosine Trajectory](figures/ddpm_denoising_trajectory_cosine.png) |
| **Linear Generated Samples Grid** | **Cosine Generated Samples Grid** |
| ![Linear Samples](figures/ddpm_generated_samples_linear.png) | ![Cosine Samples](figures/ddpm_generated_samples_cosine.png) |

---

## 4. Discussion: Choosing the Right Architecture

*   **GAN**: Best for real-time systems where speed is critical and training instability or minor mode collapse is acceptable (e.g., fast avatar generation).
*   **CycleGAN**: Best for unpaired style translation tasks (e.g., photo-to-painting, day-to-night conversions) where paired datasets are unavailable.
*   **Diffusion (DDPM)**: Best for high-fidelity, diverse image synthesis where quality is more important than generation speed (e.g., medical imaging, text-to-image art).
