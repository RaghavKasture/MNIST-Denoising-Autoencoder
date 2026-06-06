# Denoising Autoencoder for MNIST

A convolutional autoencoder trained to remove Gaussian noise from MNIST handwritten digit images.

---

## Overview

The model takes a noisy version of an MNIST image as input and learns to reconstruct the clean original. Gaussian noise at a factor of 1.0 is applied during training, which substantially corrupts the images, making this a meaningful denoising task.

---

## Model Architecture

A fully convolutional encoder-decoder with BatchNorm throughout.

**Encoder** — compresses the input into a compact latent representation:
| Layer | Details |
|---|---|
| Conv2d | 1 → 32 channels, 3×3, stride 2, padding 1 |
| BatchNorm2d + ReLU | |
| Conv2d | 32 → 64 channels, 3×3, stride 2, padding 1 |
| BatchNorm2d + ReLU | |

**Decoder** — reconstructs the clean image from the latent representation:
| Layer | Details |
|---|---|
| ConvTranspose2d | 64 → 32 channels, 3×3, stride 2 |
| BatchNorm2d + ReLU | |
| ConvTranspose2d | 32 → 1 channel, 3×3, stride 2 |
| Sigmoid | Output in [0, 1] |

Input and output are both 1×28×28.

---

## Training

| Setting | Value |
|---|---|
| Dataset | MNIST (60k train / 10k test) |
| Noise | Gaussian, factor = 1.0 |
| Loss | MSE (noisy input → clean target) |
| Optimizer | Adam, lr=1e-4 |
| Batch size | 64 |
| Epochs | 15 |

Reconstructions are visualized at epoch 1 and every 5 epochs during training, showing the original, noisy, and denoised images side by side.

---

## Dataset

MNIST is downloaded automatically via `torchvision.datasets.MNIST` on first run — no manual setup needed.

---

## Setup

```bash
pip install -r requirements.txt
```

---

## References

- LeCun et al., [Gradient-Based Learning Applied to Document Recognition](http://yann.lecun.com/exdb/publis/pdf/lecun-98.pdf), 1998
- Vincent et al., [Extracting and Composing Robust Features with Denoising Autoencoders](https://www.cs.toronto.edu/~larocheh/publications/icml-2008-denoising-autoencoders.pdf), ICML 2008
