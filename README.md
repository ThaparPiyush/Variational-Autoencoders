# Assignment 3 - Variational Autoencoders (VAEs)

**Course:** DS552 - Generative AI  
**Module:** 3 - Variational Autoencoders

---

## Overview

This assignment explores Variational Autoencoders (VAEs), a powerful generative model that combines deep learning with probabilistic inference. VAEs learn to encode data into a probabilistic latent space, enabling both reconstruction and generation of new data.

---

## Files in This Directory

| File | Description |
|------|-------------|
| `Assignment_3_Coding.ipynb` | Main assignment notebook with theory + coding tasks |
| `030---Module-3---Variational-Autoencoders-2.pdf` | Course lecture notes on VAEs |
| `031 - module3_variational_autoencoder.ipynb` | Example VAE implementation (reference) |
| `032---Assignment-3---Variational-Autoencoders.pdf` | Assignment instructions |
| `data/` | Datasets folder (CIFAR-10, CelebA, etc.) |

---

## Jupyter Notebook Contents

### `Assignment_3_Coding.ipynb`

The notebook is organized into two main parts:

---

### Part 1: Theory Questions

Four comprehensive answers to fundamental VAE concepts:

| Question | Topic |
|----------|-------|
| **Q1** | Why is KL Divergence important in the VAE loss function? |
| **Q2** | How does the reparameterization trick enable backpropagation? |
| **Q3** | Why use a probabilistic latent space instead of fixed? |
| **Q4** | What role does KL Divergence play in ensuring smooth latent space? |

---

### Part 2: Coding Tasks

#### Task 1: Convolutional VAE on CIFAR-10
- **Objective:** Compare FC-VAE vs Conv-VAE architectures
- **Dataset:** CIFAR-10 (50,000 training images, 32×32×3)
- **Models Implemented:**
  - Fully Connected VAE (FC-VAE) - ~3.5M parameters
  - Convolutional VAE (Conv-VAE) - ~4.5M parameters with LeakyReLU, BatchNorm
- **Key Features:**
  - KL annealing (β warmup over 10 epochs)
  - Learning rate scheduling (ReduceLROnPlateau)
  - Weight decay regularization

**Results:**
| Model | Train Loss | Test Loss |
|-------|------------|-----------|
| FC-VAE | 1819.04 | 1825.83 |
| Conv-VAE | 1804.13 | 1807.25 |

---

#### Task 2: Latent Space Interpolation
- **Objective:** Demonstrate smooth transitions between images in latent space
- **Interpolations Performed:**
  - Cat → Dog (cross-class)
  - Car → Plane (cross-class)
  - Cat → Cat (within-class)
  - 2D Grid interpolation (4 corners)
- **Key Finding:** Smooth interpolations validate that KL Divergence creates a continuous, well-structured latent space

---

#### Task 3: VAE on CelebA Dataset
- **Objective:** Train VAE on celebrity face images and explore latent space
- **Dataset:** CelebA (202,599 face images, using 45,000 subset)
- **Model:** CelebA_VAE with 256-dimensional latent space
- **Stability Features:**
  - logvar clamping [-10, 10]
  - Gradient clipping (max_norm=5.0)
  - KL annealing over 10 epochs
- **Explorations:**
  - Random face generation
  - Face reconstruction
  - Latent space region sampling
  - Dimension traversal

**Results:**
| Metric | Final Value |
|--------|-------------|
| Total Loss | 6334.46 |
| Reconstruction Loss | 6173.80 |
| KL Divergence | 160.66 |

---

## Hyperparameters Used

| Parameter | CIFAR-10 | CelebA |
|-----------|----------|--------|
| Learning Rate | 5e-4 | 5e-4 |
| Beta (β) | 0.8 | 1.0 |
| KL Warmup Epochs | 10 | 10 |
| Total Epochs | 80 | 30 |
| Latent Dimension | 128 | 256 |
| Batch Size | 128 | 64 |
| Weight Decay | 1e-5 | 1e-5 |

---

## Key Concepts Demonstrated

### VAE Loss Function
```
L_VAE = L_reconstruction + β × D_KL(q(z|x) || p(z))
```

### Reparameterization Trick
```python
z = μ + σ × ε,  where ε ~ N(0, 1)
```

### KL Divergence (Gaussian)
```
D_KL = -0.5 × Σ(1 + log(σ²) - μ² - σ²)
```

---

## How to Run

1. **Install Dependencies:**
   ```bash
   pip install torch torchvision matplotlib numpy tqdm
   ```

2. **Open the Notebook:**
   ```bash
   jupyter notebook Assignment_3_Coding.ipynb
   ```

3. **Run All Cells:**
   - Theory questions are in markdown cells at the top
   - Task 1 trains on CIFAR-10 (~3 hours for 80 epochs with GPU)
   - Task 2 performs interpolation (fast, uses trained models)
   - Task 3 trains on CelebA (~15 minutes for 30 epochs with GPU)

---

## Requirements

- Python 3.8+
- PyTorch 1.9+
- torchvision
- matplotlib
- numpy
- tqdm
- CUDA (recommended for faster training)

---

## Key Takeaways

1. **Conv-VAE > FC-VAE:** Convolutional architecture preserves spatial information, achieving ~15 points lower loss
2. **KL Annealing:** Gradual β increase prevents posterior collapse and improves training stability
3. **Smooth Latent Space:** KL Divergence creates continuous representations enabling meaningful interpolation
4. **Stability Matters:** For complex data (faces), logvar clamping and gradient clipping are essential
5. **Trade-off:** Lower β = better reconstruction, Higher β = smoother latent space

---

## References

- Kingma & Welling (2014). "Auto-Encoding Variational Bayes"
- Course Materials: Module 3 - Variational Autoencoders
- CIFAR-10 Dataset: https://www.cs.toronto.edu/~kriz/cifar.html
- CelebA Dataset: http://mmlab.ie.cuhk.edu.hk/projects/CelebA.html
