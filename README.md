# Seismic-MVCC

Official PyTorch implementation of:

**An End-to-End Multi-View Contrastive Clustering Framework for Unsupervised Seismic Facies Analysis**

Zhiqiang Wang, Chengyun Song*, Long Han, Yaojun Wang

## Overview

Unsupervised seismic facies analysis characterizes lateral depositional variations directly from 3D seismic attributes without labeled training data. Existing unsupervised methods often inspect isolated traces or small local neighborhoods, missing broader structural context, or apply 3D convolutions to local 3D patches at high computational and memory cost. Furthermore, two-stage workflows that decouple feature extraction from post-hoc clustering can produce embeddings poorly aligned with cluster boundaries.

To address these limitations, we propose an end-to-end **Multi-View Contrastive Clustering (MVCC)** framework:

- **Multi-View Orthogonal Input Representation**: Extracts orthogonal inline, crossline, and time-slice patches ($32 \times 32$, with $2r_s + 1 = 5$ adjacent slices at $r_s = 2$) across $C = 10$ seismic attributes, preserving 3D structural information while avoiding dense 3D volumetric convolutions.
- **Correlation-Aware Attribute Masking (CAM)**: Learns an adaptive attribute correlation matrix to suppress redundant seismic attributes during training and encourage balanced multi-attribute representations.
- **StarBlock and GLSS2D Feature Encoding**: Combines Squeeze-and-Excitation (SE) channel recalibration, StarBlock local structural modeling, anisotropic Gaussian spatial attention, and Global-Local 2D Selective Scan (GLSS2D) state-space blocks to capture both local reflection details and broad spatial context with linear sequence complexity.
- **Cross-View Transformer Fusion**: Uses a Transformer decoder to fuse vertical inline/crossline context with central time-slice tokens.
- **Two-Stage End-to-End Contrastive Clustering**: Performs 50 epochs of spatial-translation contrastive pre-training with False-Negative Cancellation (FNC), followed by K-means cluster initialization and 50 epochs of joint contrastive learning, Deep Embedded Clustering (DEC), and entropy regularization.

![MVCC Architecture](./model2.png)

![Dual-Stage Encoder](./encoder.png)

## Repository Structure

```text
Seismic-MVCC/
├── model2.png                                  # Overall MVCC framework diagram
├── encoder.png                                 # Dual-stage encoder diagram
├── README.md                                   # Project documentation
└── Seismic-EtE-main/
    ├── data/                                   # Place the 10 raw 3D seismic attribute (.dat) volumes here
    ├── readme.md                               # Module-level documentation
    └── mainCode/
        ├── Predata/
        │   └── Predata.py                      # Slice raw 3D volumes along inline, crossline, and time axes
        └── Model/
            ├── model.py                        # Core architecture (CAM, StarBlock, GLSS2D, Transformer fusion, DEC head)
            ├── PreTrain.py                     # Stage 1: Contrastive pre-training with FNC (50 epochs)
            ├── EteTrain.py                     # Stage 2: K-means initialization + joint contrastive & DEC training (50 epochs)
            └── plot.py                         # Full-section inference (stride = 1) and facies overlay plotting
```

## Installation & Dependencies

Python 3.10+ and PyTorch 2.0+ (with CUDA recommended) are required. Experiments in the paper were conducted on a single NVIDIA Tesla V100 GPU (~7.0 GB peak memory, ~2 h total training time on the Waka-3D survey).

```bash
# Core dependencies
pip install torch torchvision numpy scipy matplotlib tqdm kmeans-pytorch

# Optional (recommended on CUDA GPUs for fast selective scan)
# If mamba-ssm is not installed, model.py automatically falls back to a pure PyTorch SS2D implementation.
pip install causal-conv1d>=1.2.0
pip install mamba-ssm
```

## Data Preparation

Place the 10 float32 binary seismic attribute volumes (shape `576 x 1767 x 21` for the Waka-3D Canterbury Basin benchmark) in `Seismic-EtE-main/data/` as `.dat` files, then run the axis-slicing preprocessor:

```bash
cd Seismic-EtE-main/mainCode/Predata
python Predata.py
```

This generates memory-mapped slice files under `Seismic-EtE-main/mainCode/Predata/combined_3d_by_axis/` (`axis_0`, `axis_1`, and `axis_2`).

## Usage

Run the training and inference scripts sequentially from `Seismic-EtE-main/mainCode/Model`:

```bash
cd Seismic-EtE-main/mainCode/Model

# 1. Stage 1: Contrastive pre-training (50 epochs, saves ./checkpoints/model_SM_2.pth)
python PreTrain.py

# 2. Stage 2: K-means initialization + end-to-end contrastive & DEC fine-tuning (50 epochs, saves ./checkpoints/model_DEC_final.pth)
python EteTrain.py

# 3. Full-map inference (stride = 1) and facies overlay visualization (saves ./outputs/paper_overlay_ETE.png)
python plot.py
```

## Key Hyperparameters (Paper Defaults)

| Stage / Module | Parameter | Value |
| :--- | :--- | :--- |
| Input Volume (Waka-3D) | Dimensions ($N_{il} \times N_{xl} \times N_t$, $C$) | $1767 \times 576 \times 21$, $C = 10$ |
| Multi-View Slicing | Patch size / adjacent slices ($r_s = 2$) | $32 \times 32$ / $5$ slices per view |
| CAM | Embedding dim $d$, threshold $\tau$, slope $\beta$, decay $\lambda_{\text{decay}}$ | $16$, $0.85$, $20.0$, $0.2$ |
| Stage 1 (`PreTrain.py`) | Epochs, batch size, optimizer, LR | $50$, $256$, AdamW, $3\times 10^{-4}$ (cosine) |
| Stage 2 (`EteTrain.py`) | Epochs, clusters $K$, encoder LR / center LR, $\alpha_{\text{clu}}$, $\lambda_{\text{ent}}$ | $50$, $4$, $1\times 10^{-5}$ / $1\times 10^{-4}$, $15.0$, $0.1$ |
| Training / Inference Stride | Sampling interval | $4$ (training) / $1$ (inference) |
