# An End-to-End Multi-View Contrastive Clustering Framework for Unsupervised Seismic Facies Analysis

## Overview

This directory contains the PyTorch source code for the **Multi-View Contrastive Clustering (MVCC)** framework for unsupervised 3D seismic facies analysis.

The pipeline integrates:
1. Multi-view orthogonal slicing along inline, crossline, and time axes ($5$ adjacent slices per view, $32 \times 32$ patches, $10$ seismic attributes).
2. Correlation-Aware Attribute Masking (CAM) with a learnable attribute correlation matrix.
3. Dual-stage feature extraction using SE-weighted depthwise separable convolutions, StarBlocks, anisotropic Gaussian spatial attention, and Global-Local 2D Selective Scan (GLSS2D) modules.
4. Cross-view Transformer fusion and two-stage training (contrastive pre-training with False-Negative Cancellation followed by end-to-end joint contrastive and Deep Embedded Clustering optimization).

![MVCC Architecture](../model2.png)

![Dual-Stage Encoder](../encoder.png)

## Directory Structure

```text
Seismic-EtE-main/
├── data/                         # Raw 3D seismic attribute .dat volumes (10 files)
└── mainCode/
    ├── Predata/
    │   └── Predata.py            # Generates axis-sliced memory-mapped .dat files
    └── Model/
        ├── model.py              # Core MVCC network (CAM, StarBlock, GLSS2D, Transformer fusion, DEC head)
        ├── PreTrain.py           # Stage 1: Contrastive pre-training (50 epochs)
        ├── EteTrain.py           # Stage 2: End-to-end joint contrastive & DEC training (50 epochs)
        └── plot.py               # Full-section inference and seismic facies overlay visualization
```

## Installation

```bash
pip install torch torchvision numpy scipy matplotlib tqdm kmeans-pytorch

# Optional GPU acceleration for GLSS2D (falls back to pure PyTorch if omitted)
pip install causal-conv1d>=1.2.0
pip install mamba-ssm
```

## Usage

```bash
# Step 1: Slice 3D attribute volumes along inline, crossline, and time axes
cd mainCode/Predata
python Predata.py

# Step 2: Contrastive pre-training (50 epochs)
cd ../Model
python PreTrain.py

# Step 3: End-to-end joint contrastive + DEC clustering (50 epochs)
python EteTrain.py

# Step 4: Full-map inference and visualization
python plot.py
```
