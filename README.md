# Seismic-MVCC

**Open-source multi-view representation learning for unsupervised seismic facies analysis.**

Seismic-MVCC is a PyTorch framework for learning seismic facies representations with little or no dense annotation. It is designed to make seismic interpretation research more reproducible and accessible, particularly in settings where labeled seismic data are expensive, scarce, or proprietary.

The framework combines multi-view contrastive learning, deep embedded clustering, lightweight StarBlocks, and global-local state-space modeling to capture both local geological structures and long-range stratigraphic dependencies.

## Why Seismic-MVCC?

Seismic interpretation presents a difficult open-source machine-learning problem: seismic volumes are large, dense annotations require domain experts, and many industrial datasets and workflows are proprietary.

Seismic-MVCC aims to provide a reproducible open implementation for researchers working on:

* unsupervised seismic facies analysis;
* representation learning for seismic data;
* annotation-efficient geological interpretation;
* multi-view and contrastive learning;
* state-space models for scientific imaging;
* reproducible benchmarking of seismic ML methods.

## Core Components

* **Multi-View Contrastive Clustering (MVCC)** — learns consistent seismic representations from multiple transformed views.
* **StarBlock Feature Extraction** — lightweight local geological feature modeling.
* **GLSS2D** — global-local state-space modeling for long-range stratigraphic dependencies.
* **Deep Embedded Clustering (DEC)** — progressively aligns learned features with facies clusters.
* **End-to-End Training** — representation learning and clustering are optimized within a unified pipeline.
* **Full-Section Inference** — produces full seismic facies maps and visualization results.

## Project Goal

Our longer-term goal is to turn Seismic-MVCC from a research implementation into a reusable open-source toolkit for seismic representation learning, including reproducible experiments, standardized evaluation, tests, documentation, benchmark configurations, and extensible training/inference interfaces.


# An End-to-End Multi-View Unsupervised Contrastive Learning Framework for Seismic Facies Analysis

## 📖 Overview

Unsupervised seismic facies analysis efficiently characterizes lateral reservoir distributions without the need for extensive annotations. However, existing methods often lack physically-informed architectures, resulting in inadequate reservoir representation and struggling to finely delineate complex sedimentary boundaries.

To address this, we propose an end-to-end unsupervised Multi-View Contrastive Clustering (MVCC) framework. Driven by the massive data volumes typical of seismic exploration, our designed feature extractor synergizes **lightweight StarBlocks** with a **Global-Local State Space module (GLSS2D)** to model long-range stratigraphic dependencies. Ultimately, by integrating spatial translation contrastive learning and Deep Embedded Clustering (DEC), the framework achieves the progressive alignment of the feature space and classification boundaries.

![模型图](https://github.com/Wangzq-A/Seismic-MVCC/blob/main/model2.png)
![encoder](https://github.com/Wangzq-A/Seismic-MVCC/blob/main/encoder.png)
## 🗂️ Repository Structure

```
├── model.py      # Core network architectures (SeismicStarViT, GLSS2D, CAM, etc.)
├── train.py      # Data loading, Contrastive + DEC joint training engine
├── plot.py       # Full-map inference and facies overlay visualization
└── README.md     # Project documentation
```



## ⚙️ Installation & Dependencies

Ensure you have Python 3.12+ and PyTorch 2.8+ installed.

```
# Core dependencies
pip install torch torchvision numpy scipy matplotlib tqdm

# (Recommended) Install Mamba for fast State Space Modeling
# If not installed, the code will automatically fallback to a standard PyTorch implementation (slower).
pip install causal-conv1d>=1.2.0
pip install mamba-ssm
```

🚀 Usage
Run in order
```
python Seismic-EtE-main/mainCode/Model/Predata.py
```
```
python Seismic-EtE-main/mainCode/Model/Pretrain.py
```
```
python Seismic-EtE-main/mainCode/Model/Etetrain.py
```
```
python Seismic-EtE-main/mainCode/Model/plot.py
```
