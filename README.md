# Hierarchically Localizable Watermarking for Vision Transformer Models towards Traceable Copyright Protection

> ⚠️ **Anonymous Repository for Double-Blind Peer Review**
> This repository contains the official PyTorch implementation for our paper. To maintain anonymity during the review process, all author and institution information has been removed.

---

## 📖 Introduction

Vision Transformer (ViT) models have become integral to modern visual recognition systems, but their high training costs make them vulnerable to unauthorized copying and component-level reuse. **LocMark** is a hierarchically localizable watermarking framework. It uniquely combines **Sub-manifold Steganography (子流形局部切片隐写)** and a **Saliency-Weighted Embedding Mechanism (SWEM, 显著性加权嵌入机制)** to achieve both robust ownership verification and precise layer-level traceability.

### ✨ Core Features 
- **Zero-padding Hard Mask (零填充硬掩码):** Ensures orthogonal decoupling between the watermark and the main visual task, achieving state-of-the-art fidelity (e.g., 88.52% Acc on CIFAR-100).
- **SWEM Mechanism (SWEM 机制):** Adaptively anchors watermark energy to high-magnitude weights, preventing capacity collapse under extreme adaptive magnitude pruning (up to 90% parameters removed).
- **Hierarchical Localization (层次定位):** A multi-task holographic decoder that recovers 64-bit copyright information and precisely predicts the source Layer ID (100% Loc Acc) even under Layer-Stealing or Permutation attacks.

---

## 🛠️ Environment Setup

We recommend using Python 3.8+ and PyTorch 2.0+. To install the required dependencies:

```bash
pip install -r requirements.txt