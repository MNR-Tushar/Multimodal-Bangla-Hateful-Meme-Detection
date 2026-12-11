# Multimodal Bangla Hateful Meme Detection

A comparative deep learning framework for detecting hateful Bangla memes by fusing visual and textual features.

> **Thesis:** *A Comparative Deep Learning Framework for Multimodal Bangla Hateful Meme Detection using Cross-Modal Feature Fusion*
> Final Year Design Project (FYDP), Department of CSE, Daffodil International University (DIU)

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)
![Platform](https://img.shields.io/badge/Platform-Kaggle%20GPU-20beff.svg)

---

## Overview

Memes combine an image with overlaid text, and hateful intent often only emerges from the *interaction* of the two. Text-only models miss this: a BanglaBERT text-only baseline reached ~74% accuracy but only ~13% recall on the Hate class in an early experiment, which motivated cross-modal fusion.

This project benchmarks multiple **image encoders** paired with **BanglaBERT** under several **fusion strategies** to find the best configuration for Bangla hateful meme classification.

## Proposed Architecture

![Proposed Architecture](https://user72829.na.imgto.link/public/20261211/e66d9099608666fdd3c02d18-01-proposed-architecture.avif)

## Pipeline

| Stage | Description |
|-------|-------------|
| **Stage 0** | Unimodal baselines (image-only, text-only) |
| **Stage 1** | Late-fusion encoder ranking by validation macro-F1 |
| **Stage 2** | Top encoders × fusion strategies |
| **Stage 3** | Multi-seed evaluation for stability |
| **Stage 4** | Soft-voting ensemble over all runs |

### Image encoders
ResNet50 · ConvNeXt · ViT · Swin · CLIP · SigLIP (extended framework: EVA-CLIP, DINOv2, CLIP ViT-L/14)

### Text encoder
BanglaBERT

### Fusion strategies
Early fusion · Late fusion · Gated fusion · Cross-attention · Bi-directional cross-attention

## Dataset

Binary classification (**Hate / Non-Hate**) with seven hate categories.

| Item | Value |
|------|-------|
| Total images | 4,008 |
| Hate / Non-Hate | 2,614 (65.22%) / 1,394 (34.78%) |
| Split (train / val / test) | 2,805 / 601 / 602 |
| Categories | Others, Gender, Personal Attack, Political, Sports, Religious, Health |

Label ratio is preserved (~65/35) in every split (stratified). The dataset files are in the [`Dataset/`](Dataset) folder.

![Dataset Distribution](https://user72829.na.imgto.link/public/20261211/66f5532365ef0f979acca8be-02-dataset-distribution.avif)

### Sample Memes

![Sample Memes](https://user72829.na.imgto.link/public/20261211/23fa7e5a51fb61917d5630b8-12-sample-memes-seed-287.jpg)

## Training Details

- Differential learning rates (encoder vs. head)
- Class-weighted `CrossEntropyLoss` for imbalance
- Cosine schedule with warmup
- Gradient clipping and mixed precision (AMP)
- Early stopping on validation macro-F1
- Primary metric: **macro-F1** (plus accuracy, precision, recall, AUC)

## Results

Best single configuration on the held-out test set (selected by validation macro-F1):

| Model | Fusion | Accuracy | Macro-F1 |
|-------|--------|----------|----------|
| ViT + BanglaBERT | Early fusion | ~0.806 | ~0.783 |

See the notebook for the full comparison across encoders, fusion strategies, seeds, and the ensemble.

## Repository Structure

```
.
├── Dataset/                                      # Meme images and labels
├── multimodal-bangla-hateful-meme-detection.ipynb # Training & evaluation notebook
└── README.md
```

## Getting Started

### 1. Clone

```bash
git clone https://github.com/MNR-Tushar/Multimodal-Bangla-Hateful-Meme-Detection.git
cd Multimodal-Bangla-Hateful-Meme-Detection
```

### 2. Install dependencies

```bash
pip install torch torchvision transformers timm open_clip_torch \
            scikit-learn pandas numpy matplotlib seaborn pillow tqdm
```

### 3. Run

Open `multimodal-bangla-hateful-meme-detection.ipynb` in Jupyter or upload it to Kaggle (GPU recommended), update the dataset path in the config cell, and run all cells.

## Roadmap

- [ ] Add trained model weights
- [ ] Add inference script / demo for a single meme
- [ ] Explainability (Grad-CAM, attention visualization)

## Author

**Md. Naimur Rahman**
CSE, Daffodil International University
[GitHub](https://github.com/MNR-Tushar) · [LinkedIn](https://www.linkedin.com/in/mdnaimurrahman36)

## Acknowledgements

- **Dr. Md. Ali Hossain**, Supervisor
- **Abdullah Al-Amin**, Co-Supervisor

## License

Add a license of your choice (e.g., MIT) before making this widely reusable.
