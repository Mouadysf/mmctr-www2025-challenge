# Multimodal Embeddings & Sequential CTR Prediction (EReL@MIR · WWW 2025)

[![Framework](https://img.shields.io/badge/Framework-FuxiCTR%20%7C%20PyTorch-orange)](https://github.com/reczoo/FuxiCTR)
[![Dataset](https://img.shields.io/badge/Dataset-MicroLens--1M-blue)](https://erel-mir.github.io/challenge/mmctr-track2/)
[![Validation AUC](https://img.shields.io/badge/Val%20AUC-0.7782-brightgreen)](#results)

End-to-end cascade pipeline for the **EReL@MIR Multimodal CTR Prediction Challenge (Track 2)** at **The Web Conference (WWW 2025)**, authored by **Mouad YESSEF** (Master BDSI, Faculté des Sciences Dhar El Mahraz, Fès).

---

## Architecture Overview

1. **Task 1 — Contrastive Multimodal Representation (`src/task1_contrastive_embeddings.py`)**
   - L2-normalizes and concatenates pre-extracted text (`txt_emb_BERT`, 768-d) and visual (`img_emb_CLIPRN50`, 1024-d) features into a 1792-d representation.
   - Extracts **1,231,108 positive sequential item pairs** (`hist_seq[-1] -> item_id`) exclusively from `train.parquet` to avoid data leakage.
   - Trains a 2-layer MLP projector (`1792 -> 1024 -> 128`, `GELU`, `Dropout=0.1`) for 12 epochs using symmetric **InfoNCE** loss ($\tau = 0.07$).
   - Calibrates output standard deviation to match `item_emb_d128` and writes `item_info.parquet`.

2. **Task 2 — Hybrid `DIN + TransformerEncoder` (`src/DIN_transformer.py`)**
   - Extends **Deep Interest Network (DIN)** with a 2-layer, 4-head **Transformer Encoder** (`GELU`, pre-norm, learned positional embeddings) over the user's interaction history (`max_len=64`).
   - Applies dual target-attention (`DIN_Attention`) across both raw sequence embeddings and Transformer-contextualized representations before feeding into a `[1024, 512, 256]` MLP classifier.

![Architecture Technique MM-CTR WWW 2025](docs/architecture_MM-CTR.jpg)
---

## Results

| Configuration | Validation AUC | Validation Logloss | Gain vs Official Baseline |
| :--- | :---: | :---: | :---: |
| Official Embedding + DIN *(Official Baseline)* | 0.7604 | — | — |
| Our Contrastive Embedding + DIN *(Task 1)* | 0.7642 | 0.4255 | +0.0038 |
| **Our Contrastive Embedding + DIN + Transformer *(Tasks 1 & 2)*** | **0.7782** | **0.4175** | **+0.0178** |

---

## Repository Structure

```text
mmctr-www2025-track2/
├── notebooks/
│   └── mmctr_track2_kaggle.ipynb         # Full documented Kaggle notebook with execution logs
├── src/
│   ├── task1_contrastive_embeddings.py   # InfoNCE multimodal representation learning (Task 1)
│   └── DIN_transformer.py                # Hybrid DIN + TransformerEncoder model (Task 2)
├── config/
│   ├── DIN_base.yaml                     # Ablation config for Task 1 + baseline DIN
│   └── DIN_t2.yaml                       # Full cascade config for Tasks 1 & 2
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Quickstart

1. **Clone the official challenge repository and copy our modules:**
   ```bash
   git clone https://github.com/reczoo/WWW2025_MMCTR_Challenge.git
   cd WWW2025_MMCTR_Challenge
   pip install -r ../requirements.txt
   ```

2. **Generate contrastive multimodal item embeddings (Task 1):**
   ```bash
   python ../src/task1_contrastive_embeddings.py
   ```

3. **Train and evaluate the hybrid DIN + Transformer model (Task 2):**
   ```bash
   cp ../src/DIN_transformer.py src/DIN.py
   cp ../config/DIN_t2.yaml config/
   python run_param_tuner.py --config config/DIN_t2.yaml --gpu 0
   ```
