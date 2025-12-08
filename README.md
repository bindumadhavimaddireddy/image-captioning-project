# Parameter-Efficient Image Captioning via Adapter-Tuned BLIP

This repository implements a **parameter-efficient image captioning system** using **adapter tuning** on top of the **BLIP (Bootstrapped Language-Image Pretraining)** vision-language model. Instead of fine-tuning all 224M parameters of BLIP, this project trains only **~2.38M adapter parameters (about 1.07%)**, achieving strong captioning performance with significantly lower computational cost.

The project demonstrates that lightweight adapters can effectively specialize large vision-language models for image captioning on modest hardware.

---

## Key Features

- Adapter-tuned BLIP for efficient fine-tuning
- Trains only **2.38M parameters**
- Uses **COCO 2017 validation set (5,000 images)**
- Strong performance on:
  - BLEU
  - METEOR
  - ROUGE-L
  - CIDEr
- 3–4× faster training than full fine-tuning
- Works on **12–16 GB GPUs**

---

## Model Overview

- **Base Model:** BLIP  
  - Vision Encoder: ViT-Base  
  - Text Decoder: BERT-Base  
- **Adapters:**  
  - Inserted into every transformer block  
  - **24 total adapters** (12 in encoder + 12 in decoder)  
- **Adapter Design:**
  - Bottleneck size: 64
  - Activation: GELU
  - Dropout: 0.1
  - Residual connections
  - Near-identity initialization for stable training  

All original BLIP weights are frozen. Only the adapters are trained.

---

## Dataset

- **Dataset:** COCO 2017
- **Subset Used:** 5,000 validation images
- **Captions:** 5 captions per image
- **Split:** 80% train / 20% validation
- **Max Caption Length:** 50 tokens

---

## Training Setup

| Setting | Value |
|--------|-------|
| Epochs | 10 |
| Batch Size | 16 |
| Optimizer | AdamW |
| Learning Rate | 1e-4 |
| LR Schedule | Cosine decay |
| Loss | Cross-Entropy |
| Gradient Clipping | 1.0 |
| GPU Memory | 12–16 GB |

Checkpointing is based on **lowest validation loss**.

---

## Results

### Adapter vs Zero-Shot BLIP

| Metric | Zero-Shot BLIP | BLIP + Adapters |
|--------|----------------|------------------|
| BLEU-1 | 0.704 | 0.785 |
| BLEU-2 | 0.563 | 0.637 |
| BLEU-3 | 0.438 | 0.500 |
| BLEU-4 | 0.334 | 0.387 |
| METEOR | 0.262 | 0.314 |
| ROUGE-L | 0.536 | 0.602 |
| CIDEr | 1.122 | **1.415** |

### Baseline Comparison

| Model | Trainable Params | CIDEr | BLEU-4 | METEOR | ROUGE-L |
|--------|------------------|--------|---------|---------|----------|
| CNN + LSTM | ~12M | 0.576 | 0.207 | 0.189 | 0.464 |
| BLIP (Zero-Shot) | 0 | 1.122 | 0.334 | 0.262 | 0.536 |
| **BLIP + Adapters (Ours)** | **~2.38M** | **1.415** | **0.387** | **0.314** | **0.602** |

---

## Caption Length Analysis

- **Predicted Mean Length:** 10.78 words  
- **Ground Truth Mean Length:** 10.52 words  

This shows the model generates **human-like, well-balanced captions**.

---

## Error Analysis

Common error types:
- Object misclassification (similar objects)
- Under-description of scenes
- Rare hallucinations
- Difficulty with small or occluded objects  

Strengths:
- High accuracy on main subjects
- Fluent and natural language
- Good capture of actions and relationships
- Matches COCO captioning style well

---

## Strengths & Limitations

### Strengths
- Extremely parameter efficient
- Low GPU memory usage
- Faster training
- Stable optimization
- Near state-of-the-art caption quality
- Modular design for easy experimentation

### Limitations
- Struggles with very small or fine-grained objects
- Ambiguous crowded scenes
- Performance depends on BLIP pretraining domain
- Trained on a limited 5K subset

---

### How to Run

You can directly run DLCVPROJECT.ipynb file in google golab with A100 GPU. 