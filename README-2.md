# Pixels to Predictions: DL Vision Challenge

**NYU Deep Learning Spring 2026 — Final Competition**  
**Author:** Mohamed Hassan (`mmh9981@nyu.edu`)  
**Public Leaderboard Score:** 0.65995 | **Rank:** 95/105  

---

## Overview

This repository contains code for the NYU DL Vision Challenge, a visual multiple-choice science question answering task. Given an image (scientific diagram, Punnett square, food web, or passage figure) and a multiple-choice question, the model predicts the correct answer index.

**Key Finding:** Zero-shot prompting with constrained decoding on the base `SmolVLM-500M-Instruct` model outperforms QLoRA fine-tuning on this small dataset (0.626 vs 0.517), due to overfitting with only 3,109 training samples.

---

## Repository Structure

```
├── zeroshot_inference.ipynb      # Final inference notebook (Kaggle)
├── colab_training.ipynb          # QLoRA fine-tuning notebook (Google Colab)
└── README.md                     # This file
```

---

## Requirements

### Inference (Kaggle)
- Kaggle account
- GPU T4 x2 accelerator
- Internet enabled
- Competition dataset: `pixels-to-predictions`

### Training (Google Colab)
- Google account with Google Drive
- Colab T4 GPU runtime
- Kaggle API credentials (`kaggle.json`)

---

## Reproducing the Final Submission (Inference)

### Step 1 — Open the Kaggle Notebook
Go to: https://www.kaggle.com/code/hasmoe2027/zeroshot-inference

### Step 2 — Fork the Notebook
Click **Copy & Edit**

### Step 3 — Add the Competition Dataset
In the right sidebar:
1. Click **+ Add Input**
2. Search for `pixels-to-predictions`
3. Click **Add**

Verify the dataset appears at:
```
/kaggle/input/competitions/pixels-to-predictions/
```

### Step 4 — Set Runtime Options
In the right sidebar under **Session options**:
- **Accelerator:** GPU T4 x2
- **Internet:** ON (required to load the model)

### Step 5 — Run the Notebook
Click **Save Version** → **Save & Run All (Commit)** → **Save**

This runs the notebook as a background job on Kaggle's servers. Runtime: approximately 1.5 hours.

### Step 6 — Download Submission
After the run completes:
1. Go to the **Output** tab
2. Download `submission.csv`

### Step 7 — Submit to Competition
1. Go to the competition page on Kaggle
2. Click **Submit Predictions**
3. Upload `submission.csv`

---

## Reproducing Fine-Tuning (Training)

### Step 1 — Set Up Kaggle API
1. Go to https://www.kaggle.com → Settings → API Tokens → **Create Legacy API Key**
2. Download `kaggle.json`

### Step 2 — Open Google Colab
Go to https://colab.research.google.com → **New Notebook**  
Set runtime: **Runtime** → **Change Runtime Type** → **T4 GPU**

### Step 3 — Mount Google Drive
```python
from google.colab import drive
drive.mount('/content/drive')
```

### Step 4 — Install Kaggle and Download Data
```python
!pip install kaggle
from google.colab import files
files.upload()  # upload kaggle.json
!mkdir -p ~/.kaggle
!cp kaggle.json ~/.kaggle/
!chmod 600 ~/.kaggle/kaggle.json
!kaggle competitions download -c pixels-to-predictions
!unzip -q pixels-to-predictions.zip -d /content/data
```

### Step 5 — Install Dependencies
```python
!pip install transformers==4.57.6 peft==0.18.1 bitsandbytes accelerate pillow
```

### Step 6 — Run Training
Upload and run `colab_training.ipynb`. Training takes approximately 6--8 hours on a T4 GPU.

Key paths used:
```python
CSV_DIR   = Path("/content/data")
DATA_DIR  = Path("/content/data/images")
MODEL_DIR = Path("/content/drive/MyDrive/smolvlm_output_v2")
```

### Step 7 — Push Model to HuggingFace
After training completes, the notebook automatically pushes the LoRA adapter to:
```
https://huggingface.co/hasmoe2027/smolvlm-scienceqa-lora
```

---

## Model Details

| Component | Value |
|-----------|-------|
| Base model | `HuggingFaceTB/SmolVLM-500M-Instruct` |
| LoRA rank | 16 |
| LoRA alpha | 32 |
| LoRA dropout | 0.05 |
| Target modules | `q_proj`, `k_proj`, `v_proj`, `o_proj` |
| Trainable parameters | 1,114,112 (0.22% of total) |
| Training epochs | 5 |
| Learning rate | 1e-4 (cosine decay) |
| Batch size | 2 (grad accum 8, effective 16) |
| Image resolution | 224×224 |

---

## Inference Details

The final submission uses **zero-shot inference** (no fine-tuning) with **constrained decoding**:

1. Build a structured prompt including subject/topic metadata, lecture context, hint, question, and choices in `A. choice` format
2. For genetics/Punnett square questions, prepend: *"Look carefully at the Punnett square. Count the cells showing the trait, divide by total cells."*
3. For science-and-engineering-practices questions, prepend a scope-clarifying instruction
4. Restrict generation vocabulary to only valid answer letter tokens (A, B, C, D, E) using `prefix_allowed_tokens_fn`
5. Select the generated token as the predicted answer

---

## Ablation Results

| Configuration | Leaderboard Score |
|---------------|-------------------|
| Fine-tuned + letter scoring | 0.45271 |
| Fine-tuned + constrained decoding | 0.51710 |
| Base + full choice text scoring | 0.38832 |
| Base + free generation | 0.51710 |
| Base + constrained decoding | 0.62575 |
| Base + few-shot examples | 0.45674 |
| Base + Punnett hint (wrong format) | 0.57344 |
| Base + Punnett hint (correct format) | 0.65000 |
| **Base + question-type hints (final)** | **0.65995** |

---

## Links

- **Inference Notebook (Kaggle):** https://www.kaggle.com/code/hasmoe2027/zeroshot-inference
- **Fine-tuned Model (HuggingFace):** https://huggingface.co/hasmoe2027/smolvlm-scienceqa-lora
- **Competition:** https://www.kaggle.com/competitions/pixels-to-predictions

---

## Acknowledgments

Claude (Anthropic) was used for coding assistance and debugging throughout this project.
