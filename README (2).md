# Auto Tagging Support Tickets Using LLM

A machine learning project that automatically classifies support tickets into emotion categories using Large Language Models (LLMs). The project compares three approaches: **Zero-Shot**, **Few-Shot**, and **Fine-Tuned** classification.

---

## 📁 Project Structure

```
├── Auto_Tagging_Support_Tickets_Using_LLM.ipynb   # Main notebook (Zero-Shot & Few-Shot)
├── fine-tuning-autotagging-system-distilbert.ipynb # Fine-Tuning notebook (DistilBERT)
├── Emotion_classify_Data.csv                        # Raw dataset
├── Emotion_cleaned.csv                              # Preprocessed dataset
├── zero_shot_sample_results.csv                     # Zero-Shot predictions
├── few_shot_improved_results.csv                    # Few-Shot predictions
└── fine_tuned_results.csv                           # Fine-Tuned predictions
```

---

## 📊 Dataset

- **Source:** Emotion classification dataset
- **Total rows:** 5,938
- **Columns:** `Comment` (text), `Emotion` (label)
- **Classes:** `anger`, `fear`, `joy`
- **Class distribution:** Nearly balanced (~33% each)

---

## 🔧 Preprocessing Steps

The following preprocessing was applied to prepare data for LLM-based classification:

| Step | Description |
|------|-------------|
| Null check | Verified 0 missing values |
| Duplicate removal | Removed duplicate rows |
| Lowercase check | Verified all text is lowercase |
| Label encoding | `anger=0`, `fear=1`, `joy=2` |
| Class imbalance check | Confirmed balanced distribution |
| Short text removal | Removed rows with < 20 characters |
| Whitespace strip | Cleaned extra whitespace |

> **Note:** Stemming, stopword removal, and TF-IDF were intentionally skipped as LLMs work better with natural text.

---

## 🤖 Approaches

### 1. Zero-Shot Classification
- **Model:** `llama-3.1-8b-instant` via Groq API
- **Method:** Direct classification without any examples
- **Prompt:** Task description + output format only
- **Sample size:** 100 randomly selected rows

### 2. Few-Shot Classification
- **Model:** `llama-3.1-8b-instant` via Groq API
- **Method:** 3 examples per class (9 total) provided in prompt
- **Examples:** Real examples from the dataset
- **Sample size:** Same 100 rows for fair comparison

### 3. Fine-Tuned Classification (DistilBERT)
- **Model:** `distilbert-base-uncased` from Hugging Face
- **Platform:** Kaggle (GPU T4)
- **Training:** 3 epochs, batch size 16, learning rate 2e-5
- **Split:** 80% train (4,700 rows) / 20% test (1,175 rows)

---

## 📈 Results

### Performance Comparison

| Method | Accuracy | Macro F1 |
|--------|----------|----------|
| Zero-Shot | 60.61% | 59.68% |
| Few-Shot | 42.86% | 36.38% |
| **Fine-Tuned (DistilBERT)** | **96.68%** | **96.69%** |

### Fine-Tuned Per-Class Results

| Class | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| anger | 0.94 | 0.98 | 0.96 | 396 |
| fear | 0.96 | 0.97 | 0.97 | 384 |
| joy | 1.00 | 0.95 | 0.98 | 395 |

### Key Findings
- Fine-tuning improved accuracy by **+36.07%** over zero-shot
- Few-shot performed lower than zero-shot (42.86% vs 60.61%) — model struggled with example format
- Zero-Shot was better than Few-Shot by **17.75%** accuracy
- Fine-tuned model achieved **96.69% macro F1** across all 3 classes
- Model outputs **Top 3 most probable tags** per ticket with confidence scores

---

## 🚀 Setup & Installation

### For Main Notebook (Google Colab)

```bash
pip install groq
```

```python
from google.colab import drive
drive.mount('/content/drive')
```

### For Fine-Tuning Notebook (Kaggle)

```bash
pip install transformers
```

---

## 💻 Usage

### Zero-Shot / Few-Shot (Groq API)

```python
from groq import Groq

client = Groq(api_key="your-api-key-here")

def classify_emotion(text):
    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        max_tokens=150,
        messages=[
            {
                "role": "system",
                "content": "You are an emotion classifier. Only classify into: anger, fear, joy. Always return a valid JSON array only."
            },
            {
                "role": "user",
                "content": f"""Classify this text into top 3 emotions with confidence scores.

Text: "{text}"

Return ONLY this JSON format:
[
  {{"tag": "anger", "confidence": 0.00}},
  {{"tag": "fear",  "confidence": 0.00}},
  {{"tag": "joy",   "confidence": 0.00}}
]"""
            }
        ]
    )
    return response.choices[0].message.content
```

### Fine-Tuning (DistilBERT)

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

model_name = "distilbert-base-uncased"
tokenizer  = AutoTokenizer.from_pretrained(model_name)
model      = AutoModelForSequenceClassification.from_pretrained(
                model_name, num_labels=3)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model  = model.to(device)
```

---

## 📦 Requirements

### Main Notebook
```
groq
pandas
scikit-learn
matplotlib
seaborn
```

### Fine-Tuning Notebook
```
transformers
torch
pandas
scikit-learn
matplotlib
seaborn
```

---

## 🔑 API Keys

- **Groq API Key:** Get from [console.groq.com](https://console.groq.com)
- **Hugging Face Token (optional):** Get from [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)

> ⚠️ **Important:** Never commit API keys to version control. Use environment variables or secret managers.

---

## 📝 Output Format

Each ticket returns **Top 3 most probable tags** with confidence scores:

```json
[
  {"tag": "anger", "confidence": 0.85},
  {"tag": "fear",  "confidence": 0.10},
  {"tag": "joy",   "confidence": 0.05}
]
```

---

## 🏗️ Architecture

```
Raw Dataset (5,938 rows)
        ↓
Preprocessing (clean, encode, split)
        ↓
┌───────────────┬───────────────┬─────────────────┐
│  Zero-Shot    │  Few-Shot     │  Fine-Tuning    │
│  LLaMA 3.1   │  LLaMA 3.3   │  DistilBERT     │
│  (Groq API)  │  (Groq API)  │  (Kaggle GPU)   │
└───────────────┴───────────────┴─────────────────┘
        ↓
Evaluation (Accuracy, F1, Confusion Matrix)
        ↓
Top 3 Tags per Ticket
```

---

## 👤 Author

**Muhammad Abdullah Khan**
