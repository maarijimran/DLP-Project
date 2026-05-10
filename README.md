# Fake News Detector

A web UI for fake news detection using BERT.  
Supports two models: **Baseline BERT** (frozen encoder) and **Fine-tuned BERT** (last 2 layers unfrozen).

---

## Project Structure

```
fake_news_detector/
├── app.py               ← Flask backend (inference server)
├── requirements.txt     ← Python dependencies
├── models/
│   ├── baseline_bert.pt    ← place your trained model here
│   └── finetuned_bert.pt   ← place your trained model here
└── templates/
    └── index.html       ← Frontend UI
```

---

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Add your model files

Copy your trained `.pt` files into the `models/` folder:

```
models/baseline_bert.pt
models/finetuned_bert.pt
```

> The models must be saved with `torch.save(model.state_dict(), ...)`.

### 3. Run the server

```bash
python app.py
```

Then open your browser at: **http://localhost:5000**

---

## How It Works

1. Enter a **news title** and/or **article body**.
2. Select a model (Baseline or Fine-tuned BERT).
3. Click **Analyze Article** (or press `Ctrl+Enter`).
4. The server:
   - Cleans the text (removes URLs, extra whitespace).
   - Merges title + text: `[TITLE] … [TEXT] …`
   - Tokenizes with `bert-base-uncased` (max_len=256).
   - Runs inference and returns class + confidence scores.
5. Results are shown with an animated confidence bar.

---

## Preprocessing Pipeline

Mirrors the training notebook exactly:

```python
def clean_text(text):
    text = str(text)
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

full_text = '[TITLE] ' + clean_text(title) + ' [TEXT] ' + clean_text(article)
```

---

## Model Architecture

```python
class BertClassifier(nn.Module):
    def __init__(self, freeze_bert=True, unfreeze_last_n=0):
        self.bert       = BertModel.from_pretrained('bert-base-uncased')
        self.dropout    = nn.Dropout(0.3)
        self.classifier = nn.Linear(hidden_size, 2)
```

- **Baseline**: `freeze_bert=True, unfreeze_last_n=0`
- **Fine-tuned**: `freeze_bert=True, unfreeze_last_n=2`

Output classes: `0 → Fake`, `1 → Real`# DLP-Project
