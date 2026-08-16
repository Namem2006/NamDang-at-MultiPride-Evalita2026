# NamDang at MultiPRIDE@EVALITA 2026

[![Paper](https://img.shields.io/badge/Paper-CEUR--WS-b31b1b.svg)](https://ceur-ws.org/Vol-4195/3.pdf)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![Transformers](https://img.shields.io/badge/Hugging%20Face-Transformers-FFD21E.svg)](https://huggingface.co/docs/transformers/)

Official implementation of **“NamDang at MultiPride@EVALITA 2026: Multilingual Classification of Reclaimed Language in LGBTQ+ Discourse using Transformer-based Models”** by Nam Dang, Vo Tuan Kiet, and Dang Van Thin.

The system addresses **Task A** of the [MultiPRIDE shared task at EVALITA 2026](https://multipride-evalita.github.io/): binary classification of LGBTQ+ slur usage as either **non-reclaimed** (`0`) or **reclaimed** (`1`) in English, Spanish, and Italian social-media text.

> **Content warning:** the dataset and examples used by this project contain slurs and potentially offensive language. They are included solely for scientific research.

## Paper

- **PDF:** [Read the paper on CEUR-WS](https://ceur-ws.org/Vol-4195/3.pdf)
- **Proceedings:** [EVALITA 2026, CEUR Workshop Proceedings Vol. 4195](https://ceur-ws.org/Vol-4195/)
- **Authors:** Nam Dang, Vo Tuan Kiet, Dang Van Thin
- **Affiliation:** University of Information Technology, VNU-HCM; Vietnam National University, Ho Chi Minh City

## Method overview

The submitted system fine-tunes multilingual Transformer encoders on the merged English, Spanish, and Italian data:

| Run | Backbone | Training data | Purpose |
| --- | --- | --- | --- |
| `run-1` | [`microsoft/mdeberta-v3-base`](https://huggingface.co/microsoft/mdeberta-v3-base) | Original + synthetic data | Evaluate few-shot LLM-based augmentation |
| `run-2` | [`xlm-roberta-base`](https://huggingface.co/FacebookAI/xlm-roberta-base) | Original data only | Non-augmented reference run |

The training pipeline:

1. Merges all three languages into one multilingual corpus.
2. Replaces URLs with `URL` and user mentions with `@USER`, while preserving hashtags.
3. Uses a maximum sequence length of 128 tokens in the paper configuration.
4. Computes inverse-frequency class weights and applies weighted cross-entropy.
5. Fine-tunes with a learning rate of `2e-5`, weight decay of `0.01`, 10% warm-up, and cosine decay.
6. Applies early stopping with patience 3 and selects the checkpoint with the best validation Macro F1.

## Repository structure

```text
.
├── Microsoft_bert_multipride.ipynb     # End-to-end preprocessing, training, and evaluation
├── Training Data/
│   ├── multipride_data/                # Original train_en/es/it.csv files
│   └── multipride_data_augment/        # Synthetic augmet_en/es/it.csv files
└── Test Set/                           # Unlabelled en/es/it test files
```

The raw task data is intentionally not tracked in Git. Request access through the [official MultiPRIDE data form](https://forms.gle/stegvyLf7jY8T9Y48), then reproduce the directory layout above.

Expected columns:

- Training data: `id`, `text`, optional `bio`, `label`, `lang`
- Augmented data: `text`, `label`, `lang`
- Test data: `id`, `text`, optional `bio`, `lang`

## Dataset statistics

### Original data

| Split | Non-reclaimed | Reclaimed | Total |
| --- | ---: | ---: | ---: |
| Training | 2,048 | 342 | 2,390 |
| Validation | 512 | 86 | 598 |
| **Total** | **2,560** | **428** | **2,988** |

### After augmentation

| Split | Non-reclaimed | Reclaimed | Total |
| --- | ---: | ---: | ---: |
| Augmented training | 2,505 | 2,440 | 4,945 |
| Validation (unchanged) | 512 | 86 | 598 |
| **Total** | **3,017** | **2,526** | **5,543** |

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/Namem2006/NamDang-at-MultiPride-Evalita2026.git
cd NamDang-at-MultiPride-Evalita2026
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Or on Linux/macOS:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

Install a PyTorch build suitable for your machine from the [official PyTorch selector](https://pytorch.org/get-started/locally/), then install the remaining packages:

```bash
python -m pip install --upgrade pip
pip install transformers accelerate sentencepiece scikit-learn pandas numpy matplotlib seaborn jupyter
```

A CUDA-capable GPU is strongly recommended. The saved notebook run used GPU mixed precision and completed in approximately 17 minutes; CPU training will be substantially slower.

## Training

The notebook currently implements the augmented mDeBERTa workflow (`run-1`).

### Google Colab

1. Open `Microsoft_bert_multipride.ipynb` in Colab and select a GPU runtime.
2. Upload these six files to `/content/`:
   - `train_en.csv`, `train_es.csv`, `train_it.csv`
   - `augmet_en.csv`, `augmet_es.csv`, `augmet_it.csv`
3. Run all cells from top to bottom.

The best checkpoint is retained automatically. The final model and tokenizer are written to `multipride_final_model/`.

### Local Jupyter

Start Jupyter from the repository root:

```bash
jupyter notebook Microsoft_bert_multipride.ipynb
```

Before running the data-loading cells, replace the Colab paths with repository-relative paths:

```python
from pathlib import Path

ROOT = Path.cwd()
file_paths = {
    "en": ROOT / "Training Data/multipride_data/train_en.csv",
    "es": ROOT / "Training Data/multipride_data/train_es.csv",
    "it": ROOT / "Training Data/multipride_data/train_it.csv",
}

aug_en = pd.read_csv(ROOT / "Training Data/multipride_data_augment/augmet_en.csv")
aug_es = pd.read_csv(ROOT / "Training Data/multipride_data_augment/augmet_es.csv")
aug_it = pd.read_csv(ROOT / "Training Data/multipride_data_augment/augmet_it.csv")
```

### Reproducing the two official runs

Use the following settings in the notebook for alignment with the paper:

```python
MAX_LENGTH = 128

training_args = TrainingArguments(
    # keep the remaining notebook arguments
    learning_rate=2e-5,
    weight_decay=0.01,
    warmup_ratio=0.1,
    lr_scheduler_type="cosine",
    metric_for_best_model="f1_macro",
    greater_is_better=True,
)
```

- **`run-1`:** keep the augmentation concatenation and set `MODEL_NAME = "microsoft/mdeberta-v3-base"`.
- **`run-2`:** skip the three augmented CSV files and their concatenation, then set `MODEL_NAME = "xlm-roberta-base"`.

Keep the same stratified 80/20 split (`random_state=42`) for both runs so that the validation set is identical.

## Results

### Official MultiPRIDE test-set results

| Language | Run | F1 class 0 | F1 class 1 | Macro F1 | Official rank |
| --- | --- | ---: | ---: | ---: | ---: |
| English | `run-1` | 0.9396 | 0.3214 | **0.6305** | **3** |
| English | `run-2` | 0.9402 | 0.2400 | 0.5901 | 7 |
| Spanish | `run-1` | 0.9312 | 0.5868 | 0.7590 | 3 |
| Spanish | `run-2` | 0.9365 | 0.6049 | **0.7707** | **2** |
| Italian | `run-1` | 0.9396 | 0.7418 | 0.8407 | 17 |
| Italian | `run-2` | 0.9475 | 0.7704 | **0.8589** | **12** |

The best configuration depends on the language. Augmented mDeBERTa improves English and ranks third, while non-augmented XLM-RoBERTa performs best for Spanish (rank 2) and Italian. This suggests that augmentation helped English lexical coverage but may have introduced noise for Spanish and Italian.

### Validation result saved in the notebook

The checked-in notebook records the following evaluation for the augmented mDeBERTa experiment. These validation metrics are separate from the official language-specific test results above.

| Metric | Score |
| --- | ---: |
| Accuracy | 0.9130 |
| Macro F1 | 0.7995 |
| Weighted F1 | 0.9070 |
| F1, non-reclaimed | 0.9504 |
| F1, reclaimed | 0.6486 |

## Citation

If you use this work, please cite:

```bibtex
@inproceedings{dang2026namdang,
  author    = {Nam Dang and Vo Tuan Kiet and Dang Van Thin},
  title     = {NamDang at MultiPride@EVALITA 2026: Multilingual Classification of Reclaimed Language in LGBTQ+ Discourse using Transformer-based Models},
  booktitle = {Proceedings of the Ninth Evaluation Campaign of Natural Language Processing and Speech Tools for Italian (EVALITA 2026)},
  series    = {CEUR Workshop Proceedings},
  volume    = {4195},
  publisher = {CEUR-WS.org},
  year      = {2026},
  url       = {https://ceur-ws.org/Vol-4195/3.pdf}
}
```

## License and data access

The paper is published under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Dataset access and reuse remain subject to the MultiPRIDE organizers' terms; request the data using the [official form](https://forms.gle/stegvyLf7jY8T9Y48).
