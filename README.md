# 🛡️ SMS Spam Detection: classical ML vs DistilBERT

[![CI](https://github.com/anil-67140/DS_sms_spam_mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/anil-67140/DS_sms_spam_mlops/actions/workflows/ci.yml)

Detects spam SMS while flagging as few real messages as possible. Four models are trained and compared, and served
through a Streamlit dashboard and a REST API.

![Dashboard](docs/dashboard.png)

## Results (test set: 516 messages, 64 spam)

| Model | Precision | Recall | F1 | PR-AUC | False positives | Missed spam | Size |
|---|---|---|---|---|---|---|---|
| **DistilBERT** (selected) | 0.953 | 0.953 | **0.953** | 0.986 | 3 | 3 | 269 MB |
| Naive Bayes | 0.982 | 0.875 | 0.926 | 0.970 | 1 | 8 | 2.4 MB |
| Linear SVM | 0.897 | 0.953 | 0.924 | 0.986 | 7 | 3 | 2.7 MB |
| Logistic Regression | 0.909 | 0.938 | 0.923 | 0.982 | 6 | 4 | 1.3 MB |

The winner was chosen by **validation** F1; the test set was only used for the final report.

**Trade-off:** DistilBERT makes 6 mistakes against 10 for Linear SVM, but is about 100 times larger. On a test set
this small, a gap of 4 messages is weak evidence. Linear SVM is a sensible choice when cost matters, and it is the
default here when the DistilBERT weights are not installed.

## How it works

```mermaid
flowchart LR
  A[Hugging Face<br/>ucirvine/sms_spam] --> B[Clean and remove<br/>414 duplicates] --> C[Stratified split<br/>80 / 10 / 10]
  C --> D[TF-IDF + NB, LogReg, SVM]
  C --> E[Fine-tune DistilBERT]
  D --> F[Compare and select]
  E --> F
  F --> G[Streamlit dashboard]
  F --> H[FastAPI service]
```

## Folder structure

```text
├── notebooks/SMS_Spam_Colab.ipynb   # EDA, training and evaluation (Colab, T4 GPU)
├── sms_spam_project_trained/        # outputs of the training run
│   ├── best_model.json              # selected model and its test metrics
│   ├── figures/                     # 13 EDA and evaluation charts
│   ├── models/                      # 3 classical models and DistilBERT config/tokenizer
│   └── reports/                     # metrics, speed, size and error analysis (CSV)
├── src/spamdetector/
│   ├── predictor.py                 # one prediction interface for all models
│   └── api.py                       # FastAPI: /health and /predict
├── app/dashboard.py                 # Streamlit dashboard
├── tests/                           # model, API and quality-gate tests
├── .github/workflows/ci.yml         # lint, test and Docker build
├── Dockerfile                       # API image
├── pyproject.toml                   # dependencies
└── uv.lock                          # exact versions
```

## Quick start

Needs [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/anil-67140/DS_sms_spam_mlops.git
cd DS_sms_spam_mlops

uv sync --extra app --extra api
uv run streamlit run app/dashboard.py           # dashboard: http://localhost:8501
uv run uvicorn spamdetector.api:app             # API docs:  http://localhost:8000/docs
uv run pytest                                   # tests
```

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
     -d '{"text": "Free entry! Text WIN to 80086 to claim your prize"}'
```

Docker (API with the classical models):

```bash
docker build -t spamdetector .
docker run -p 8000:8000 spamdetector
```

## Using DistilBERT

The weights (`model.safetensors`, 269 MB) are too large for git. Either copy the file from Google Drive into
`sms_spam_project_trained/models/distilbert/`, or host the model on the Hugging Face Hub. To upload it from Colab
(needs a token with write access):

```python
from huggingface_hub import create_repo, login, upload_folder
login()
repo = "YOUR_HF_USERNAME/sms-spam-distilbert"
create_repo(repo, exist_ok=True)
upload_folder(repo_id=repo, ignore_patterns=["training_args.bin"],
              folder_path="/content/drive/MyDrive/sms_spam_project/models/distilbert")
```

Then run with it:

```bash
uv sync --extra app --extra api --extra transformer
SPAM_BERT_PATH=YOUR_HF_USERNAME/sms-spam-distilbert uv run streamlit run app/dashboard.py
```

## Retraining

Open the notebook in Colab, choose a T4 GPU and select *Run all*. Then replace the contents of
`sms_spam_project_trained/` with the new outputs from Google Drive. The tests check that the results are consistent
and that every model reaches an F1 of at least 0.90.

## Design decisions

- **Duplicates removed before splitting**, so no message is in both train and test.
- **TF-IDF inside a scikit-learn pipeline**, so it only learns from training data.
- **F1, precision, recall, MCC and PR-AUC**, because only about 13% of messages are spam and accuracy misleads.
- **Pinned scikit-learn version**, because saved models may not load correctly in another version.

## Limitations

The data is old, English-only SMS. Newer scams can slip through: in a manual check, all three classical models
missed a fake parcel-fee link that DistilBERT caught. One example is not a measurement. A real deployment would need
recent data, monitoring and regular retraining.

## Tech stack

Python · scikit-learn · PyTorch · Hugging Face Transformers · Streamlit · FastAPI · pytest · Ruff · uv · Docker ·
GitHub Actions
