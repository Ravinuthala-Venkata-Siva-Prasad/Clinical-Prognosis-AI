# Clinical Prognosis AI

A research prototype for survival analysis and clinical-context retrieval using SUPPORT2 and MIMIC-IV Clinical Database Demo data. The project combines a static Cox proportional-hazards baseline, an exploratory sequential LSTM model, hybrid clinical-document retrieval, and a FastAPI dashboard.

> **Research use only.** This project is not intended for diagnosis, treatment, clinical decision-making, or deployment in patient care. The models are not clinically validated.

## Project overview

The system contains three main components:

1. **Static survival baseline — CoxPH**
   - Trained on the SUPPORT2 dataset.
   - Uses preprocessed tabular features.
   - Produces relative-risk scores and survival/event-risk estimates at selected day-based horizons.
2. **Sequential survival model — LSTM**
   - Uses the first 24 hours of available MIMIC-IV Demo ICU observations.
   - Predicts a discrete-time event-risk curve.
   - Exploratory only: the demonstration cohort is small and contains very few events.
3. **Hybrid clinical RAG**
   - Indexes clinical guideline text.
   - Combines dense FAISS retrieval and BM25 lexical retrieval.
   - Uses Reciprocal Rank Fusion (RRF) and a cross-encoder reranker.
   - Returns retrieved evidence with source references for a clinical-context explanation.

A FastAPI service exposes the model and RAG functions. A lightweight HTML/CSS/JavaScript dashboard calls the API.

## Architecture

```text
                 +---------------------------+
                 |       HTML Dashboard      |
                 |   frontend/index.html     |
                 +-------------+-------------+
                               |
                               v
                 +---------------------------+
                 |        FastAPI API        |
                 |       src/api/main.py     |
                 +------+----------+---------+
                        |          |
             +----------+          +----------------+
             |                                      |
             v                                      v
   +-------------------+                  +-------------------+
   |    CoxPH model    |                  |    LSTM model     |
   |     SUPPORT2      |                  |  MIMIC-IV Demo    |
   +-------------------+                  +-------------------+

                        +-------------------------+
                        |      Clinical RAG       |
                        | FAISS + BM25 + RRF      |
                        | Cross-encoder reranker  |
                        +------------+------------+
                                     |
                                     v
                        +-------------------------+
                        | Clinical guideline text |
                        | and retrieved citations |
                        +-------------------------+
```

## Repository structure

```text
clinical-prognosis-ai-full/
├── data/
│   ├── raw/
│   │   ├── support2/
│   │   ├── mimic-iv-demo/
│   │   └── clinical_documents/
│   ├── processed/
│   │   ├── support2/
│   │   ├── mimic_hourly_vitals.csv
│   │   ├── mimic_lstm_landmark.npz
│   │   └── mimic_lstm_metadata.csv
│   └── predictions/
│       ├── coxph_test_predictions.csv
│       ├── lstm_test_predictions.csv
│       ├── coxph_dashboard_sample.json
│       └── lstm_dashboard_sample.json
├── docs/
│   └── DATA_DICTIONARY.md
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── app.js
├── models/
│   ├── coxph/
│   ├── lstm/
│   └── rag/
├── reports/
│   ├── coxph_metrics.csv
│   ├── lstm_metrics.json
│   └── support2_profile.json
├── scripts/
│   └── export_dashboard_samples.py
├── src/
│   ├── api/
│   ├── data/
│   ├── rag/
│   └── survival/
├── tests/
│   └── test_project.py
├── .dockerignore
├── docker-compose.yml
├── Dockerfile
├── requirements.txt
└── README.md
```

## Datasets

### SUPPORT2

The SUPPORT2 dataset is used for the static CoxPH baseline. The raw CSV is expected at:

```text
data/raw/support2/support2.csv
```

The processed train, validation, and test splits are stored under:

```text
data/processed/support2/
```

**Important:** SUPPORT2 `d.time` is measured in days. CoxPH prediction horizons are therefore day-based, not hour-based. Leakage-sensitive fields such as `hospdead`, `surv2m`, `surv6m`, `prg2m`, `prg6m`, `slos`, and `dnrday` were excluded from the model features.

### MIMIC-IV Clinical Database Demo

The sequential model uses the MIMIC-IV Demo files, including ICU stays and chart events. The raw data is expected under:

```text
data/raw/mimic-iv-demo/
├── hosp/
│   ├── admissions.csv.gz
│   └── patients.csv.gz
└── icu/
    ├── icustays.csv.gz
    ├── chartevents.csv.gz
    └── d_items.csv.gz
```

The extracted hourly vital-sign dataset and landmark sequences are saved under `data/processed/`.

The MIMIC-IV Demo is a small demonstration dataset, not the full MIMIC-IV database. It does not contain the free-text clinical notes needed for a notes-based RAG evaluation. The RAG corpus in this project is separate clinical guideline text.

### Clinical guideline corpus

The RAG index is built from text files under:

```text
data/raw/clinical_documents/
```

The corpus includes the provided clinical guideline document and supporting project text files. Ensure that you have the right to use and redistribute any source documents before publishing them. Do not commit restricted or licensed source material to a public repository unless its terms explicitly permit redistribution.

## Model results

The following are the results recorded from the current project runs:

| Model | Dataset / cohort | Validation C-index | Test C-index |
|---|---|---:|---:|
| CoxPH | SUPPORT2 | 0.8216 | 0.8285 |
| LSTM | MIMIC-IV Demo landmark cohort | — | 0.6296 |

### Interpretation and limitations

- The CoxPH model is the static tabular baseline.
- The LSTM result is exploratory and based on a small MIMIC-IV Demo landmark cohort with only 14 observed events in the constructed cohort.
- These C-index values must **not** be interpreted as a direct model comparison because the models use different datasets, populations, and outcome constructions.
- The current results do not establish clinical utility, calibration, or generalizability.
- Do not describe the LSTM as clinically validated.

## Hybrid clinical RAG

The retrieval pipeline uses:

1. Dense embeddings with `sentence-transformers/all-MiniLM-L6-v2`.
2. FAISS for vector similarity search.
3. BM25 for lexical retrieval.
4. Reciprocal Rank Fusion to combine candidate rankings.
5. A cross-encoder to rerank retrieved passages.
6. Evidence-grounded explanation output with source references.

The cross-encoder score is a relevance score, not a probability. The current explanation generation is template-based and retrieval-grounded; it should not be described as a validated clinical reasoning system. Any confidence or abstention threshold is heuristic unless separately calibrated and evaluated.

## Technology stack

- Python 3.10
- PyTorch
- pandas, NumPy, scikit-learn
- lifelines and pycox
- FAISS and BM25
- sentence-transformers
- FastAPI and Pydantic
- HTML, CSS, JavaScript
- Docker and Docker Compose
- Pytest

## Run locally

Activate the project virtual environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

Start the API from the project root:

```powershell
uvicorn src.api.main:app --reload
```

In a second PowerShell terminal, start the frontend:

```powershell
python -m http.server 5500 --directory frontend
```

Open the dashboard:

```text
http://127.0.0.1:5500
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

Health endpoint:

```text
http://127.0.0.1:8000/health
```

## Run with Docker Compose

Build and start the API and frontend containers:

```powershell
docker compose up -d --build
```

Check container status:

```powershell
docker compose ps
```

Check API logs:

```powershell
docker compose logs --tail=100 api
```

Open:

- Dashboard: `http://127.0.0.1:5500`
- API documentation: `http://127.0.0.1:8000/docs`
- Health endpoint: `http://127.0.0.1:8000/health`

Stop the containers:

```powershell
docker compose down
```

The Docker image currently runs the API on CPU. Local model training may use the NVIDIA GPU when the host PyTorch/CUDA environment is configured correctly.

## API endpoints

The API currently exposes the following functions:

| Endpoint | Purpose |
|---|---|
| `GET /health` | API and model availability |
| `POST /predict/coxph` | CoxPH prediction from 90 processed numerical features |
| `POST /predict/lstm` | Sequential prediction from a 24 × 14 input sequence |
| `POST /clinical/explain` | Retrieve clinical evidence and generate a grounded explanation |

Use the interactive API documentation at `/docs` for the exact request schemas.

### CoxPH request shape

The CoxPH request contains a `patient_id` and a `features` dictionary with exactly 90 numerical feature values named `x000` through `x089`. The following is only a shortened illustration, not a complete valid payload:

```json
{
  "patient_id": "SUPPORT2-TEST-001",
  "features": {
    "x000": 0.0,
    "x001": 0.0
  }
}
```

### LSTM request shape

The LSTM request contains a `patient_id` and a sequence with exactly 24 time steps and 14 values per time step. See `data/predictions/lstm_dashboard_sample.json` for the generated sample payload.

### Clinical explanation request shape

The clinical explanation request contains a `patient_id`, a `risk_factors` dictionary, and a `clinical_question`. See the API schema in `/docs` for the exact fields.

## Tests

Run the current test suite:

```powershell
pytest -q
```

The current automated tests check basic project structure and the presence/shape of the processed LSTM landmark arrays. They do not validate clinical performance, calibration, fairness, safety, or clinical suitability.

## Reproducibility and evaluation gaps

The current repository contains CoxPH and LSTM test prediction files and recorded C-index metrics. The assignment's broader evaluation plan may additionally require time-dependent C-index, integrated Brier score (IBS), AUROC at 24 and 48 hours, RAG citation-faithfulness precision, end-to-end latency, and ablation comparisons.

Do not report those additional metrics as completed unless they have actually been calculated using a clearly defined evaluation protocol. A complete multimodal survival-plus-RAG ablation has not been established by the results listed above. Likewise, do not fabricate patient cases or benchmark values.

## Responsible use

This repository is an academic/research prototype. It is not a medical device and must not be used to diagnose, triage, recommend treatment, or make decisions about real patients. Model outputs are experimental estimates and may be inaccurate or poorly calibrated. Clinical deployment would require independent validation, appropriate governance, privacy/security review, and assessment by qualified clinical and regulatory experts.
