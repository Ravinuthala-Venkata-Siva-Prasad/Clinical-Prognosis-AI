# Clinical Prognosis AI

### AI-Powered Clinical Prognosis Research Using Survival Analysis, Sequential Deep Learning, and Hybrid RAG

[![Python](https://img.shields.io/badge/Python-3.10-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-orange.svg)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-green.svg)](https://fastapi.tiangolo.com/)
[![Docker](https://img.shields.io/badge/Deployment-Docker-blue.svg)](https://www.docker.com/)
[![License](https://img.shields.io/badge/Use-Research%20Only-red.svg)]()

## 1. Project Overview

Clinical Prognosis AI is a research prototype designed to explore how survival analysis, sequential deep learning, and Retrieval-Augmented Generation (RAG) can be combined to study clinical prognosis.

The project implements three main components:

1. **Static Survival Analysis:** Cox Proportional Hazards (CoxPH) model trained using the SUPPORT2 dataset.
2. **Sequential Survival Analysis:** PyTorch LSTM model trained using hourly ICU observations from the MIMIC-IV Clinical Database Demo.
3. **Hybrid Clinical RAG:** Evidence retrieval using FAISS, BM25, Reciprocal Rank Fusion (RRF), and Cross-Encoder reranking.

A FastAPI backend connects the models and retrieval pipeline to an HTML, CSS, and JavaScript dashboard.

> **Important:** This project is for research and educational purposes only. It is not a medical device and must not be used for diagnosis, treatment, triage, or real-world patient-care decisions. Its models and outputs are experimental and have not been clinically validated.

## 2. Project Objectives

- Develop a static tabular survival prediction baseline.
- Explore sequential learning from longitudinal ICU observations.
- Generate time-dependent survival probability estimates.
- Retrieve relevant clinical guideline passages using hybrid search.
- Provide source-grounded explanations with citations.
- Develop REST API endpoints using FastAPI.
- Build an interactive web dashboard.
- Containerize the application using Docker.
- Evaluate model performance and document limitations.

## 3. System Architecture

```text
                 USER
                  |
                  v
       +----------------------+
       |    Web Dashboard     |
       | HTML / CSS / JS      |
       +----------+-----------+
                  |
                  v
       +----------------------+
       |       FastAPI        |
       | API and Inference    |
       +----------+-----------+
                  |
        +---------+----------+
        |         |          |
        v         v          v
    +-------+ +-------+ +----------------+
    | CoxPH | | LSTM  | | Hybrid Clinical|
    | Model | | Model | |      RAG       |
    +-------+ +-------+ +----------------+
        |         |          |
        v         v          v
    SUPPORT2   MIMIC-IV   Clinical
    Dataset    Demo ICU   Guidelines
                           |
                           v
                 FAISS + BM25 + RRF
                           |
                           v
                  Cross-Encoder
                    Reranking
                           |
                           v
                 Evidence and Citations
```

## 4. Main Components

### 4.1 Static Survival Analysis — CoxPH

The Cox Proportional Hazards model provides the static tabular survival baseline.

**Dataset:** SUPPORT2

**Implementation:**
- Data profiling and preprocessing.
- Missing-value imputation.
- Numerical feature scaling.
- Categorical feature encoding.
- Stratified train, validation, and test splitting.
- Cox Proportional Hazards model training.
- Survival probability estimation at different time horizons.

**Prediction horizons:**
- 30 days
- 90 days
- 180 days
- 365 days

**Recorded results:**

| Metric | Result |
|---|---:|
| Training samples | 6,373 |
| Validation samples | 1,366 |
| Test samples | 1,366 |
| Number of input features | 90 |
| Validation C-index | 0.8216 |
| Test C-index | 0.8285 |

The model produces predicted risk scores and survival probability estimates for the specified horizons.

### 4.2 Sequential Survival Analysis — LSTM

The sequential model explores how longitudinal ICU observations can be used for survival prediction.

**Dataset:** MIMIC-IV Clinical Database Demo.

**Input observations:**
- Heart rate
- Respiratory rate
- Oxygen saturation (SpO2)
- Systolic blood pressure
- Diastolic blood pressure
- Mean blood pressure
- Body temperature

The preprocessing pipeline extracts hourly observations and constructs 24-hour landmark sequences.

**Model:** PyTorch LSTM with a discrete-time survival prediction approach.

**Recorded cohort:**

| Description | Result |
|---|---:|
| Hourly records extracted | 5,140 |
| ICU stays | 140 |
| Constructed sequences | 125 |
| Observed events in constructed cohort | 14 |
| Input sequence shape | 24 × 14 |
| Test samples | 17 |
| Test events | 3 |
| Test C-index | 0.6296 |

The model produces survival estimates over discrete time intervals.

**Important limitation:** The MIMIC-IV Demo cohort is small. The LSTM results are exploratory and should not be interpreted as evidence of clinical performance or generalizability.

### 4.3 Hybrid Clinical RAG

The RAG component retrieves relevant passages from a separate clinical guideline corpus.

**Retrieval architecture:**

1. Query embedding using Sentence Transformers.
2. Dense retrieval using FAISS.
3. Lexical retrieval using BM25.
4. Reciprocal Rank Fusion (RRF).
5. Cross-Encoder reranking.
6. Evidence-grounded explanation generation.
7. Source and page citation output.

**Embedding model:**
`sentence-transformers/all-MiniLM-L6-v2`

**Reranking model:**
`cross-encoder/ms-marco-MiniLM-L-6-v2`

**RAG capabilities:**
- Retrieve relevant clinical guideline passages.
- Combine semantic and keyword-based search.
- Rerank retrieved passages.
- Return source references and page numbers.
- Display patient risk factors supplied to the API.
- Abstain when retrieval does not provide acceptable evidence under the configured rules.

The current explanation generator uses templates and retrieved evidence. It is not an independently validated clinical reasoning model.

**Recorded preliminary RAG evaluation:**

| Metric | Result |
|---|---:|
| Evaluation queries | 5 |
| Successful queries | 5 |
| Abstentions | 0 |
| Retrieved passages | 15 |
| Citation traceability | 5/5 queries |
| Mean retrieval latency | 1,072.09 ms |
| Mean end-to-end latency | 978.74 ms |

Citation traceability means the returned citations can be traced to retrieved passages. It does not establish semantic citation faithfulness. Independent manual verification is still required.

## 5. Model Evaluation and Benchmark

### Survival model comparison

| Model | Dataset | Test C-index | Evaluation status |
|---|---|---:|---|
| CoxPH | SUPPORT2 | 0.8285 | Evaluated |
| LSTM | MIMIC-IV Demo | 0.6296 | Exploratory |
| Multimodal Survival + RAG | Not jointly evaluated | N/A | Pending |

The CoxPH and LSTM results are not a direct head-to-head comparison because they use different datasets, populations, and outcome constructions.

### CoxPH time-horizon evaluation

| Horizon | AUROC | Brier Score |
|---|---:|---:|
| 30 days | 0.9561 | 0.0824 |
| 90 days | 0.9558 | 0.0855 |
| 180 days | 0.9091 | 0.1191 |
| 365 days | 0.8805 | 0.1406 |

Brier scores are complete-case estimates and are not IPCW-adjusted. They should not be interpreted as a completed integrated Brier score (IBS) evaluation.

### LSTM early-horizon evaluation

AUROC at 24 and 48 hours is undefined in the current test cohort because there are no observed events at either horizon. Two samples are censored before 48 hours.

These results are therefore not suitable for claiming early-horizon discrimination performance.

### Remaining benchmark work

The following items have not been established as completed:

- Integrated Brier Score (IBS).
- Valid time-dependent C-index evaluation.
- AUROC at 24 and 48 hours for a cohort with sufficient events.
- Joint multimodal survival-plus-RAG ablation.
- Independently verified citation-faithfulness precision.
- A complete, comparable end-to-end benchmark across all model configurations.

No missing metric should be interpreted as zero or as a successful result.

## 6. SUPPORT2 Sensitivity Analysis

A separate sensitivity audit was conducted to examine the effect of excluding potentially outcome-adjacent predictors.

| Feature configuration | Features | Validation C-index | Test C-index |
|---|---:|---:|---:|
| Current features | 90 | 0.8216 | 0.8285 |
| Excluding SFD M2 | 85 | 0.7947 | 0.7991 |
| Excluding SFD M2 and DNR | 82 | 0.7635 | 0.7580 |

Removing these variables reduces predictive performance.

This demonstrates that the variables contain predictive information, but it does not establish whether they are valid predictors at a prospective prediction time. Their definitions and availability timing require further investigation.

The sensitivity analysis is a robustness investigation, not proof that the original model is free of leakage.

## 7. Patient Case Studies

Ten test-set patient examples were selected to illustrate different predicted risk levels and observed outcomes.

The case studies include:
- Observed event and non-event examples.
- Different predicted 30-day risk levels.
- 30-day and 90-day predicted risk estimates.
- Selected clinical feature information.

The cases are retrospective research examples from SUPPORT2. They are not real-time predictions and do not demonstrate clinical utility.

See:

`reports/final/ten_patient_case_studies.csv`

## 8. Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python 3.10 |
| Machine Learning | scikit-learn |
| Deep Learning | PyTorch |
| Survival Analysis | lifelines, pycox, torchtuples |
| Data Processing | pandas, NumPy, SciPy |
| Embeddings | Sentence Transformers |
| Vector Search | FAISS |
| Lexical Search | BM25 |
| Rank Fusion | Reciprocal Rank Fusion |
| Reranking | Cross-Encoder |
| Backend | FastAPI, Pydantic, Uvicorn |
| Frontend | HTML, CSS, JavaScript |
| Deployment | Docker, Docker Compose |
| Testing | Pytest |

## 9. Datasets and Data Sources

### SUPPORT2

Used for static tabular survival modelling.

Expected location:

```text
data/raw/support2/support2.csv
```

The preprocessing pipeline generates:

```text
data/processed/support2/
├── train.csv
├── validation.csv
└── test.csv
```

The SUPPORT2 survival duration `d.time` is measured in days.

### MIMIC-IV Clinical Database Demo

Used for exploratory sequential ICU modelling.

Expected directory structure:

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

The Demo dataset is a small demonstration dataset and should not be confused with the full MIMIC-IV database.

It does not contain the free-text clinical notes required for a MIMIC-note-based RAG experiment.

### Clinical Guideline Corpus

The RAG pipeline uses separate clinical guideline text files.

Expected location:

```text
data/raw/clinical_documents/
```

Only use documents that you are authorized to access and process. Check licensing and redistribution conditions before publishing source documents.

## 10. Repository Structure

```text
Clinical-Prognosis-AI/
│
├── data/
│   ├── raw/
│   │   ├── support2/
│   │   ├── mimic-iv-demo/
│   │   └── clinical_documents/
│   ├── processed/
│   └── predictions/
│
├── docs/
│   ├── images/
│   └── DATA_DICTIONARY.md
│
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── app.js
│
├── models/
│   ├── coxph/
│   ├── lstm/
│   └── rag/
│
├── reports/
│   ├── final/
│   │   ├── Clinical_Prognosis_AI_Technical_Report.docx
│   │   ├── Clinical_Prognosis_AI_Technical_Report.md
│   │   ├── support2_sensitivity_audit_results.csv
│   │   └── ten_patient_case_studies.csv
│   ├── survival_horizon_metrics.csv
│   ├── survival_evaluation_summary.json
│   ├── ablation_benchmark.csv
│   ├── rag_evaluation_cases.csv
│   └── rag_evaluation_summary.json
│
├── scripts/
│
├── src/
│   ├── api/
│   ├── data/
│   ├── rag/
│   └── survival/
│
├── tests/
│
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── run_pipeline.py
└── README.md
```

Some directories contain generated local artifacts and may be empty in a fresh clone. Raw datasets, trained checkpoints, and retrieval indexes are not necessarily included in the public repository.

## 11. Installation and Setup

### Requirements

- Python 3.10
- Git
- Docker Desktop (optional)
- NVIDIA GPU and compatible CUDA environment (optional for local training)

Clone the repository:

```bash
git clone https://github.com/Ravinuthala-Venkata-Siva-Prasad/Clinical-Prognosis-AI.git

cd Clinical-Prognosis-AI
```

Create a virtual environment:

```powershell
uv venv --python 3.10

.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
uv pip install -r requirements.txt
```

Verify PyTorch:

```bash
python -c "import torch; print(torch.__version__); print('CUDA available:', torch.cuda.is_available())"
```

For GPU training, install a PyTorch build compatible with your system's CUDA environment.

## 12. Data Preparation and Model Training

Run the relevant scripts from the repository root after placing the authorized datasets in their expected locations.

### SUPPORT2 preprocessing

```bash
python src/data/profile_support2.py

python src/data/preprocess_support2.py
```

### MIMIC-IV preprocessing

```bash
python src/data/extract_mimic_vitals.py

python src/data/build_mimic_landmark.py
```

### Train CoxPH

```bash
python src/survival/train_coxph.py
```

### Train LSTM

```bash
python src/survival/train_lstm.py
```

### Build RAG index

```bash
python src/rag/build_index.py
```

These steps generate local processed data, model checkpoints, and retrieval index artifacts.

Check each script for its expected input files and configuration before execution.

## 13. Run the Application

### Start the FastAPI backend

From the repository root:

```bash
uvicorn src.api.main:app --reload
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

Health endpoint:

```text
http://127.0.0.1:8000/health
```

### Start the frontend

Open a second terminal:

```bash
python -m http.server 5500 --directory frontend
```

Open the dashboard:

```text
http://127.0.0.1:5500
```

The trained model files and RAG index must be available locally before the corresponding inference functionality can operate.

## 14. Docker Deployment

Build and start the application:

```bash
docker compose up -d --build
```

Check running containers:

```bash
docker compose ps
```

View API logs:

```bash
docker compose logs --tail=100 api
```

Access:

| Service | Address |
|---|---|
| Dashboard | http://127.0.0.1:5500 |
| FastAPI documentation | http://127.0.0.1:8000/docs |
| Health endpoint | http://127.0.0.1:8000/health |

Stop containers:

```bash
docker compose down
```

The configured Docker API image runs on CPU. Local model training may use a GPU when the host environment supports it.

## 15. API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | API and model availability |
| POST | `/predict/coxph` | Static CoxPH survival prediction |
| POST | `/predict/lstm` | Sequential LSTM survival prediction |
| POST | `/clinical/explain` | Clinical evidence retrieval and explanation |

Use the interactive FastAPI documentation at `/docs` to inspect request schemas and test endpoints.

## 16. Testing

Run automated tests:

```bash
pytest -q
```

The current tests cover basic structural and data-shape checks. They do not establish clinical validity, model calibration, fairness, safety, or real-world suitability.

## 17. Final Project Reports

The detailed technical report and evaluation files are available in the `reports/` directory.

| Report | Description |
|---|---|
| [Technical Report — DOCX](reports/final/Clinical_Prognosis_AI_Technical_Report.docx) | Complete technical documentation |
| [Technical Report — Markdown](reports/final/Clinical_Prognosis_AI_Technical_Report.md) | Markdown version of the report |
| [Sensitivity Analysis](reports/final/support2_sensitivity_audit_results.csv) | SUPPORT2 feature sensitivity results |
| [Patient Case Studies](reports/final/ten_patient_case_studies.csv) | Ten selected test-set examples |
| [Survival Horizon Metrics](reports/survival_horizon_metrics.csv) | Survival evaluation metrics |
| [Survival Evaluation Summary](reports/survival_evaluation_summary.json) | Summary of survival model evaluation |
| [Ablation Benchmark](reports/ablation_benchmark.csv) | Model benchmark and evaluation status |
| [RAG Evaluation Cases](reports/rag_evaluation_cases.csv) | RAG query evaluation cases |
| [RAG Evaluation Summary](reports/rag_evaluation_summary.json) | RAG evaluation summary |
| [RAG Citation Review](reports/rag_citation_manual_review.csv) | Preliminary citation review records |

Some evaluation artifacts may be generated locally and should be added to Git only after confirming that they exist and contain no restricted patient data or licensed source content.

## 18. Limitations and Responsible Use

This project has several important limitations:

1. SUPPORT2 and MIMIC-IV Demo represent different cohorts and outcome definitions.
2. MIMIC-IV Demo is a small dataset and the LSTM evaluation has a low event count.
3. The MIMIC-IV Demo dataset does not provide the free-text clinical notes required for a MIMIC-note-based RAG experiment.
4. The RAG corpus consists of separate clinical guideline documents.
5. Citation traceability is not equivalent to semantic citation faithfulness.
6. Cross-Encoder relevance scores are not calibrated probabilities.
7. The current RAG explanation generation is template-based.
8. The complete multimodal survival-plus-RAG benchmark has not been jointly evaluated.
9. Integrated Brier Score and other pending metrics must not be inferred from the available results.
10. Predictor timing and potential outcome-adjacent features require further investigation.

The system must not be used to diagnose, triage, recommend treatment, or make decisions about real patients.

Any future clinical application would require independent external validation, clinical governance, privacy and security review, and applicable regulatory assessment.

## 19. Future Improvements

- Evaluate survival models on larger and independent datasets.
- Investigate time-dependent evaluation using appropriate censoring-aware methods.
- Calculate IPCW-adjusted Brier scores and integrated Brier score.
- Improve sequential survival modelling and temporal feature extraction.
- Conduct a joint multimodal survival and RAG evaluation.
- Perform independent semantic citation-faithfulness review.
- Improve RAG abstention evaluation and evidence quality.
- Investigate predictor availability and potential leakage.
- Expand automated tests and deployment monitoring.
- Conduct external validation before considering any clinical application.

## 20. Author

**Ravinuthala Venkata Siva Prasad**

M.Tech — Computer Science and Engineering (Artificial Intelligence)

GitHub: [Ravinuthala-Venkata-Siva-Prasad](https://github.com/Ravinuthala-Venkata-Siva-Prasad)

Project Repository: [Clinical-Prognosis-AI](https://github.com/Ravinuthala-Venkata-Siva-Prasad/Clinical-Prognosis-AI)

---

**Project Status:** Research prototype — implemented components with documented evaluation results and remaining benchmark work.

**Disclaimer:** This project is intended strictly for educational and research purposes. It is not a clinically validated system or a substitute for professional medical judgment.