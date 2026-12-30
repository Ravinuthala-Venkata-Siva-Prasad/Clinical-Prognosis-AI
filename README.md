# 🏥 Clinical Prognosis AI

### AI-Powered Clinical Prognosis Research Using Survival Analysis, Sequential Deep Learning & Hybrid RAG

\<p align="center">
&#x20; \<img src="docs/images/dashboard-overview\.png" alt="Clinical Prognosis AI Dashboard" width="900">
\</p>

\<p align="center">
&#x20; \<b>Survival Analysis | Deep Learning | Hybrid RAG | FastAPI | Docker\</b>
\</p>

\<p align="center">
&#x20; \<img src="[https://img.shields.io/badge/Python-3.10-blue](https://img.shields.io/badge/Python-3.10-blue)">
&#x20; \<img src="[https://img.shields.io/badge/PyTorch-Deep%20Learning-orange](https://img.shields.io/badge/PyTorch-Deep%20Learning-orange)">
&#x20; \<img src="[https://img.shields.io/badge/FastAPI-Backend-green](https://img.shields.io/badge/FastAPI-Backend-green)">
&#x20; \<img src="[https://img.shields.io/badge/Docker-Deployment-blue](https://img.shields.io/badge/Docker-Deployment-blue)">
&#x20; \<img src="[https://img.shields.io/badge/Status-Research%20Prototype-red](https://img.shields.io/badge/Status-Research%20Prototype-red)">
\</p>

---

## 📌 1. Project Overview

Clinical Prognosis AI is a research prototype that explores the combination of survival analysis, sequential deep learning, and Retrieval-Augmented Generation (RAG) for clinical prognosis research.

The system consists of three major components:

1. **Static Survival Analysis:** Cox Proportional Hazards (CoxPH) model trained using the SUPPORT2 dataset.
2. **Sequential Survival Analysis:** PyTorch LSTM model trained using longitudinal ICU observations from MIMIC-IV Clinical Database Demo.
3. **Hybrid Clinical RAG:** Clinical guideline retrieval using FAISS, BM25, Reciprocal Rank Fusion (RRF), and Cross-Encoder reranking.

A FastAPI backend connects the models and retrieval pipeline to an interactive HTML, CSS, and JavaScript dashboard.

> ⚠️ **Research Disclaimer:** This project is intended strictly for educational and research purposes. It is not a medical device and must not be used for diagnosis, treatment, triage, or real-world patient-care decisions.

---

## 📸 2. Project Screenshots

### 2.1 Dashboard Overview

\<p align="center">
&#x20; \<img src="docs/images/dashboard-overview\.png" alt="Clinical Prognosis AI Dashboard" width="900">
\</p>

The main dashboard provides access to the survival prediction models and clinical RAG functionality.

### 2.2 CoxPH Survival Prediction

\<p align="center">
&#x20; \<img src="docs/images/coxph-prediction.png" alt="CoxPH Survival Prediction" width="900">
\</p>

Displays static survival predictions generated using the Cox Proportional Hazards model.

### 2.3 Sequential LSTM Analysis

\<p align="center">
&#x20; \<img src="docs/images/lstm-analysis.png" alt="LSTM Sequential Analysis" width="900">
\</p>

Displays sequential survival modelling using longitudinal ICU observations.

### 2.4 Clinical RAG Query

\<p align="center">
&#x20; \<img src="docs/images/rag-query.png" alt="Clinical RAG Query" width="900">
\</p>

Allows users to submit clinical questions and retrieve relevant guideline evidence.

### 2.5 Retrieved Clinical Evidence and Citations

\<p align="center">
&#x20; \<img src="docs/images/rag-evidence.png" alt="Clinical RAG Evidence and Citations" width="900">
\</p>

Displays retrieved clinical guideline passages with source references and page citations.

---

## 🎯 3. Project Objectives

- Develop a static tabular survival prediction baseline.
- Explore sequential deep learning using longitudinal ICU observations.
- Generate time-dependent survival probability estimates.
- Implement hybrid clinical guideline retrieval.
- Provide evidence-grounded explanations with citations.
- Develop REST APIs using FastAPI.
- Build an interactive web dashboard.
- Containerize the application using Docker.
- Evaluate model performance and document limitations.

---

## 🏗️ 4. System Architecture

```text
                       USER
                         |
                         v
              +----------------------+
              |    Web Dashboard     |
              |    HTML / CSS / JS   |
              +----------+-----------+
                         |
                         v
              +----------------------+
              |       FastAPI        |
              |   API / Inference    |
              +----------+-----------+
                         |
             +-----------+-----------+
             |           |           |
             v           v           v
         +-------+   +-------+  +-----------+
         | CoxPH |   | LSTM  |  | Hybrid RAG|
         | Model |   | Model |  |           |
         +-------+   +-------+  +-----------+
             |           |           |
             v           v           v
          SUPPORT2    MIMIC-IV    Clinical
          Dataset      Demo       Guidelines
                                    |
                                    v
                           FAISS + BM25 + RRF
                                    |
                                    v
                            Cross-Encoder
                              Reranking
                                    |
                                    v
                           Evidence & Citations
```

---

## 🧠 5. Main Components

### 5.1 Static Survival Analysis — CoxPH

The Cox Proportional Hazards model is used as the static tabular survival baseline.

**Dataset:** SUPPORT2

**Implementation:**

- Data profiling and preprocessing.
- Missing-value imputation.
- Numerical feature scaling.
- Categorical feature encoding.
- Stratified train, validation, and test splitting.
- CoxPH model training.
- Survival probability estimation.

**Prediction horizons:**

- 30 days
- 90 days
- 180 days
- 365 days

**Recorded results:**

| Metric             | Result |
| ------------------ | -----: |
| Training samples   |  6,373 |
| Validation samples |  1,366 |
| Test samples       |  1,366 |
| Input features     |     90 |
| Validation C-index | 0.8216 |
| Test C-index       | 0.8285 |

The model produces predicted risk scores and survival probability estimates at different time horizons.

### 5.2 Sequential Survival Analysis — LSTM

The sequential model explores longitudinal ICU observations using PyTorch.

**Dataset:** MIMIC-IV Clinical Database Demo.

**Input observations:**

- Heart rate
- Respiratory rate
- Oxygen saturation (SpO2)
- Systolic blood pressure
- Diastolic blood pressure
- Mean blood pressure
- Temperature

**Recorded cohort:**

| Metric                |   Result |
| --------------------- | -------: |
| Hourly records        |    5,140 |
| ICU stays             |      140 |
| Constructed sequences |      125 |
| Observed events       |       14 |
| Input sequence length | 24 hours |
| Test samples          |       17 |
| Test events           |        3 |
| Test C-index          |   0.6296 |

The model uses an LSTM-based discrete-time survival prediction approach.

**Important limitation:** The MIMIC-IV Demo cohort is small. These LSTM results are exploratory and are not evidence of clinical performance or generalizability.

### 5.3 Hybrid Clinical RAG

The RAG component retrieves relevant passages from a separate clinical guideline corpus.

**Retrieval pipeline:**

1. Sentence Transformer embeddings.
2. FAISS dense retrieval.
3. BM25 lexical retrieval.
4. Reciprocal Rank Fusion (RRF).
5. Cross-Encoder reranking.
6. Evidence-grounded explanation generation.
7. Source and page citation output.

**Models and tools:**

| Component         | Technology       |
| ----------------- | ---------------- |
| Embedding model   | all-MiniLM-L6-v2 |
| Vector search     | FAISS            |
| Lexical retrieval | BM25             |
| Rank fusion       | RRF              |
| Reranking         | Cross-Encoder    |
| Backend           | FastAPI          |

The current explanation generator is template-based and uses retrieved evidence. It is not an independently validated clinical reasoning model.

**Preliminary RAG evaluation:**

| Metric                  |      Result |
| ----------------------- | ----------: |
| Evaluation queries      |           5 |
| Successful queries      |           5 |
| Abstentions             |           0 |
| Retrieved passages      |          15 |
| Citation traceability   | 5/5 queries |
| Mean retrieval latency  | 1,072.09 ms |
| Mean end-to-end latency |   978.74 ms |

Citation traceability means citations can be traced to retrieved passages. It does not establish semantic citation faithfulness. Independent manual verification is still required.

---

## 📊 6. Model Evaluation and Benchmark

### 6.1 Survival Model Comparison

| Model                     | Dataset               | Test C-index | Status      |
| ------------------------- | --------------------- | -----------: | ----------- |
| CoxPH                     | SUPPORT2              |       0.8285 | Evaluated   |
| LSTM                      | MIMIC-IV Demo         |       0.6296 | Exploratory |
| Multimodal Survival + RAG | Not jointly evaluated |          N/A | Pending     |

The CoxPH and LSTM results are not a direct head-to-head comparison because they use different datasets, cohorts, and outcome constructions.

### 6.2 CoxPH Time-Horizon Evaluation

| Horizon  |  AUROC | Brier Score |
| -------- | -----: | ----------: |
| 30 days  | 0.9561 |      0.0824 |
| 90 days  | 0.9558 |      0.0855 |
| 180 days | 0.9091 |      0.1191 |
| 365 days | 0.8805 |      0.1406 |

Brier scores are complete-case estimates and are not IPCW-adjusted. Integrated Brier Score has not yet been calculated.

### 6.3 LSTM Early-Horizon Evaluation

AUROC at 24 and 48 hours is undefined in the current test cohort because there are no observed events at either horizon.

Two samples are censored before 48 hours.

These results are therefore not suitable for claiming early-horizon discrimination performance.

### 6.4 SUPPORT2 Sensitivity Analysis

A sensitivity audit was conducted to examine the effect of excluding potentially outcome-adjacent predictors.

| Feature configuration    | Features | Validation C-index | Test C-index |
| ------------------------ | -------: | -----------------: | -----------: |
| Current features         |       90 |             0.8216 |       0.8285 |
| Excluding SFD M2         |       85 |             0.7947 |       0.7991 |
| Excluding SFD M2 and DNR |       82 |             0.7635 |       0.7580 |

Removing these variables reduces predictive performance.

This demonstrates that the variables contain predictive information, but it does not establish whether they are valid predictors at a prospective prediction time. Their definitions and availability timing require further investigation.

The sensitivity analysis is a robustness investigation, not proof that the original model is free of leakage.

### 6.5 Remaining Benchmark Work

The following items have not yet been established as completed:

- Integrated Brier Score (IBS).
- Valid time-dependent C-index evaluation.
- AUROC at 24 and 48 hours using a cohort with sufficient events.
- Joint multimodal survival-plus-RAG ablation.
- Independently verified citation-faithfulness precision.
- Complete, comparable end-to-end benchmarking across all model configurations.

Missing metrics must not be interpreted as zero or successful results.

---

## 📁 7. Datasets and Data Sources

### 7.1 SUPPORT2

Used for static tabular survival modelling.

Expected location:

```text
data/raw/support2/support2.csv
```

Processed files:

```text
data/processed/support2/
├── train.csv
├── validation.csv
└── test.csv
```

The SUPPORT2 survival duration `d.time` is measured in days.

### 7.2 MIMIC-IV Clinical Database Demo

Used for exploratory sequential ICU modelling.

Expected structure:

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

MIMIC-IV Demo is a small demonstration dataset. It does not contain the free-text clinical notes required for a MIMIC-note-based RAG experiment.

### 7.3 Clinical Guideline Corpus

```text
data/raw/clinical_documents/
```

The RAG component uses separate clinical guideline documents. Check licensing and redistribution conditions before publishing source documents.

---

## 🛠️ 8. Technology Stack

| Category          | Technologies                  |
| ----------------- | ----------------------------- |
| Programming       | Python 3.10                   |
| Machine Learning  | scikit-learn                  |
| Deep Learning     | PyTorch                       |
| Survival Analysis | lifelines, pycox, torchtuples |
| Data Processing   | pandas, NumPy, SciPy          |
| Embeddings        | Sentence Transformers         |
| Vector Search     | FAISS                         |
| Lexical Retrieval | BM25                          |
| Rank Fusion       | Reciprocal Rank Fusion        |
| Reranking         | Cross-Encoder                 |
| Backend           | FastAPI, Pydantic, Uvicorn    |
| Frontend          | HTML, CSS, JavaScript         |
| Deployment        | Docker, Docker Compose        |
| Testing           | Pytest                        |

---

## 📂 9. Repository Structure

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
│   │   ├── dashboard-overview.png
│   │   ├── coxph-prediction.png
│   │   ├── lstm-analysis.png
│   │   ├── rag-query.png
│   │   └── rag-evidence.png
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
│   ├── rag_evaluation_summary.json
│   └── rag_citation_manual_review.csv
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
└── README.md
```

Raw datasets, trained checkpoints, and generated retrieval indexes may be excluded from Git. A fresh clone requires these artifacts to be prepared locally before all inference functionality can operate.

---

## ⚙️ 10. Installation and Setup

### Requirements

- Python 3.10
- Git
- Docker Desktop (optional)
- NVIDIA GPU and compatible CUDA environment (optional for local training)

### Clone the repository

```bash
git clone https://github.com/Ravinuthala-Venkata-Siva-Prasad/Clinical-Prognosis-AI.git

cd Clinical-Prognosis-AI
```

### Create virtual environment

```powershell
uv venv --python 3.10

.\.venv\Scripts\Activate.ps1
```

### Install dependencies

```powershell
uv pip install -r requirements.txt
```

### Verify PyTorch

```bash
python -c "import torch; print(torch.__version__); print('CUDA available:', torch.cuda.is_available())"
```

---

## 🔬 11. Data Preparation and Model Training

Run the relevant scripts from the repository root after placing authorized datasets in their expected locations.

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

These steps generate local processed datasets, model checkpoints, and retrieval index artifacts.

Check each script's actual name and expected inputs before running it if the repository structure has changed.

---

## 🚀 12. Run the Application

### Start FastAPI backend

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

### Start frontend

Open another terminal:

```bash
python -m http.server 5500 --directory frontend
```

Open the dashboard:

```text
http://127.0.0.1:5500
```

Trained model files and RAG index artifacts must be available locally before the corresponding inference functionality can operate.

---

## 🐳 13. Docker Deployment

Build and start the application:

```bash
docker compose up -d --build
```

Check containers:

```bash
docker compose ps
```

View API logs:

```bash
docker compose logs --tail=100 api
```

Access:

| Service               | URL                                                          |
| --------------------- | ------------------------------------------------------------ |
| Dashboard             | [http://127.0.0.1:5500](http://127.0.0.1:5500)               |
| FastAPI Documentation | [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)     |
| Health Endpoint       | [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health) |

Stop containers:

```bash
docker compose down
```

The configured Docker API image runs on CPU. Local model training may use a GPU when the host environment supports it.

---

## 🔌 14. API Endpoints

| Method | Endpoint            | Description                                 |
| ------ | ------------------- | ------------------------------------------- |
| GET    | `/health`           | API and model availability                  |
| POST   | `/predict/coxph`    | Static CoxPH survival prediction            |
| POST   | `/predict/lstm`     | Sequential LSTM prediction                  |
| POST   | `/clinical/explain` | Clinical evidence retrieval and explanation |

Use the interactive FastAPI documentation at `/docs` to inspect request schemas and test endpoints.

---

## 🧪 15. Testing

Run automated tests:

```bash
pytest -q
```

The current tests cover basic structural and data-shape checks. They do not establish clinical validity, model calibration, fairness, safety, or real-world suitability.

---

## 📑 16. Final Technical Reports

Detailed technical documentation and evaluation files are available in the `reports/` directory.

| Report                                                                                 | Description                           |
| -------------------------------------------------------------------------------------- | ------------------------------------- |
| [Technical Report — DOCX](reports/final/Clinical_Prognosis_AI_Technical_Report.docx)   | Complete technical documentation      |
| [Technical Report — Markdown](reports/final/Clinical_Prognosis_AI_Technical_Report.md) | Markdown version of technical report  |
| [Sensitivity Analysis](reports/final/support2_sensitivity_audit_results.csv)           | SUPPORT2 feature sensitivity results  |
| [Patient Case Studies](reports/final/ten_patient_case_studies.csv)                     | Ten selected test-set examples        |
| [Survival Horizon Metrics](reports/survival_horizon_metrics.csv)                       | Survival evaluation metrics           |
| [Survival Evaluation Summary](reports/survival_evaluation_summary.json)                | Survival evaluation summary           |
| [Ablation Benchmark](reports/ablation_benchmark.csv)                                   | Model benchmark and evaluation status |
| [RAG Evaluation Cases](reports/rag_evaluation_cases.csv)                               | RAG query evaluation cases            |
| [RAG Evaluation Summary](reports/rag_evaluation_summary.json)                          | RAG evaluation summary                |
| [RAG Citation Review](reports/rag_citation_manual_review.csv)                          | Preliminary citation review records   |

Only commit files that exist and do not contain restricted patient information or licensed source material.

---

## ⚠️ 17. Limitations and Responsible Use

1. SUPPORT2 and MIMIC-IV Demo use different cohorts and outcome definitions.
2. MIMIC-IV Demo is a small dataset, and the LSTM evaluation has a low event count.
3. The Demo dataset does not contain the free-text notes required for a MIMIC-note-based RAG experiment.
4. RAG uses a separate clinical guideline corpus.
5. Citation traceability is not equivalent to semantic citation faithfulness.
6. The current RAG explanation generator is template-based.
7. Cross-Encoder relevance scores are not calibrated probabilities.
8. Integrated Brier Score has not yet been calculated.
9. The complete multimodal survival-plus-RAG benchmark has not been jointly evaluated.
10. Predictor timing and potential outcome-adjacent features require further investigation.

The system must not be used to diagnose, triage, recommend treatment, or make decisions about real patients.

Any future clinical application would require independent external validation, clinical governance, privacy and security review, and applicable regulatory assessment.

---

## 🔮 18. Future Improvements

- Evaluate survival models on larger and independent datasets.
- Investigate time-dependent evaluation using censoring-aware methods.
- Calculate IPCW-adjusted Brier scores and Integrated Brier Score.
- Improve sequential survival modelling and temporal feature extraction.
- Conduct a joint multimodal survival and RAG evaluation.
- Perform independent semantic citation-faithfulness review.
- Improve RAG abstention evaluation and evidence quality.
- Investigate predictor availability and potential leakage.
- Expand automated testing and deployment monitoring.
- Conduct external validation before considering clinical application.

---

## 👨‍💻 19. Author

**Ravinuthala Venkata Siva Prasad**

M.Tech — Computer Science and Engineering (Artificial Intelligence)

GitHub: [Ravinuthala-Venkata-Siva-Prasad](https://github.com/Ravinuthala-Venkata-Siva-Prasad)

Project Repository: [Clinical-Prognosis-AI](https://github.com/Ravinuthala-Venkata-Siva-Prasad/Clinical-Prognosis-AI)

---

\<p align="center">   \<b>Clinical Prognosis AI — Research Prototype\</b>\<br>   Survival Analysis | Deep Learning | Hybrid RAG | FastAPI | Docker \</p>

**Disclaimer:** This project is intended strictly for educational and research purposes. It is not a clinically validated system or a substitute for professional medical judgment.
## Project Screenshots

### Dashboard Overview
![Dashboard](docs/images/dashboard-overview.png)

### CoxPH Prediction
![CoxPH](docs/images/coxph-prediction.png)

### LSTM Analysis
![LSTM](docs/images/lstm-analysis.png)

### Clinical RAG Query
![RAG Query](docs/images/rag-query.png)

### Retrieved Evidence
![RAG Evidence](docs/images/rag-evidence.png)