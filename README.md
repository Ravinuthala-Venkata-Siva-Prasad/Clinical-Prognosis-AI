# 🏥 Clinical Prognosis AI

### AI-Powered Clinical Prognosis Research Using Survival Analysis, Sequential Deep Learning & Hybrid RAG

<p align="center">
  <img src="docs/images/dashboard-overview.png" alt="Clinical Prognosis AI Dashboard" width="950">
</p>

<p align="center">
  <b>CoxPH | LSTM | Hybrid RAG | FastAPI | Docker</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10-blue">
  <img src="https://img.shields.io/badge/PyTorch-Deep%20Learning-orange">
  <img src="https://img.shields.io/badge/FastAPI-Backend-green">
  <img src="https://img.shields.io/badge/Docker-Deployment-blue">
  <img src="https://img.shields.io/badge/Status-Research%20Prototype-red">
</p>

---

## 1. Project Overview

Clinical Prognosis AI is a research prototype combining survival analysis, sequential deep learning, and Retrieval-Augmented Generation (RAG) to explore clinical prognosis.

The project implements three major components:

- **Static Survival Analysis:** Cox Proportional Hazards (CoxPH) model trained using the SUPPORT2 dataset.
- **Sequential Survival Analysis:** PyTorch LSTM model using longitudinal ICU observations from the MIMIC-IV Clinical Database Demo.
- **Hybrid Clinical RAG:** Clinical guideline retrieval using FAISS, BM25, Reciprocal Rank Fusion (RRF), and Cross-Encoder reranking.

The application integrates these components through a FastAPI backend and an interactive HTML, CSS, and JavaScript dashboard.

> ⚠️ **Research Disclaimer:** This project is intended strictly for educational and research purposes. It is not a medical device and must not be used for diagnosis, treatment, triage, or real-world patient-care decisions. The models and outputs are experimental and have not been clinically validated.

## 2. Project Highlights

- Static tabular survival prediction using CoxPH.
- Sequential survival modelling using PyTorch LSTM.
- Time-dependent survival probability estimation.
- Longitudinal ICU vital-sign processing.
- Hybrid dense and lexical clinical information retrieval.
- FAISS vector search and BM25 retrieval.
- Reciprocal Rank Fusion and Cross-Encoder reranking.
- Evidence-grounded explanations with source citations.
- REST API development using FastAPI.
- Interactive web dashboard.
- Docker-based application deployment.
- Model evaluation, sensitivity analysis, and technical reporting.

---

## 3. Dashboard Screenshots

### 3.1 Dashboard Overview

<p align="center">
  <img src="docs/images/dashboard-overview.png" alt="Dashboard Overview" width="950">
</p>

The main dashboard provides access to the survival prediction models and clinical RAG functionality.

### 3.2 CoxPH Survival Prediction

<p align="center">
  <img src="docs/images/coxph-prediction.png" alt="CoxPH Survival Prediction" width="950">
</p>

Displays static survival predictions generated using the Cox Proportional Hazards model.

### 3.3 Sequential LSTM Analysis

<p align="center">
  <img src="docs/images/lstm-analysis.png" alt="LSTM Sequential Survival Analysis" width="950">
</p>

Displays sequential survival modelling based on longitudinal ICU observations.

### 3.4 Clinical RAG Query

<p align="center">
  <img src="docs/images/rag-query.png" alt="Clinical RAG Query" width="950">
</p>

Allows users to submit clinical questions and retrieve relevant clinical guideline evidence.

### 3.5 Retrieved Clinical Evidence and Citations

<p align="center">
  <img src="docs/images/rag-evidence.png" alt="Retrieved Clinical Evidence" width="950">
</p>

Displays retrieved guideline passages with source references and page citations.

---

## 4. System Architecture

```text
                         USER
                           |
                           v
                +----------------------+
                |    Web Dashboard     |
                |   HTML / CSS / JS    |
                +----------+-----------+
                           |
                           v
                +----------------------+
                |       FastAPI        |
                |   API / Inference    |
                +----------+-----------+
                           |
             +-------------+-------------+
             |             |             |
             v             v             v
        +---------+   +---------+   +-----------+
        |  CoxPH  |   |  LSTM   |   | Hybrid RAG|
        |  Model  |   |  Model  |   |           |
        +---------+   +---------+   +-----------+
             |             |             |
             v             v             v
          SUPPORT2      MIMIC-IV      Clinical
          Dataset        Demo         Guidelines
                                         |
                                         v
                                +----------------+
                                | FAISS + BM25   |
                                +----------------+
                                         |
                                         v
                                +----------------+
                                |      RRF       |
                                +----------------+
                                         |
                                         v
                                +----------------+
                                | Cross-Encoder  |
                                |   Reranking    |
                                +----------------+
                                         |
                                         v
                                +----------------+
                                | Evidence and   |
                                | Citations      |
                                +----------------+
```

### Architecture Components

| Component | Responsibility |
|---|---|
| Web Dashboard | User interaction and visualization |
| FastAPI | API routing and model inference |
| CoxPH | Static tabular survival prediction |
| LSTM | Sequential ICU survival modelling |
| FAISS | Dense vector retrieval |
| BM25 | Lexical information retrieval |
| RRF | Combines retrieval rankings |
| Cross-Encoder | Reranks retrieved passages |
| RAG Explanation | Returns evidence-grounded explanations |

---

## 5. Static Survival Analysis — CoxPH

The Cox Proportional Hazards model provides the static tabular survival baseline.

**Dataset:** SUPPORT2

### Implementation

- Data profiling and exploration.
- Missing-value imputation.
- Numerical feature scaling.
- Categorical feature encoding.
- Training, validation, and test splitting.
- CoxPH model training.
- Survival probability estimation.
- Risk score generation.

### Prediction Horizons

- 30 days
- 90 days
- 180 days
- 365 days

### Recorded Results

| Metric | Result |
|---|---:|
| Training samples | 6,373 |
| Validation samples | 1,366 |
| Test samples | 1,366 |
| Input features | 90 |
| Validation C-index | 0.8216 |
| Test C-index | 0.8285 |

The model produces predicted risk scores and survival probability estimates at the specified time horizons.

### CoxPH Time-Horizon Evaluation

| Horizon | AUROC | Brier Score |
|---|---:|---:|
| 30 days | 0.9561 | 0.0824 |
| 90 days | 0.9558 | 0.0855 |
| 180 days | 0.9091 | 0.1191 |
| 365 days | 0.8805 | 0.1406 |

**Evaluation note:** Brier scores are complete-case estimates and are not IPCW-adjusted. Integrated Brier Score has not yet been calculated. AUROC calculations exclude patients censored before the evaluated horizon.

---

## 6. Sequential Survival Analysis — LSTM

The sequential model explores how longitudinal ICU observations can be used for survival prediction.

**Dataset:** MIMIC-IV Clinical Database Demo.

### Input Features

- Heart rate
- Respiratory rate
- Oxygen saturation (SpO2)
- Systolic blood pressure
- Diastolic blood pressure
- Mean blood pressure
- Body temperature

### Model Configuration

- Framework: PyTorch
- Architecture: LSTM
- Input sequence: 24 hours
- Prediction: Discrete-time survival estimates

### Recorded Cohort

| Metric | Result |
|---|---:|
| Hourly records | 5,140 |
| ICU stays | 140 |
| Constructed sequences | 125 |
| Observed events | 14 |
| Input sequence shape | 24 × 14 |
| Test samples | 17 |
| Test events | 3 |
| Test C-index | 0.6296 |

The LSTM model generates survival estimates over discrete time intervals.

**Important limitation:** The MIMIC-IV Demo cohort is small. The LSTM result is exploratory and should not be interpreted as evidence of clinical performance or generalizability.

### Short-Horizon Evaluation Limitation

The current test cohort does not contain observed events within the first 24-hour and 48-hour evaluation horizons. Therefore, AUROC at these horizons cannot be meaningfully calculated from the current test cohort.

The model's discrete survival intervals also do not provide independently validated 24-hour and 48-hour risk estimates.

---

## 7. Hybrid Clinical RAG

The RAG component retrieves relevant clinical guideline passages and returns evidence-grounded explanations.

### Retrieval Pipeline

1. Query embedding using Sentence Transformers.
2. Dense retrieval using FAISS.
3. Lexical retrieval using BM25.
4. Reciprocal Rank Fusion (RRF).
5. Cross-Encoder reranking.
6. Evidence selection.
7. Source and page citation output.
8. Template-based explanation generation.

### Models and Tools

| Component | Technology |
|---|---|
| Embedding model | all-MiniLM-L6-v2 |
| Vector search | FAISS |
| Lexical search | BM25 |
| Rank fusion | RRF |
| Reranking | Cross-Encoder |
| Explanation generation | Template-based |
| Backend | FastAPI |

### RAG Evaluation

| Metric | Result |
|---|---:|
| Evaluation queries | 5 |
| Successful queries | 5 |
| Abstentions | 0 |
| Retrieved passages | 15 |
| Citation traceability | 5/5 queries |
| Mean retrieval latency | 1,072.09 ms |
| Mean end-to-end latency | 978.74 ms |

**Important evaluation distinction:** Citation traceability means the citations can be traced to retrieved passages. It does not establish semantic citation faithfulness. Independent manual verification is still required.

The current explanation generator is template-based. It is not an independently validated clinical reasoning model.

---

## 8. Model Benchmark and Sensitivity Analysis

### 8.1 Survival Model Comparison

| Model | Dataset | Test C-index | Status |
|---|---|---:|---|
| CoxPH | SUPPORT2 | 0.8285 | Evaluated |
| LSTM | MIMIC-IV Demo | 0.6296 | Exploratory |
| Multimodal Survival + RAG | Not jointly evaluated | N/A | Pending |

The CoxPH and LSTM results are not directly comparable because they use different datasets, populations, and outcome constructions.

### 8.2 SUPPORT2 Sensitivity Analysis

A separate sensitivity audit investigated the effect of excluding potentially outcome-adjacent predictors.

| Feature Configuration | Features | Validation C-index | Test C-index |
|---|---:|---:|---:|
| Current features | 90 | 0.8216 | 0.8285 |
| Excluding SFD M2 | 85 | 0.7947 | 0.7991 |
| Excluding SFD M2 and DNR | 82 | 0.7635 | 0.7580 |

Removing these variables reduces predictive performance.

This demonstrates that these variables contain predictive information. However, their definitions and availability timing require further investigation before prospective validity can be established.

The sensitivity analysis is a robustness investigation, not proof that the original model is free of leakage.

### 8.3 Remaining Evaluation Work

The following metrics and experiments have not yet been established as completed:

- Integrated Brier Score (IBS) with appropriate censoring adjustment.
- Time-dependent C-index evaluation for the sequential model.
- Valid 24-hour and 48-hour AUROC evaluation using a sufficiently informative test cohort.
- Calibration analysis of predicted survival probabilities.
- Independent semantic citation-faithfulness evaluation.
- Complete ablation comparison across static, sequential, and combined approaches.
- Joint multimodal survival and RAG evaluation.
- Expanded patient-level evaluation on a larger dataset.

These are identified as remaining research and evaluation tasks rather than completed results.

---

## 9. Patient-Level Case Analysis

Ten illustrative patient cases were generated from the SUPPORT2 test predictions.

The case analysis includes:

- Patient reference identifiers.
- Clinical diagnostic category.
- Observed event indicator.
- Observed follow-up duration.
- Predicted risk at selected horizons.
- Comparison of predicted risk with observed outcomes.

The case studies are intended to illustrate model behaviour and prediction variation. They are not clinical assessments or recommendations.

**Data-quality observations:**

- Some selected cases contain missing clinical values.
- Some records contain zero-valued measurements that require interpretation.
- Outcome-adjacent predictors require further review.
- Predicted risk values must not be interpreted as certainty of an individual outcome.

The ten-case analysis is available in the project reports directory.

---

## 10. API Development

The backend is implemented using FastAPI.

### Available Endpoints

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | GET | API and model availability |
| `/predict/coxph` | POST | CoxPH survival prediction |
| `/predict/lstm` | POST | Sequential LSTM prediction |
| `/clinical/explain` | POST | Clinical RAG evidence retrieval |
| `/docs` | GET | Interactive API documentation |

### Start the API

```bash
uvicorn src.api.main:app --reload --host 127.0.0.1 --port 8000
```

Open the interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

### Health Check

```bash
curl http://127.0.0.1:8000/health
```

### API Input Notes

**CoxPH**

The CoxPH endpoint expects the patient reference and the 90 model input features (`x000` through `x089`).

**LSTM**

The LSTM endpoint expects a patient reference and a sequential input containing 24 time steps and 14 features.

**Clinical RAG**

The clinical explanation endpoint accepts:

- Patient reference.
- Patient risk-factor information.
- Clinical question.

The RAG endpoint returns retrieved evidence and source citations when sufficient evidence is available. It can abstain when retrieved evidence does not meet its configured conditions.

---

## 11. Frontend Dashboard

The project includes an interactive web dashboard built using:

- HTML5
- CSS3
- JavaScript
- FastAPI REST API

### Dashboard Features

- CoxPH prediction interface.
- Sequential LSTM analysis interface.
- Clinical RAG question interface.
- Evidence and citation display.
- API connectivity.

### Run the Frontend

Start the API first, then serve the frontend directory.

For example, using Python:

```bash
python -m http.server 5500 --directory frontend
```

Open:

```text
http://127.0.0.1:5500
```

The frontend communicates with the FastAPI backend at:

```text
http://127.0.0.1:8000
```

---

## 12. Docker Deployment

The application includes Docker-based deployment configuration.

### Build the Docker Image

```bash
docker build -t clinical-prognosis-ai .
```

### Run the API Container

```bash
docker run -d --name clinical-prognosis-api -p 8000:8000 clinical-prognosis-ai
```

### Docker Compose

If using the provided Docker Compose configuration:

```bash
docker compose up --build -d
```

Check running containers:

```bash
docker ps
```

Check API health:

```bash
curl http://127.0.0.1:8000/health
```

Stop the containers:

```bash
docker compose down
```

**Deployment note:** The Docker configuration uses CPU inference. Local GPU training and Docker CPU inference are separate execution environments.

---

## 13. Project Structure

```text
Clinical-Prognosis-AI/
│
├── data/
│   ├── raw/
│   │   ├── support2/
│   │   └── mimic-iv-demo/
│   │
│   └── processed/
│       ├── support2/
│       ├── mimic_hourly_vitals.csv
│       ├── mimic_lstm_landmark.npz
│       └── mimic_lstm_metadata.csv
│
├── docs/
│   ├── images/
│   │   ├── dashboard-overview.png
│   │   ├── coxph-prediction.png
│   │   ├── lstm-analysis.png
│   │   ├── rag-query.png
│   │   └── rag-evidence.png
│   │
│   └── DATA_DICTIONARY.md
│
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── app.js
│
├── models/
│   ├── coxph/
│   │   ├── coxph_model.pkl
│   │   └── coxph_coefficients.csv
│   │
│   ├── lstm/
│   │   └── discrete_hazard_lstm.pt
│   │
│   └── rag/
│       ├── bm25.pkl
│       ├── clinical.faiss
│       └── documents.pkl
│
├── reports/
│   ├── ten_patient_case_studies.csv
│   ├── ten_patient_case_studies.md
│   ├── support2_sensitivity_audit.csv
│   ├── support2_sensitivity_audit.json
│   ├── survival_horizon_metrics.csv
│   ├── survival_evaluation_summary.json
│   ├── rag_evaluation_cases.csv
│   ├── rag_evaluation_summary.json
│   └── rag_citation_manual_review.csv
│
├── scripts/
│   ├── inspect_support2_mapping.py
│   ├── run_support2_sensitivity_audit.py
│   ├── generate_patient_cases.py
│   └── export_rag_evidence.py
│
├── src/
│   ├── api/
│   │   └── main.py
│   │
│   ├── data/
│   │   ├── profile_support2.py
│   │   ├── preprocess_support2.py
│   │   ├── extract_mimic_vitals.py
│   │   └── build_mimic_landmark.py
│   │
│   ├── rag/
│   │   ├── build_index.py
│   │   ├── retrieval.py
│   │   ├── explain.py
│   │   └── rag_retrieval_demo.py
│   │
│   └── survival/
│       ├── train_coxph.py
│       └── train_lstm.py
│
├── tests/
│   └── test_project.py
│
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .dockerignore
├── .gitignore
└── README.md
```

*Note: This is a logical overview of the project structure. Local datasets, generated files, and model artifacts may be excluded from Git through `.gitignore`.*

---

## 14. Installation and Setup

### Prerequisites

- Python 3.10
- Git
- Docker Desktop
- Windows, Linux, or macOS
- NVIDIA GPU is optional for local model training.

### Clone the Repository

```bash
git clone https://github.com/Ravinuthala-Venkata-Siva-Prasad/Clinical-Prognosis-AI.git

cd Clinical-Prognosis-AI
```

### Create a Virtual Environment

Windows PowerShell:

```powershell
python -m venv .venv

.\.venv\Scripts\Activate.ps1
```

### Install Dependencies

```bash
python -m pip install --upgrade pip

pip install -r requirements.txt
```

### Dataset Preparation

The project uses:

1. SUPPORT2 clinical survival dataset.
2. MIMIC-IV Clinical Database Demo.

Place the datasets in their respective directories under:

```text
data/raw/
```

The MIMIC-IV dataset requires appropriate access and compliance with its data-use conditions. Do not commit restricted or sensitive patient data to a public repository.

### Model Artifacts

The trained models and RAG index are required for inference.

If these artifacts are not included in a fresh repository clone, generate them using the project training and indexing scripts after preparing the required datasets and clinical documents.

---

## 15. Testing

The project includes structural tests using Pytest.

Run:

```bash
pytest -v
```

These tests check project components and basic functionality. Passing structural tests does not establish clinical validity, model calibration, or predictive generalizability.

---

## 16. Datasets and Research Resources

### SUPPORT2

Used for static tabular survival modelling.

The dataset contains clinical variables and survival follow-up information.

### MIMIC-IV Clinical Database Demo

Used for exploratory longitudinal ICU vital-sign processing and sequential survival modelling.

The demonstration dataset is substantially smaller than the full MIMIC-IV database. Its limited number of observations and events restricts the conclusions that can be drawn from the LSTM experiment.

### Clinical Guidelines

Clinical guideline documents are used as the knowledge source for the hybrid RAG component.

The RAG knowledge base is separate from the MIMIC-IV Demo dataset. It should not be interpreted as a collection of MIMIC clinical notes.

---

## 17. Limitations and Responsible Use

This project has several important limitations:

1. The SUPPORT2 and MIMIC-IV Demo experiments use different datasets and outcome definitions.
2. The MIMIC-IV Demo cohort is small and provides limited evidence for sequential model evaluation.
3. The current LSTM test cohort contains only three observed events.
4. The current CoxPH Brier scores are not IPCW-adjusted.
5. The integrated Brier Score has not yet been established.
6. Potentially outcome-adjacent SUPPORT2 variables require additional definition and timing review.
7. RAG citation traceability does not establish semantic faithfulness.
8. The explanation generator is template-based rather than a validated clinical reasoning system.
9. Joint multimodal survival and RAG performance has not been evaluated.
10. The complete system has not undergone external clinical validation.

**This project is a research and educational prototype only. It must not be used to make medical decisions or provide patient-care recommendations.**

---

## 18. Future Improvements

Potential future research directions include:

- Larger longitudinal clinical datasets.
- More robust sequential survival architectures.
- DeepHit and alternative discrete-time survival models.
- Proper censoring-adjusted survival evaluation.
- Calibration and uncertainty analysis.
- Expanded patient-level evaluation.
- More comprehensive RAG benchmark datasets.
- Independent citation-faithfulness assessment.
- Improved abstention evaluation.
- Joint multimodal survival and clinical evidence integration.
- External validation on independent datasets.

---

## 19. Author

**Ravinuthala Venkata Siva Prasad**

M.Tech — Computer Science and Engineering (Artificial Intelligence)

### GitHub

https://github.com/Ravinuthala-Venkata-Siva-Prasad

### Project Repository

https://github.com/Ravinuthala-Venkata-Siva-Prasad/Clinical-Prognosis-AI

---

## 20. Acknowledgements

This research prototype uses publicly available research datasets and software libraries, subject to their respective access requirements and licenses.

The project acknowledges the researchers and organizations responsible for the SUPPORT2 dataset, MIMIC-IV, clinical guideline publications, PyTorch, FastAPI, FAISS, and the open-source machine-learning ecosystem.

---

<p align="center">
  <b>Clinical Prognosis AI — Survival Analysis + Sequential Deep Learning + Hybrid RAG</b>
</p>

<p align="center">
  Built for AI research, experimentation, and learning.
</p>