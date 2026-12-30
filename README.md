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

**Evaluation note:** Brier scores are complete-case estimates and are not IPCW-adjusted. Integrated Brier Score has not yet been calculated.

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

- Integrated Brier