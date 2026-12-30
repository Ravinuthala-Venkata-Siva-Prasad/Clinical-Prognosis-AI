# 🏥 Clinical Prognosis AI

### AI-Powered Clinical Prognosis Research Using Survival Analysis, Sequential Deep Learning & Hybrid RAG

<p align="center">
  <img src="docs/images/dashboard-overview.png" alt="Clinical Prognosis AI Dashboard" width="900">
</p>

<p align="center">
  <b>Survival Analysis | Deep Learning | Hybrid RAG | FastAPI | Docker</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10-blue">
  <img src="https://img.shields.io/badge/PyTorch-Deep%20Learning-orange">
  <img src="https://img.shields.io/badge/FastAPI-Backend-green">
  <img src="https://img.shields.io/badge/Docker-Deployment-blue">
  <img src="https://img.shields.io/badge/Status-Research%20Prototype-red">
</p>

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

<p align="center">
  <img src="docs/images/dashboard-overview.png" alt="Clinical Prognosis AI Dashboard" width="900">
</p>

The main dashboard provides access to the survival prediction models and clinical RAG functionality.

### 2.2 CoxPH Survival Prediction

<p align="center">
  <img src="docs/images/coxph-prediction.png" alt="CoxPH Survival Prediction" width="900">
</p>

Displays static survival predictions generated using the Cox Proportional Hazards model.

### 2.3 Sequential LSTM Analysis

<p align="center">
  <img src="docs/images/lstm-analysis.png" alt="LSTM Sequential Analysis" width="900">
</p>

Displays sequential survival modelling using longitudinal ICU observations.

### 2.4 Clinical RAG Query

<p align="center">
  <img src="docs/images/rag-query.png" alt="Clinical RAG Query" width="900">
</p>

Allows users to submit clinical questions and retrieve relevant guideline evidence.

### 2.5 Retrieved Clinical Evidence and Citations

<p align="center">
  <img src="docs/images/rag-evidence.png" alt="Clinical RAG Evidence and Citations" width="900">
</p>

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

| Metric | Result |
|---|---:|
| Training samples | 6,373 |
| Validation samples | 1,366 |
| Test samples | 1,366 |
| Input features | 90 |
| Validation C-index | 0.8216 |
| Test C-index | 0.8285 |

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

| Metric | Result |
|---|---:|
| Hourly records | 5,140 |
| ICU stays | 140 |
| Constructed sequences | 125 |
| Observed events | 14 |
| Input sequence length | 24 hours |
| Test samples | 17 |
| Test events | 3 |
| Test C-index | 0.6296 |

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

| Component | Technology |
|---|---|
| Embedding model | all-MiniLM-L6-v2 |
| Vector search | FAISS |
| Lexical retrieval | BM25 |
| Rank fusion | RRF |
| Reranking | Cross-Encoder |
| Backend | FastAPI |

The current explanation generator is template
