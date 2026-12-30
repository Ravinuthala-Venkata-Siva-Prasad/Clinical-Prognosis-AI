# Clinical Prognosis AI

A research prototype that combines **survival analysis**, **sequential deep learning**, and **hybrid clinical retrieval-augmented generation (RAG)** in a web dashboard. The project includes a static Cox proportional-hazards (CoxPH) baseline trained on SUPPORT2, an exploratory LSTM survival model built from MIMIC-IV Demo ICU observations, and a citation-grounded clinical guideline retrieval pipeline.

> **Research use only.** This project is not intended for diagnosis, treatment, triage, or real-world patient-care decisions. The models and outputs are experimental and are not clinically validated.

## Dashboard screenshots

The following images are **actual screenshots extracted from the project's dashboard screen recording**. They are included to show the implemented interface, not illustrative mockups.

### Dashboard overview

![Clinical Prognosis AI dashboard overview](docs/images/dashboard-overview.png)

### CoxPH survival prediction

![CoxPH prediction and survival risk chart](docs/images/coxph-prediction.png)

### Sequential LSTM analysis

![LSTM sequential survival analysis](docs/images/lstm-analysis.png)

### Clinical RAG query

![Clinical RAG query interface](docs/images/rag-query.png)

### Retrieved clinical evidence and citations

![Clinical RAG evidence and citations](docs/images/rag-evidence.png)

## Project highlights

- **Static survival baseline:** CoxPH model trained using preprocessed SUPPORT2 tabular data.
- **Sequential survival model:** PyTorch LSTM using 24-hour ICU vital-sign sequences constructed from MIMIC-IV Demo.
- **Hybrid clinical RAG:** Dense retrieval with FAISS, lexical retrieval with BM25, Reciprocal Rank Fusion (RRF), and cross-encoder reranking.
- **Evidence-grounded explanations:** Retrieved clinical guideline passages are returned with source references and citations.
- **API service:** FastAPI endpoints for CoxPH prediction, LSTM prediction, and clinical evidence retrieval.
- **Web dashboard:** HTML, CSS, and JavaScript frontend.
- **Containerization:** Dockerfile and Docker Compose configuration for local deployment.

## System architecture

```text
                       +-----------------------------+
                       |       Web Dashboard         |
                       |     HTML / CSS / JavaScript |
                       +--------------+--------------+
                                      |
                                      v
                       +-----------------------------+
                       |           FastAPI           |
                       |       API / Inference       |
                       +-------+-----------+---------+
                               |           |
                 +-------------+           +----------------+
                 |                                          |
                 v                                          v
       +--------------------+                    +--------------------+
       |  CoxPH Survival    |                    | LSTM Survival      |
       |  SUPPORT2 features |                    | 24-hour ICU data   |
       +--------------------+                    +--------------------+

                       +-----------------------------+
                       |       Hybrid Clinical RAG   |
                       | FAISS + BM25 + RRF +        |
                       | Cross-encoder reranking     |
                       +--------------+--------------+
                                      |
                                      v
                       +-----------------------------+
                       | Clinical guideline passages |
                       | with source citations       |
                       +-----------------------------+
```

## Models and recorded results

| Model | Dataset / cohort | Validation C-index | Test C-index |
|---|---|---:|---:|
| CoxPH | SUPPORT2 | 0.8216 | 0.8285 |
| LSTM | MIMIC-IV Demo landmark cohort | — | 0.6296 |

### How to interpret these results

- The CoxPH model is the static tabular survival baseline.
- The LSTM model is exploratory and was trained on a small MIMIC-IV Demo landmark cohort with only 14 observed events in the constructed cohort.
- The two C-index values are **not a direct head-to-head comparison**: the models use different datasets, populations, and outcome constructions.
- The LSTM result may be unstable because of the small cohort and low event count.
- These results do not establish clinical utility, calibration, or generalizability.

The repository does not claim that the full multimodal survival-plus-RAG ablation or all assignment metrics have been completed. Additional metrics such as time-dependent C-index, integrated Brier score (IBS), AUROC at 24/48 hours, citation-faithfulness precision, and end-to-end latency should only be reported after they have been computed under a documented evaluation protocol.

## Data sources

### SUPPORT2

SUPPORT2 is used for the static CoxPH baseline. Place the raw dataset at:

```text
data/raw/support2/support2.csv
```

The preprocessing pipeline creates train, validation, and test splits under `data/processed/support2/`.

**Time unit:** SUPPORT2 `d.time` is measured in days. The CoxPH prediction horizons are therefore day-based, not hour-based.

Leakage-sensitive fields including `hospdead`, `surv2m`, `surv6m`, `prg2m`, `prg6m`, `slos`, and `dnrday` are excluded from the model features.

### MIMIC-IV Clinical Database Demo

The sequential LSTM workflow uses the MIMIC-IV Demo hospital and ICU tables, including ICU stays and chart events. The expected raw directory layout is:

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

The project extracts hourly vital-sign observations and constructs 24-hour landmark sequences.

**Dataset limitation:** MIMIC-IV Demo is a small demonstration cohort, not the full MIMIC-IV database. It does not include the free-text clinical notes needed for a notes-based RAG evaluation. The RAG corpus used here is a separate collection of clinical guideline text.

### Clinical guideline corpus

Place permitted clinical guideline text files under:

```text
data/raw/clinical_documents/
```

The RAG pipeline chunks and indexes the available `.txt` files. Check the source document's license and redistribution conditions before publishing source material. Do not commit restricted or licensed documents to a public repository unless redistribution is explicitly permitted.

## Hybrid RAG pipeline

The retrieval workflow consists of:

1. **Dense retrieval:** Sentence-transformer embeddings using `sentence-transformers/all-MiniLM-L6-v2`.
2. **Vector search:** FAISS similarity search.
3. **Lexical retrieval:** BM25.
4. **Rank fusion:** Reciprocal Rank Fusion (RRF) combines retrieval rankings.
5. **Reranking:** A cross-encoder reranks candidate passages.
6. **Evidence output:** Relevant passages are returned with source and page references for citation-grounded explanations.

The current explanation generation is template-based and retrieval-grounded; it is not a validated clinical reasoning system. Cross-encoder scores are relevance scores, not probabilities. Any configured relevance/abstention threshold is heuristic unless separately calibrated and evaluated.

## Technology stack

- **Language:** Python 3.10
- **Machine learning:** PyTorch, scikit-learn
- **Survival analysis:** lifelines, pycox, torchtuples
- **Data processing:** NumPy, pandas, SciPy
- **Retrieval:** FAISS, BM25, sentence-transformers
- **API:** FastAPI, Pydantic, Uvicorn
- **Frontend:** HTML, CSS, JavaScript
- **Deployment:** Docker, Docker Compose
- **Testing:** Pytest

## Repository structure

```text
Clinical-Prognosis-AI/
├── data/
│   ├── raw/                   # Local datasets and source documents (not committed)
│   ├── processed/             # Generated patient-level data (not committed)
│   └── predictions/           # Generated patient-level predictions (not committed)
├── docs/
│   ├── images/                # Actual dashboard screenshots from the screen recording
│   └── DATA_DICTIONARY.md
├── frontend/
│   ├── app.js
│   ├── index.html
│   └── style.css
├── models/
│   ├── coxph/                 # Local trained artifacts (not committed)
│   ├── lstm/                  # Local trained artifacts (not committed)
│   └── rag/                   # Local retrieval index (not committed)
├── reports/
│   ├── coxph_metrics.csv
│   ├── lstm_metrics.json
│   ├── support2_profile.json
│   └── README.md
├── scripts/
│   └── export_dashboard_samples.py
├── src/
│   ├── api/
│   ├── data/
│   ├── rag/
│   └── survival/
├── tests/
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

## Setup

Use Python 3.10. From PowerShell in the repository root:

```powershell
uv venv --python 3.10
.\.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
```

If you intend to train locally with a supported NVIDIA CUDA environment, install the matching PyTorch build for your CUDA setup. The exact command depends on the PyTorch/CUDA version available on your machine. Verify the installation:

```powershell
python -c "import torch; print(torch.__version__); print('CUDA available:', torch.cuda.is_available())"
```

## Data preparation and training

The raw datasets are not included in this public repository. Obtain them from their authorized sources and place them in the expected local paths described above.

The project scripts include:

```powershell
python src/data/profile_support2.py
python src/data/preprocess_support2.py
python src/data/extract_mimic_vitals.py
python src/data/build_mimic_landmark.py
python src/survival/train_coxph.py
python src/survival/train_lstm.py
python src/rag/build_index.py
```

Run the scripts from the repository root. Check each script's arguments and required input files before running it. Training and index-building steps generate local artifacts under `data/processed/` and `models/`.

## Run the API and dashboard locally

The API expects the locally generated or otherwise obtained model and RAG artifacts to be present. Because those artifacts are excluded from this repository, a fresh clone is not immediately inference-ready until the required artifacts have been recreated.

Start the API from the repository root:

```powershell
uvicorn src.api.main:app --reload
```

In a second terminal, serve the frontend:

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

After creating or obtaining the model and RAG artifacts expected by the API, build and start the containers:

```powershell
docker compose up -d --build
```

Check services and logs:

```powershell
docker compose ps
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

The configured Docker API image runs on CPU. Local training may use a GPU when the host PyTorch and CUDA environment is correctly configured.

## API endpoints

| Endpoint | Purpose |
|---|---|
| `GET /health` | Reports API and model availability |
| `POST /predict/coxph` | CoxPH prediction using 90 processed numerical features |
| `POST /predict/lstm` | Sequential prediction using a 24 × 14 input sequence |
| `POST /clinical/explain` | Retrieves clinical evidence and generates a grounded explanation |

Use the interactive API documentation at `/docs` for the exact request schemas.

## Tests

Run the current automated tests:

```powershell
pytest -q
```

The current tests check basic project structure and the presence/shape of the processed LSTM landmark arrays. They do not validate clinical performance, calibration, fairness, safety, or clinical suitability.

## Limitations and responsible use

- This is a research prototype, not a medical device.
- SUPPORT2 and MIMIC-IV Demo represent different cohorts and outcome definitions.
- The MIMIC-IV Demo cohort is small, and the LSTM has a low event count.
- The Demo dataset does not provide the free-text notes required for a MIMIC-note RAG experiment.
- The RAG evidence comes from a separate clinical guideline corpus.
- Retrieval relevance scores and heuristic thresholds are not calibrated clinical probabilities.
- A fresh clone requires locally prepared datasets and model/index artifacts before all inference endpoints can operate.
- No unreported benchmark, ablation, or patient-case result should be inferred from the current metrics.

Do not use the system to diagnose, triage, recommend treatment, or make decisions about real patients. Any future clinical use would require independent external validation, appropriate clinical governance, privacy and security review, and relevant regulatory assessment.
