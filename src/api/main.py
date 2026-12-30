from pathlib import Path
import sys
import pickle

import numpy as np
import pandas as pd
import torch

from torch import nn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Dict


# ============================================================
# PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

COXPH_PATH = ROOT / "models" / "coxph" / "coxph_model.pkl"
LSTM_PATH = ROOT / "models" / "lstm" / "discrete_hazard_lstm.pt"
RAG_PATH = ROOT / "models" / "rag"

RAG_SOURCE = ROOT / "src" / "rag"
sys.path.insert(0, str(RAG_SOURCE))


# ============================================================
# FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="Clinical Prognosis Research API",
    description=(
        "Integrated CoxPH, LSTM and Hybrid Clinical RAG "
        "research demonstration. Not for clinical decision-making."
    ),
    version="1.0.0"
)

# CORS configuration for HTML frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5500",
        "http://localhost:5500"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# LSTM ARCHITECTURE
# ============================================================

class DiscreteHazardLSTM(nn.Module):

    def __init__(
        self,
        n_features,
        hidden=32,
        n_bins=8,
        dropout=0.15
    ):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden,
            num_layers=1,
            batch_first=True
        )

        self.dropout = nn.Dropout(dropout)

        self.head = nn.Linear(hidden, n_bins)

    def forward(self, x):

        _, (h, _) = self.lstm(x)

        return self.head(self.dropout(h[-1]))


# ============================================================
# DEVICE AND MODEL VARIABLES
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

coxph_model = None
lstm_model = None

lstm_scaler_mean = None
lstm_scaler_scale = None
lstm_edges = None

rag_generator = None


# ============================================================
# LOAD COXPH MODEL
# ============================================================

def load_coxph():

    global coxph_model

    if coxph_model is None:

        if not COXPH_PATH.exists():
            raise FileNotFoundError(
                f"CoxPH model not found: {COXPH_PATH}"
            )

        with open(COXPH_PATH, "rb") as file:
            coxph_model = pickle.load(file)

    return coxph_model


# ============================================================
# LOAD LSTM MODEL
# ============================================================

def load_lstm():

    global lstm_model
    global lstm_scaler_mean
    global lstm_scaler_scale
    global lstm_edges

    if lstm_model is None:

        if not LSTM_PATH.exists():
            raise FileNotFoundError(
                f"LSTM checkpoint not found: {LSTM_PATH}"
            )

        checkpoint = torch.load(
            LSTM_PATH,
            map_location=device,
            weights_only=False
        )

        lstm_model = DiscreteHazardLSTM(
            n_features=checkpoint["n_features"],
            hidden=32,
            n_bins=checkpoint["n_bins"]
        ).to(device)

        lstm_model.load_state_dict(
            checkpoint["state_dict"]
        )

        lstm_model.eval()

        lstm_scaler_mean = np.asarray(
            checkpoint["scaler_mean"],
            dtype=np.float32
        )

        lstm_scaler_scale = np.asarray(
            checkpoint["scaler_scale"],
            dtype=np.float32
        )

        lstm_edges = np.asarray(
            checkpoint["edges"],
            dtype=np.float32
        )

        if len(lstm_scaler_mean) != 7:
            raise ValueError("Unexpected LSTM scaler dimensions.")

        if len(lstm_scaler_scale) != 7:
            raise ValueError("Unexpected LSTM scaler dimensions.")

        if np.any(lstm_scaler_scale <= 0):
            raise ValueError("Invalid LSTM scaler values.")

        if len(lstm_edges) != checkpoint["n_bins"] + 1:
            raise ValueError("Invalid LSTM time interval edges.")

    return lstm_model


# ============================================================
# LOAD CLINICAL RAG
# ============================================================

def load_rag():

    global rag_generator

    if rag_generator is None:

        if not RAG_PATH.exists():
            raise FileNotFoundError(
                f"RAG index not found: {RAG_PATH}"
            )

        from explain import ClinicalExplanationGenerator

        rag_generator = ClinicalExplanationGenerator()

    return rag_generator


# ============================================================
# REQUEST SCHEMAS
# ============================================================

class CoxPHRequest(BaseModel):

    patient_id: str = Field(
        min_length=1,
        max_length=100
    )

    features: Dict[str, float]


class LSTMRequest(BaseModel):

    patient_id: str = Field(
        min_length=1,
        max_length=100
    )

    sequence: List[List[float]]


class ClinicalExplanationRequest(BaseModel):

    patient_id: str = Field(
        min_length=1,
        max_length=100
    )

    risk_factors: Dict[str, str]

    clinical_question: str = Field(
        min_length=5,
        max_length=1000
    )


# ============================================================
# HEALTH ENDPOINT
# ============================================================

@app.get("/")
def home():

    return {
        "message": "Clinical Prognosis AI API",
        "version": "1.0.0",
        "documentation": "/docs",
        "mode": "research_only"
    }


@app.get("/health")
def health():

    return {
        "status": "ok",
        "mode": "research_only",
        "device": str(device),

        "models": {
            "coxph": COXPH_PATH.exists(),
            "lstm": LSTM_PATH.exists(),
            "rag": RAG_PATH.exists()
        }
    }


# ============================================================
# COXPH PREDICTION
# ============================================================

@app.post("/predict/coxph")
def predict_coxph(req: CoxPHRequest):

    try:

        model = load_coxph()

        expected_features = list(model.params_.index)

        if set(req.features.keys()) != set(expected_features):

            raise HTTPException(
                status_code=422,
                detail={
                    "message": "Incorrect CoxPH feature names.",
                    "expected_feature_count": len(expected_features),
                    "provided_feature_count": len(req.features),
                    "expected_features": expected_features
                }
            )

        X = pd.DataFrame(
            [[req.features[name] for name in expected_features]],
            columns=expected_features
        )

        if not np.isfinite(
            X.to_numpy(dtype=float)
        ).all():

            raise HTTPException(
                status_code=422,
                detail="Features must contain finite numeric values."
            )

        risk = float(
            model.predict_partial_hazard(X).iloc[0]
        )

        horizons = [30, 90, 180, 365]

        survival = model.predict_survival_function(
            X,
            times=horizons
        )

        results = {}

        for horizon in horizons:

            probability = float(
                survival.loc[horizon].iloc[0]
            )

            results[f"{horizon}_days"] = {
                "survival_probability": probability,
                "death_risk": 1.0 - probability
            }

        return {
            "patient_id": req.patient_id,
            "model": "SUPPORT2_CoxPH",
            "relative_risk_score": risk,
            "predictions": results,
            "research_only": True,
            "warning": "Not clinically validated."
        }

    except HTTPException:
        raise

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"CoxPH prediction failed: {str(e)}"
        )


# ============================================================
# LSTM SEQUENTIAL PREDICTION
# ============================================================

@app.post("/predict/lstm")
def predict_lstm(req: LSTMRequest):

    try:

        model = load_lstm()

        sequence = np.asarray(
            req.sequence,
            dtype=np.float32
        )

        expected_features = model.lstm.input_size

        if sequence.shape != (24, expected_features):

            raise HTTPException(
                status_code=422,
                detail=(
                    f"Expected sequence shape (24, {expected_features}), "
                    f"received {sequence.shape}."
                )
            )

        if not np.isfinite(sequence).all():

            raise HTTPException(
                status_code=422,
                detail="Sequence contains invalid numeric values."
            )

        # Scale first seven measured channels.
        sequence[:, :7] = (
            sequence[:, :7] - lstm_scaler_mean
        ) / lstm_scaler_scale

        tensor = torch.tensor(
            sequence[np.newaxis, :, :],
            dtype=torch.float32
        ).to(device)

        with torch.no_grad():

            logits = model(tensor)

            hazards = torch.sigmoid(logits).clamp(
                1e-6,
                1 - 1e-6
            )

            survival = torch.cumprod(
                1 - hazards,
                dim=1
            )

        survival = survival.cpu().numpy()[0]

        results = []

        for index, probability in enumerate(survival):

            results.append({
                "bin": index + 1,

                "interval_start_hours": float(
                    lstm_edges[index]
                ),

                "interval_end_hours": float(
                    lstm_edges[index + 1]
                ),

                "survival_probability": float(probability),

                "event_risk": float(
                    1.0 - probability
                )
            })

        return {
            "patient_id": req.patient_id,
            "model": "MIMIC_IV_DiscreteHazardLSTM",
            "predictions": results,

            "relative_risk_score": float(
                1.0 - survival[-1]
            ),

            "device": str(device),
            "research_only": True,

            "warning": (
                "Exploratory model trained on a small MIMIC-IV "
                "Demo cohort. Not clinically validated."
            )
        }

    except HTTPException:
        raise

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"LSTM prediction failed: {str(e)}"
        )


# ============================================================
# CLINICAL RAG EXPLANATION
# ============================================================

@app.post("/clinical/explain")
def clinical_explanation(
    req: ClinicalExplanationRequest
):

    try:

        generator = load_rag()

        result = generator.generate(
            patient_id=req.patient_id,
            risk_factors=req.risk_factors,
            clinical_question=req.clinical_question,
            top_k=3
        )

        return {
            **result,

            "research_only": True,

            "warning": (
                "Retrieved guideline passages are provided "
                "for research and human review, not individual "
                "diagnosis or treatment."
            )
        }

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"Clinical RAG failed: {str(e)}"
        )


# ============================================================
# BACKWARD-COMPATIBLE EXPLANATION ENDPOINT
# ============================================================

@app.post("/explanation")
def explanation(
    req: ClinicalExplanationRequest
):

    return clinical_explanation(req)