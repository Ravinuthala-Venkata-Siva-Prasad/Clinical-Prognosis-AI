from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from lifelines.utils import concordance_index

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/processed/mimic_lstm_landmark.npz"
META = ROOT / "data/processed/mimic_lstm_metadata.csv"
MODEL_DIR = ROOT / "models/lstm"
PRED_DIR = ROOT / "data/predictions"

class DiscreteHazardLSTM(nn.Module):
    """LSTM encoder with discrete-time conditional hazard outputs."""
    def __init__(self, n_features, hidden=32, n_bins=8, dropout=0.15):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features, hidden_size=hidden,
            num_layers=1, batch_first=True
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, n_bins)

    def forward(self, x):
        _, (h, _) = self.lstm(x)
        return self.head(self.dropout(h[-1]))

def make_targets(duration, event, edges):
    # Discrete-time survival likelihood: each row contributes through its
    # observed interval; event rows have an event in the interval containing t.
    bins = np.digitize(duration, edges[1:-1], right=False)
    bins = np.clip(bins, 0, len(edges)-2)
    return bins.astype(np.int64)

def loss_fn(logits, event_bin, event, n_bins):
    log_h = torch.nn.functional.logsigmoid(logits)
    log_surv = torch.nn.functional.logsigmoid(-logits)
    losses = []
    for i in range(len(event_bin)):
        b = int(event_bin[i].item())
        # Survive all completed bins before observed/event bin.
        loss = -log_surv[i, :b].sum()
        if event[i] > 0.5:
            loss = loss - log_h[i, b]
        else:
            # Right-censored at bin b: survived through b.
            loss = loss - log_surv[i, b]
        losses.append(loss)
    return torch.stack(losses).mean()

def survival_at_bins(logits):
    hazards = torch.sigmoid(logits).clamp(1e-6, 1-1e-6)
    return torch.cumprod(1-hazards, dim=1)

def main():
    if not DATA.exists() or not META.exists():
        raise FileNotFoundError("Run the MIMIC extraction and landmark steps first.")
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    z = np.load(DATA)
    X, event, duration = z["X"], z["event"], z["duration"]
    meta = pd.read_csv(META)
    if len(X) < 20 or len(np.unique(event)) < 2:
        raise RuntimeError(
            f"Too little data/class diversity for a meaningful split: n={len(X)}, "
            f"events={int(event.sum())}. Report this limitation; do not overstate results."
        )
    indices = np.arange(len(X))
    # Patient-level split to prevent multiple stays for one subject crossing splits.
    subjects = meta["subject_id"].to_numpy()
    unique_subjects = np.unique(subjects)
    if len(unique_subjects) < 10:
        raise RuntimeError("Too few unique subjects for patient-level evaluation.")
    train_sub, temp_sub = train_test_split(
        unique_subjects, test_size=0.30, random_state=42
    )
    val_sub, test_sub = train_test_split(
        temp_sub, test_size=0.50, random_state=42
    )
    tr = np.where(np.isin(subjects, train_sub))[0]
    va = np.where(np.isin(subjects, val_sub))[0]
    te = np.where(np.isin(subjects, test_sub))[0]
    if min(len(tr), len(va), len(te)) == 0:
        raise RuntimeError("Empty patient-level split; cohort too small.")

    # Scale only the seven measured channels using training observations.
    scaler = StandardScaler()
    n_measured = 7
    scaler.fit(X[tr, :, :n_measured].reshape(-1, n_measured))
    Xs = X.copy()
    Xs[:, :, :n_measured] = scaler.transform(
        X[:, :, :n_measured].reshape(-1, n_measured)
    ).reshape(X.shape[0], X.shape[1], n_measured)

    # Discrete intervals are in hours after the 24-hour landmark.
    edges = np.linspace(0, max(float(np.nanmax(duration)), 48.0), 9)
    bins = make_targets(duration, event, edges)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DiscreteHazardLSTM(X.shape[2], hidden=32, n_bins=8).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

    def loader(ids, shuffle):
        ds = TensorDataset(
            torch.tensor(Xs[ids], dtype=torch.float32),
            torch.tensor(bins[ids], dtype=torch.long),
            torch.tensor(event[ids], dtype=torch.float32)
        )
        return DataLoader(ds, batch_size=min(16, len(ds)), shuffle=shuffle)

    train_loader = loader(tr, True)
    val_loader = loader(va, False)
    best_loss, best_state, patience = float("inf"), None, 12
    stale = 0
    for epoch in range(1, 101):
        model.train()
        for xb, bb, eb in train_loader:
            xb, bb, eb = xb.to(device), bb.to(device), eb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, bb, eb, 8)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        vals = []
        with torch.no_grad():
            for xb, bb, eb in val_loader:
                vals.append(loss_fn(model(xb.to(device)), bb.to(device), eb.to(device), 8).item())
        val_loss = float(np.mean(vals))
        print(f"Epoch {epoch:03d} | validation NLL {val_loss:.4f}")
        if val_loss < best_loss:
            best_loss, best_state, stale = val_loss, {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }, 0
        else:
            stale += 1
            if stale >= patience:
                print("Early stopping.")
                break
    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(Xs[te], dtype=torch.float32).to(device)).cpu()
        surv = survival_at_bins(logits).numpy()
    # Risk score: one minus survival at final discrete bin.
    risk = 1.0 - surv[:, -1]
    ci = concordance_index(duration[te], -risk, event[te])
    print(f"Test C-index (exploratory): {ci:.4f}")
    pd.DataFrame({
        "stay_id": meta.iloc[te]["stay_id"].to_numpy(),
        "subject_id": meta.iloc[te]["subject_id"].to_numpy(),
        "event": event[te],
        "duration_after_landmark_hours": duration[te],
        "predicted_risk_score": risk,
        **{f"survival_bin_{j+1}": surv[:, j] for j in range(surv.shape[1])}
    }).to_csv(PRED_DIR / "lstm_test_predictions.csv", index=False)

    torch.save({
        "state_dict": model.state_dict(),
        "n_features": X.shape[2],
        "n_bins": 8,
        "edges": edges.tolist(),
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
    }, MODEL_DIR / "discrete_hazard_lstm.pt")
    (ROOT / "reports/lstm_metrics.json").write_text(
        json.dumps({
            "test_c_index_exploratory": float(ci),
            "test_n": int(len(te)),
            "test_events": int(event[te].sum()),
            "device": str(device),
            "note": "Small MIMIC-IV Demo cohort; exploratory only."
        }, indent=2), encoding="utf-8"
    )
    print("Saved LSTM model and test predictions.")

if __name__ == "__main__":
    main()
