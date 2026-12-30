from pathlib import Path
import numpy as np

def test_project_directories_exist():
    root = Path(__file__).resolve().parents[1]
    for name in ["data", "models", "reports", "src"]:
        assert (root / name).exists()

def test_lstm_landmark_arrays_if_present():
    root = Path(__file__).resolve().parents[1]
    p = root / "data/processed/mimic_lstm_landmark.npz"
    if p.exists():
        z = np.load(p)
        assert z["X"].ndim == 3
        assert z["event"].ndim == 1
        assert z["duration"].ndim == 1
        assert len(z["X"]) == len(z["event"]) == len(z["duration"])
