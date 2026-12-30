import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

STEPS = {
    "profile": [
        ["src/data/profile_support2.py"],
    ],
    "support2": [
        ["src/data/preprocess_support2.py"],
        ["src/survival/train_coxph.py"],
    ],
    "mimic": [
        ["src/data/extract_mimic_vitals.py"],
        ["src/data/build_mimic_landmark.py"],
    ],
    "lstm": [
        ["src/survival/train_lstm.py"],
    ],
    "test": [
        ["-m", "pytest", "-q"],
    ],
}

def run(command):
    cmd = [sys.executable, *command]
    print("\n>>>", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)

def main():
    parser = argparse.ArgumentParser(description="Clinical Prognosis AI pipeline")
    parser.add_argument(
        "--step",
        choices=["all", *STEPS.keys()],
        default="all",
    )
    args = parser.parse_args()

    sequence = (
        ["profile", "support2", "mimic", "lstm", "test"]
        if args.step == "all"
        else [args.step]
    )

    for step in sequence:
        print(f"\n{'=' * 60}\nRUNNING: {step.upper()}\n{'=' * 60}", flush=True)
        for command in STEPS[step]:
            run(command)

    print("\nPipeline stages completed.")

if __name__ == "__main__":
    main()
