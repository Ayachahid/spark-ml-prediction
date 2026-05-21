# ============================================================
# TRAINING.PY - Run all models via spark-submit
# ============================================================

import subprocess
import sys
import time

MODELS = [
    ("Linear Regression",  "src/models/linear_regression.py"),
    ("Decision Tree",      "src/models/decision_tree.py"),
    ("Random Forest",      "src/models/random_forest.py"),
    ("Gradient Boosting",  "src/models/gradient_boosting.py"),
    ("XGBoost",            "src/models/xgboost_model.py"),
]

def run_model(name, path):
    print(f"\n{'='*60}")
    print(f"Running: {name}")
    print(f"{'='*60}")
    t0 = time.time()
    result = subprocess.run(
        ["spark-submit", "--master", "yarn", path],
        capture_output=False
    )
    duration = time.time() - t0
    if result.returncode == 0:
        print(f"✓ {name} completed in {duration:.2f}s")
    else:
        print(f"✗ {name} FAILED (returncode={result.returncode})")
    return result.returncode == 0

if __name__ == "__main__":
    print("Starting training of all models...")
    results = []
    for name, path in MODELS:
        success = run_model(name, path)
        results.append((name, success))

    print(f"\n{'='*60}")
    print("TRAINING SUMMARY")
    print(f"{'='*60}")
    for name, success in results:
        status = "✓ OK" if success else "✗ FAILED"
        print(f"  {status}  {name}")