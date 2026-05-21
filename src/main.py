# ============================================================
# MAIN.PY - SPARK ML COMPARISON PIPELINE (FINAL VERSION)
# ============================================================

import subprocess
import sys
import re


# ============================================================
# RUN MODEL + EXTRACT METRICS
# ============================================================
def run_model(name, path):

    print("\n" + "=" * 70)
    print(f"RUNNING: {name}")
    print("=" * 70)

    result = subprocess.run(
        ["spark-submit", path],
        capture_output=True,
        text=True
    )

    output = result.stdout

    if result.returncode != 0:
        print(f"❌ ERROR in {name}")
        print(result.stderr)
        return None

    # ========================================================
    # EXTRACT RMSE & R2 FROM OUTPUT
    # ========================================================
    rmse_match = re.search(r"RMSE\s*:\s*([0-9.]+)", output)
    r2_match = re.search(r"R2\s*:\s*([0-9.]+)", output)

    if not rmse_match or not r2_match:
        print(f"⚠ Could not extract metrics for {name}")
        return None

    metrics = {
        "rmse": float(rmse_match.group(1)),
        "r2": float(r2_match.group(1))
    }

    print(f"✔ RMSE = {metrics['rmse']}")
    print(f"✔ R2   = {metrics['r2']}")

    return metrics


# ============================================================
# MAIN PIPELINE
# ============================================================
def main():

    models = [
        ("Linear Regression",  "src/models/linear_regression.py"),
        ("Decision Tree",      "src/models/decision_tree.py"),
        ("Random Forest",      "src/models/random_forest.py"),
        ("Gradient Boosting",  "src/models/gradient_boosting.py"),
        ("XGBoost",            "src/models/xgboost_model.py"),
    ]

    results = {}

    print("\n==============================")
    print("TRAINING ALL MODELS")
    print("==============================")

    # ========================================================
    # RUN ALL MODELS
    # ========================================================
    for name, path in models:
        metrics = run_model(name, path)

        if metrics:
            results[name] = metrics

    # ========================================================
    # COMPARE MODELS
    # ========================================================
    print("\n==============================")
    print("MODEL COMPARISON")
    print("==============================")

    for name, metrics in results.items():
        print(f"\n{name}")
        print(f"   RMSE: {metrics['rmse']}")
        print(f"   R2  : {metrics['r2']}")

    # ========================================================
    # FIND BEST MODEL
    # ========================================================
    if results:

        best_model = max(results.items(), key=lambda x: x[1]["r2"])

        print("\n==============================")
        print("BEST MODEL")
        print("==============================")

        print(f"Model : {best_model[0]}")
        print(f"R2    : {best_model[1]['r2']}")
        print(f"RMSE  : {best_model[1]['rmse']}")

    else:
        print("❌ No valid results found")


# ============================================================
if __name__ == "__main__":
    main()