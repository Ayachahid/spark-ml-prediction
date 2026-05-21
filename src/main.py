# ============================================================
# MAIN.PY
# ============================================================

import subprocess
import sys


def main():

    models = [
        "models/linear_regression.py",
        "models/decision_tree.py",
        "models/random_forest.py",
        "models/gradient_boosting.py",
        "models/xgboost_model.py"
    ]

    for model in models:
        print(f"\nRunning {model}...")

        result = subprocess.run([sys.executable, model])

        if result.returncode != 0:
            print(f"Error while executing {model}")
        else:
            print(f"{model} completed successfully")

    print("\nAll models executed successfully!")


if __name__ == "__main__":
    main()