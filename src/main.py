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
    # EXTRACT RMSE, R2 & TIME FROM OUTPUT
    # FIX: ajout de l'extraction du temps d'entraînement
    # ========================================================
    rmse_match = re.search(r"RMSE\s*:\s*([0-9.]+)", output)
    r2_match   = re.search(r"R2\s*:\s*([0-9.]+)", output)
    time_match = re.search(r"TIME\s*:\s*([0-9.]+)", output)

    if not rmse_match or not r2_match:
        print(f"⚠ Could not extract metrics for {name}")
        return None

    metrics = {
        "rmse":          float(rmse_match.group(1)),
        "r2":            float(r2_match.group(1)),
        "training_time": float(time_match.group(1)) if time_match else None
    }

    print(f"✔ RMSE = {metrics['rmse']}")
    print(f"✔ R2   = {metrics['r2']}")
    if metrics["training_time"] is not None:
        print(f"✔ TIME = {metrics['training_time']:.2f} seconds")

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
    # FIX: try/except ajouté pour robustesse
    # ========================================================
    for name, path in models:
        try:
            metrics = run_model(name, path)
            if metrics:
                results[name] = metrics
        except Exception as e:
            print(f"❌ Exception lors de l'exécution de {name}: {e}")

    # ========================================================
    # COMPARE MODELS - tableau trié par R2 décroissant
    # ========================================================
    print("\n==============================")
    print("MODEL COMPARISON (trié par R2)")
    print("==============================")

    sorted_results = sorted(results.items(), key=lambda x: x[1]["r2"], reverse=True)

    print(f"\n{'Modèle':<22} {'RMSE':>10} {'R2':>8} {'Temps (s)':>12}")
    print("-" * 56)
    for name, metrics in sorted_results:
        t = f"{metrics['training_time']:.2f}" if metrics["training_time"] is not None else "N/A"
        print(f"{name:<22} {metrics['rmse']:>10.4f} {metrics['r2']:>8.4f} {t:>12}")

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

    # ========================================================
    # CLUSTERING MODELS (Khadija)
    # ========================================================
    print("\n==============================")
    print("CLUSTERING MODELS")
    print("==============================")

    km_metrics = run_clustering("KMeans", "src/models/kmeans_clustering.py")
    best_k = km_metrics["k"] if km_metrics else 2

    run_clustering("BisectingKMeans", "src/models/bisecting_kmeans_clustering.py", best_k)
    run_clustering("GaussianMixture", "src/models/gmm_clustering.py", best_k)


# ============================================================
# RUN CLUSTERING MODEL + EXTRACT SILHOUETTE
# ============================================================
def run_clustering(name, path, best_k=None):
    print("\n" + "=" * 70)
    print(f"RUNNING CLUSTERING: {name}")
    print("=" * 70)

    env = {"BEST_K": str(best_k)} if best_k else {}
    import os
    full_env = {**os.environ, **env}

    result = subprocess.run(
        ["spark-submit", path],
        capture_output=True,
        text=True,
        env=full_env
    )

    output = result.stdout

    if result.returncode != 0:
        print(f"ERROR in {name}")
        print(result.stderr)
        return None

    sil_match = re.search(r"silhouette=([0-9.]+)", output)
    k_match   = re.search(r"Best K = (\d+)", output)

    if not sil_match:
        print(f"Could not extract silhouette for {name}")
        return None

    metrics = {
        "silhouette": float(sil_match.group(1)),
        "k": int(k_match.group(1)) if k_match else best_k
    }

    print(f"Silhouette = {metrics['silhouette']:.4f} | K = {metrics['k']}")
    return metrics


# ============================================================
if __name__ == "__main__":
    main()