# ============================================================
# MAIN.PY
# Orchestrateur : lance les 5 modèles dans le conteneur
# spark-master, récupère leurs métriques, les enregistre dans
# MLflow, puis affiche la comparaison et le meilleur modèle.
# ============================================================

import subprocess
import re
import os

from evaluation import log_to_mlflow, compare_models


# ------------------------------------------------------------
# CONFIGURATION
# ------------------------------------------------------------

# Racine du projet (dossier parent de src/) — calculée automatiquement
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CONTAINER    = "spark-master"
SPARK_SUBMIT = "/opt/spark/bin/spark-submit"
SPARK_MASTER = "spark://spark-master:7077"
HDFS         = "hdfs://namenode:9000"
MLFLOW_URI   = "http://localhost:5001"

# Liste (nom affiché, chemin du script DANS le conteneur)
MODELS = [
    ("Linear Regression", "/opt/src/models/linear_regression.py"),
    ("Decision Tree",     "/opt/src/models/decision_tree.py"),
    ("Random Forest",     "/opt/src/models/random_forest.py"),
    ("Gradient Boosting", "/opt/src/models/gradient_boosting.py"),
    ("XGBoost",           "/opt/src/models/xgboost_model.py"),
]


# ------------------------------------------------------------
# COPIE DU CODE DANS LE CONTENEUR (pour toujours avoir la
# dernière version des scripts)
# ------------------------------------------------------------
def sync_code():
    print("Copie du code source dans spark-master...")
    subprocess.run(
        ["docker", "cp", os.path.join(PROJECT_ROOT, "src"), f"{CONTAINER}:/opt/"],
        check=True,
    )


# ------------------------------------------------------------
# LANCE UN MODÈLE + EXTRAIT SES MÉTRIQUES
# ------------------------------------------------------------
def run_model(name, container_path):
    print("\n" + "=" * 70)
    print(f"RUNNING: {name}")
    print("=" * 70)

    # La commande exacte qu'on tapait à la main, construite en Python
    cmd = [
        "docker", "exec",
        "-e", "HADOOP_USER_NAME=root",
        CONTAINER,
        SPARK_SUBMIT,
        "--master", SPARK_MASTER,
        "--conf", f"spark.hadoop.fs.defaultFS={HDFS}",
        container_path,
    ]

    # On exécute et on capture la sortie texte
    result = subprocess.run(cmd, capture_output=True, text=True)

    # PySpark envoie souvent la sortie du driver (nos print RMSE/R2/TIME)
    # sur stderr, pas stdout. On fusionne donc les deux flux pour la recherche.
    output = (result.stdout or "") + "\n" + (result.stderr or "")

    # Si le script a planté, on affiche la fin de l'erreur et on abandonne ce modèle
    if result.returncode != 0:
        print(f"ERREUR dans {name}")
        print(result.stderr[-2000:])
        return None

    # On cherche les valeurs RMSE / R2 / TIME affichées par le modèle
    rmse_match = re.search(r"RMSE\s*:\s*([0-9.]+)", output)
    r2_match   = re.search(r"R2\s*:\s*([0-9.]+)", output)
    time_match = re.search(r"TIME\s*:\s*([0-9.]+)", output)

    if not rmse_match or not r2_match:
        print(f"Impossible d'extraire les métriques pour {name}")
        return None

    metrics = {
        "rmse":          float(rmse_match.group(1)),
        "r2":            float(r2_match.group(1)),
        "training_time": float(time_match.group(1)) if time_match else None,
    }

    line = f"RMSE = {metrics['rmse']:.4f} | R2 = {metrics['r2']:.4f}"
    if metrics["training_time"] is not None:
        line += f" | TIME = {metrics['training_time']:.2f}s"
    print(line)

    return metrics


# ------------------------------------------------------------
# PROGRAMME PRINCIPAL
# ------------------------------------------------------------
def main():

    # 1. On envoie la dernière version du code dans le conteneur
    sync_code()

    results = {}

    # 2. On lance chaque modèle, un par un
    for name, path in MODELS:
        try:
            metrics = run_model(name, path)
            if metrics:
                results[name] = metrics
                # 3. On enregistre le résultat dans MLflow
                log_to_mlflow(
                    model_name=name,
                    metrics=metrics,
                    tracking_uri=MLFLOW_URI,
                )
        except Exception as e:
            print(f"Exception pour {name}: {e}")

    # 4. On compare tous les modèles et on désigne le meilleur
    print("\n" + "=" * 40)
    print("COMPARAISON DES MODÈLES")
    print("=" * 40)
    compare_models(results)

    print(f"\nDashboard MLflow disponible sur : {MLFLOW_URI}")


if __name__ == "__main__":
    main()
