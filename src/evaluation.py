# ============================================================
# EVALUATION.PY
# Fonctions utilitaires : calcul des métriques, logging MLflow,
# et comparaison des modèles.
# ============================================================

import mlflow


# ------------------------------------------------------------
# 1. CALCUL DES MÉTRIQUES DE RÉGRESSION (côté Spark)
#    À appeler DANS un script modèle (là où il y a une SparkSession
#    et un DataFrame de prédictions).
# ------------------------------------------------------------
def compute_regression_metrics(predictions, label_col, prediction_col="prediction"):
    # Import local : pyspark n'est nécessaire que si cette fonction est appelée
    from pyspark.ml.evaluation import RegressionEvaluator

    metrics = {}
    for metric_name in ["rmse", "mse", "mae", "r2"]:
        evaluator = RegressionEvaluator(
            labelCol=label_col,
            predictionCol=prediction_col,
            metricName=metric_name,
        )
        metrics[metric_name] = evaluator.evaluate(predictions)

    return metrics


# ------------------------------------------------------------
# 2. ENVOI D'UN RUN VERS MLFLOW (paramètres + métriques)
# ------------------------------------------------------------
def log_to_mlflow(model_name, metrics, params=None,
                  tracking_uri="http://localhost:5001",
                  experiment="nyc-taxi-fare-prediction"):

    # On dit à MLflow où se trouve le serveur (le conteneur docker)
    mlflow.set_tracking_uri(tracking_uri)

    # On range tous les runs dans une "expérience" portant ce nom
    mlflow.set_experiment(experiment)

    # Un "run" = une exécution enregistrée pour ce modèle
    with mlflow.start_run(run_name=model_name):

        # Le nom du modèle, enregistré comme paramètre
        mlflow.log_param("model", model_name)

        # D'éventuels autres paramètres (ex: max_depth, n_estimators...)
        if params:
            for key, value in params.items():
                mlflow.log_param(key, value)

        # Les métriques (rmse, r2, temps...) — on ignore les None
        for key, value in metrics.items():
            if value is not None:
                mlflow.log_metric(key, value)

    print(f"  -> Enregistré dans MLflow : {model_name}")


# ------------------------------------------------------------
# 3. COMPARAISON DES MODÈLES + SÉLECTION DU MEILLEUR (par R2)
# ------------------------------------------------------------
def compare_models(results):
    if not results:
        print("Aucun résultat à comparer.")
        return None

    # Trie les modèles du meilleur R2 au moins bon
    sorted_results = sorted(
        results.items(),
        key=lambda item: item[1]["r2"],
        reverse=True,
    )

    # Affiche un tableau aligné
    print(f"\n{'Modèle':<22}{'RMSE':>10}{'R2':>10}{'Temps (s)':>12}")
    print("-" * 54)
    for name, m in sorted_results:
        t = f"{m['training_time']:.2f}" if m.get("training_time") is not None else "N/A"
        print(f"{name:<22}{m['rmse']:>10.4f}{m['r2']:>10.4f}{t:>12}")

    # Le premier de la liste triée = le meilleur
    best_name, best_metrics = sorted_results[0]
    print("\n=== MEILLEUR MODÈLE ===")
    print(f"Modèle : {best_name}")
    print(f"R2     : {best_metrics['r2']:.4f}")
    print(f"RMSE   : {best_metrics['rmse']:.4f}")

    return best_name, best_metrics
