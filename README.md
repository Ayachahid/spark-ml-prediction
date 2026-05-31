#  spark-ml-prediction — Prédiction du tarif des courses de taxi NYC

Projet **Big Data** de bout en bout : prédiction du tarif (`fare_amount`) d'une course de taxi jaune à New York à partir d'un cluster **Hadoop (HDFS) + Apache Spark**, avec suivi des expériences via **MLflow**, le tout orchestré sous **Docker Compose**.

> **Pipeline :** `CSV brut → HDFS → nettoyage Spark (Parquet) → modèles ML → MLflow → meilleur modèle`

---

## Architecture

Le cluster est composé de **10 conteneurs** sur un réseau Docker commun (`cluster_net`) :

```
        STOCKAGE (HDFS)              CALCUL (Spark)               INTERFACE
   ─────────────────────       ─────────────────────        ────────────────
        namenode                    spark-master                 jupyter
        datanode1                   spark-worker1                mlflow
        datanode2                   spark-worker2
        datanode3                   spark-worker3
```

| Service | Image | Port | Rôle |
|---------|-------|------|------|
| namenode | bde2020/hadoop-namenode | 9870, 9000 | Métadonnées HDFS |
| datanode1/2/3 | bde2020/hadoop-datanode | — | Stockage des blocs |
| spark-master | apache/spark:3.4.1 | 8080, 7077 | Coordinateur Spark |
| spark-worker1/2/3 | apache/spark:3.4.1 | — | Exécution des tâches |
| jupyter | custom (py4j + PySpark) | 8888 | Développement notebooks |
| mlflow | ghcr.io/mlflow/mlflow | 5001 | Tracking des expériences |

---

## Le dataset

**NYC Yellow Taxi Trip Data — Janvier 2015** (NYC Taxi & Limousine Commission)

- **12,7 millions** de courses — fichier `yellow_tripdata_2015-01.csv` (**2 Go**)
- Pour que les modèles tiennent dans la RAM des workers (1 Go), `cleaning.py` **échantillonne à 5 %** → **~500k–620k lignes** après nettoyage

**Téléchargement :**
- Kaggle : https://www.kaggle.com/datasets/elemento/nyc-yellow-taxi-trip-data
- Google Drive : https://drive.google.com/drive/folders/1rj5hhzjJWY9pD7EIK6UmoOa0xoNuDS1N?usp=sharing

Placez le fichier téléchargé dans `data/raw/dataset.csv` avant de démarrer.

---

## Prérequis

- **Docker Desktop** installé et démarré
- **Python 3.10+** (pour `main.py` + client MLflow)
- **~16 Go de RAM** recommandés
- Le dataset CSV placé dans `data/raw/dataset.csv`

---

## Démarrage rapide

```bash
# 1. Dépendances Python locales
python -m venv .venv
source .venv/bin/activate        # Linux/Mac
# .venv\Scripts\activate         # Windows

pip install -r requirements.txt

# 2. Lancer le cluster (10 conteneurs)
bash scripts/start_cluster.sh

# 3. Charger le dataset dans HDFS
bash scripts/upload_to_hdfs.sh

# 4. Vérifier l'état du cluster et du dataset
bash scripts/check_hdfs.sh

# 5. Nettoyer les données (→ Parquet dans HDFS)
docker exec -e HADOOP_USER_NAME=root spark-master /opt/spark/bin/spark-submit \
  --master spark://spark-master:7077 \
  --conf spark.hadoop.fs.defaultFS=hdfs://namenode:9000 \
  /opt/src/cleaning.py

# 6. Entraîner les modèles + logger dans MLflow
python src/main.py
```

Résultats disponibles sur **http://localhost:5001**

---

## Installation pas à pas

### 1. Dépendances Python

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Démarrer le cluster

```bash
bash scripts/start_cluster.sh
```

Ce script vérifie que Docker est actif, pull les images, démarre les 10 conteneurs et affiche les URLs d'accès :

```
✅ Cluster is up!
   HDFS NameNode UI  → http://localhost:9870
   Spark Master UI   → http://localhost:8080
   JupyterLab        → http://localhost:8888  (token: projet123)
   MLflow UI         → http://localhost:5001
```

### 3. Charger le dataset dans HDFS

```bash
bash scripts/upload_to_hdfs.sh
```

Ce script crée le répertoire `/data/raw/` sur HDFS, copie `dataset.csv` dans le conteneur namenode, l'uploade vers HDFS et vérifie l'opération. Il copie également le fichier dans JupyterLab pour le mode développement local.

### 4. Vérifier l'état du cluster

```bash
bash scripts/check_hdfs.sh
```

Ce script effectue 5 vérifications : rapport HDFS général, mode sans échec, listing de `/data/raw/`, présence et taille de `dataset.csv`, lecture des premières lignes depuis HDFS.

### 5. Préparer le conteneur Spark

```bash
docker cp src spark-master:/opt/
docker exec -u root spark-master pip3 install numpy
```

> ⚠️ À refaire après chaque `docker compose down`

### 6. Nettoyer les données

```bash
docker exec -e HADOOP_USER_NAME=root spark-master /opt/spark/bin/spark-submit \
  --master spark://spark-master:7077 \
  --conf spark.hadoop.fs.defaultFS=hdfs://namenode:9000 \
  /opt/src/cleaning.py
```

Attendez le message `FINAL ROWS: ...` — le dataset nettoyé est sauvegardé en **Parquet** dans HDFS à `hdfs:///datasets/nyc_taxi_cleaned_parquet`.

> ⚠️ Toujours lancer `spark-submit` depuis `spark-master`, jamais depuis `jupyter` — les images diffèrent et provoquent une `EOFException` Kryo lors d'une soumission croisée.

---

## Entraînement & MLflow

```bash
python src/main.py
```

`main.py` synchronise le code dans `spark-master`, soumet chaque modèle via `spark-submit`, récupère les métriques (RMSE / R² / temps), les enregistre dans MLflow, puis affiche un tableau comparatif et désigne le **meilleur modèle**.

### Variable cible & features

- **Cible** : `fare_amount`
- **Features** : `trip_distance`, `passenger_count`, `pickup_hour`, `pickup_day`, `pickup_month`, `pickup_weekday`, `is_weekend`, `RateCodeID`, `payment_type`
- **Split** : 80 % entraînement / 20 % test (`seed=42`)

### Modèles de régression (`src/models/`)

| Modèle | Script |
|--------|--------|
| Régression Linéaire | `linear_regression.py` |
| Arbre de Décision | `decision_tree.py` |
| Random Forest | `random_forest.py` |
| Gradient Boosting | `gradient_boosting.py` |
| XGBoost | `xgboost_model.py` |

Lancer un seul modèle manuellement :

```bash
docker exec -e HADOOP_USER_NAME=root spark-master /opt/spark/bin/spark-submit \
  --master spark://spark-master:7077 \
  --conf spark.hadoop.fs.defaultFS=hdfs://namenode:9000 \
  /opt/src/models/linear_regression.py
```

### Modèles de clustering

> KMeans doit tourner en premier — il détermine le K optimal pour les deux autres.

```bash
# Copier les scripts
docker cp src/models/kmeans_clustering.py spark-master:/tmp/
docker cp src/models/bisecting_kmeans_clustering.py spark-master:/tmp/
docker cp src/models/gmm_clustering.py spark-master:/tmp/

# Permissions HDFS
docker exec namenode hdfs dfs -mkdir -p /results/clustering/bisecting_kmeans /results/clustering/gmm
docker exec namenode hdfs dfs -chmod -R 777 /results

# KMeans (K optimal automatique via silhouette K=2 à 6)
docker exec -e HADOOP_USER_NAME=root spark-master /opt/spark/bin/spark-submit \
  --master spark://spark-master:7077 \
  --conf spark.hadoop.fs.defaultFS=hdfs://namenode:9000 \
  /tmp/kmeans_clustering.py

# BisectingKMeans
docker exec -e HADOOP_USER_NAME=root -e BEST_K=2 spark-master /opt/spark/bin/spark-submit \
  --master spark://spark-master:7077 \
  --conf spark.hadoop.fs.defaultFS=hdfs://namenode:9000 \
  /tmp/bisecting_kmeans_clustering.py

# GaussianMixture
docker exec -e HADOOP_USER_NAME=root -e BEST_K=2 spark-master /opt/spark/bin/spark-submit \
  --master spark://spark-master:7077 \
  --conf spark.hadoop.fs.defaultFS=hdfs://namenode:9000 \
  /tmp/gmm_clustering.py
```

Résultats du clustering :

| Algorithme | K | Silhouette | Temps |
|-----------|---|-----------|-------|
| KMeans | 2 | **0.7006** | 29s |
| BisectingKMeans | 2 | 0.6807 | 23s |
| GaussianMixture | 2 | 0.5511 | 30s |

---

## Interfaces web

| Interface | URL | Accès |
|-----------|-----|-------|
| JupyterLab | http://localhost:8888 | token: `projet123` |
| Spark Master | http://localhost:8080 | — |
| HDFS NameNode | http://localhost:9870 | — |
| MLflow | http://localhost:5001 | — |

---

## Arrêter / redémarrer

```bash
docker compose stop          # arrêter (données conservées)
docker compose start         # redémarrer
docker compose down          # supprimer les conteneurs (HDFS conservé) → refaire l'étape 5
docker compose down -v       # TOUT effacer y compris HDFS (repartir de zéro)
```

---

## Structure du projet

```
spark-ml-prediction/
├── data/raw/                  # dataset.csv (non commité — .gitignore)
├── docker/
│   ├── hadoop/
│   │   ├── core-site.xml      # Configuration HDFS
│   │   └── hdfs-site.xml      # Configuration HDFS
│   ├── spark/
│   │   └── spark-defaults.conf
│   └── jupyter/
│       └── Dockerfile         # Image custom avec py4j
├── notebooks/
│   ├── exploration.ipynb      # Analyse exploratoire (Imane)
│   └── training.ipynb         # Notebook d'entraînement (Halima)
├── scripts/
│   ├── start_cluster.sh       # Démarre le cluster Docker (Aya)
│   ├── upload_to_hdfs.sh      # Upload dataset → HDFS (Aya)
│   └── check_hdfs.sh          # Vérifie l'état HDFS (Aya)
├── src/
│   ├── cleaning.py            # Nettoyage + feature engineering (Salma)
│   ├── spark_session.py       # Session Spark réutilisable (Oumaima)
│   ├── mlflow_tracking.py     # Tracking MLflow (Oumaima)
│   ├── evaluation.py          # Métriques et comparaison (Khadija)
│   ├── main.py                # Pipeline principal (Romayssa)
│   └── models/
│       ├── linear_regression.py    # Régression Linéaire (Halima)
│       ├── decision_tree.py        # Arbre de Décision (Khadija)
│       ├── random_forest.py        # Random Forest (Salma)
│       ├── gradient_boosting.py    # Gradient Boosting (Romayssa)
│       └── xgboost_model.py        # XGBoost (Romayssa)
├── docker-compose.yml
├── Dockerfile.spark
├── requirements.txt
└── README.md
```

---

## Dépôt

https://github.com/Ayachahid/spark-ml-prediction.git
