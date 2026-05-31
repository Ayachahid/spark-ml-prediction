#  spark-ml-prediction — Prédiction du prix des courses de taxi NYC

Projet **Big Data** de bout en bout : prédiction du tarif (`fare_amount`) d'une course de
taxi jaune à New York à partir d'un cluster **Hadoop (HDFS) + Apache Spark**, avec suivi
des expériences via **MLflow**, le tout orchestré sous **Docker Compose**.

> **Pipeline :** `CSV brut → HDFS → nettoyage Spark (Parquet) → modèles ML → MLflow → meilleur modèle`


---

## Architecture

Le cluster est composé de **10 conteneurs** sur un réseau Docker commun (`cluster_net`) :

```
        STOCKAGE (HDFS)              CALCUL (Spark)               TRACKING
   ─────────────────────       ─────────────────────        ────────────────
        namenode                    spark-master                 mlflow
        datanode1                   spark-worker1
        datanode2                   spark-worker2
        datanode3                   spark-worker3
                                    jupyter
```


##  Le dataset

**NYC Yellow Taxi Trip Data — Janvier 2015** (NYC Taxi & Limousine Commission).

- ~**12,7 millions** de courses, fichier `yellow_tripdata_2015-01.csv` (~**2 Go**)
- Pour que les modèles tiennent dans la RAM des workers (1 Go), `cleaning.py`
  **échantillonne à 5 %** (`.sample(fraction=0.05)`) → **~500k–620k lignes** après nettoyage.

**Sources de téléchargement :**

- Kaggle : <https://www.kaggle.com/datasets/elemento/nyc-yellow-taxi-trip-data>
- Google Drive (brut + nettoyé 500k lignes) : <https://drive.google.com/drive/folders/1rj5hhzjJWY9pD7EIK6UmoOa0xoNuDS1N?usp=sharing>

### Nettoyage & feature engineering (`src/cleaning.py`)

Suppression des doublons et des nuls, conversion des dates, puis :

- **Filtrage** des valeurs invalides (`passenger_count > 0`, `trip_distance > 0`, `fare_amount > 0`…)
- **Suppression des outliers** (distance < 100 mi, tarif < 500 \$, ≤ 6 passagers, vitesse < 120 km/h…)
- **Coordonnées GPS** bornées à la zone de New York
- **Codes valides** uniquement (`VendorID`, `RateCodeID`, `payment_type`)
- **Nouvelles features** : `trip_duration_minutes`, `pickup_hour/day/month/weekday`, `is_weekend`, `speed_kmh`
- **Sortie** : HDFS au format **Parquet** → `hdfs:///datasets/nyc_taxi_cleaned_parquet` (+ une copie CSV)

<details>
<summary><b>Schéma complet des colonnes (cliquer pour déplier)</b></summary>

| Colonne                 | Type      | Description                                              |
|-------------------------|-----------|---------------------------------------------------------|
| `VendorID`              | Integer   | Fournisseur technologique ayant enregistré la course    |
| `tpep_pickup_datetime`  | Timestamp | Date/heure de début de course                           |
| `tpep_dropoff_datetime` | Timestamp | Date/heure de fin de course                             |
| `passenger_count`       | Integer   | Nombre de passagers                                     |
| `trip_distance`         | Float     | Distance parcourue (miles)                              |
| `pickup_longitude`      | Float     | Longitude de prise en charge                            |
| `pickup_latitude`       | Float     | Latitude de prise en charge                             |
| `RateCodeID`            | Integer   | Code tarifaire appliqué                                 |
| `store_and_fwd_flag`    | String    | Course stockée avant transmission au serveur ?          |
| `dropoff_longitude`     | Float     | Longitude de dépose                                     |
| `dropoff_latitude`      | Float     | Latitude de dépose                                      |
| `payment_type`          | Integer   | Mode de paiement                                       |
| `fare_amount`           | Float     | Tarif de base — **variable cible (régression)**         |
| `extra`                 | Float     | Suppléments                                            |
| `mta_tax`               | Float     | Taxe MTA                                                |
| `improvement_surcharge` | Float     | Surcharge TLC (2015)                                    |
| `tip_amount`            | Float     | Pourboire                                              |
| `tolls_amount`          | Float     | Péages                                                  |
| `total_amount`          | Float     | Montant total payé                                     |

**Codes paiement** : 1 Carte · 2 Espèces · 3 Sans frais · 4 Litige · 5 Inconnu · 6 Annulée
**Rate Code IDs** : 1 Standard · 2 JFK · 3 Newark · 4 Nassau/Westchester · 5 Négocié · 6 Groupe

</details>

---

##  Prérequis

- **Docker Desktop** installé et **démarré**
- **Python 3.10+** (pour lancer `main.py` + le client MLflow depuis l'hôte)
- **~16 Go de RAM** recommandés
- Le dataset CSV placé dans `data/raw/dataset.csv`

---

##  Démarrage rapide (TL;DR)

```powershell
# 1. Dépendances Python locales
python -m venv .venv ; .venv\Scripts\activate ; pip install -r requirements.txt

# 2. Lancer le cluster (10 conteneurs)
docker compose up -d --build

# 3. Charger le CSV dans HDFS
docker exec namenode hdfs dfs -mkdir -p /data/raw
docker cp ".\data\raw\dataset.csv" namenode:/tmp/dataset.csv
docker exec namenode hdfs dfs -put -f /tmp/dataset.csv /data/raw/dataset.csv

# 4. Préparer le conteneur Spark
docker cp src spark-master:/opt/
docker exec -u root spark-master pip3 install numpy

# 5. Nettoyer les données (→ Parquet dans HDFS)
docker exec -e HADOOP_USER_NAME=root spark-master /opt/spark/bin/spark-submit `
  --master spark://spark-master:7077 `
  --conf spark.hadoop.fs.defaultFS=hdfs://namenode:9000 `
  /opt/src/cleaning.py

# 6. Entraîner les modèles + logger dans MLflow
python src/main.py
```

 Résultats sur **http://localhost:5001** (expérience `nyc-taxi-fare-prediction`).

---

##  Installation pas à pas

### 1. Dépendances Python (sur l'hôte)

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Démarrer le cluster

```powershell
docker compose up -d --build   # --build requis la 1re fois (image jupyter custom)
docker compose ps              # vérifier que tout tourne
```

### 3. Charger le dataset dans HDFS

Placez d'abord le CSV dans `data/raw/dataset.csv`, puis :

```powershell
docker exec namenode hdfs dfs -mkdir -p /data/raw
docker cp ".\data\raw\dataset.csv" namenode:/tmp/dataset.csv
docker exec namenode hdfs dfs -put -f /tmp/dataset.csv /data/raw/dataset.csv
docker exec namenode hdfs dfs -ls -h /data/raw/   # vérification
```

### 4. Préparer le conteneur Spark —  à refaire après chaque `docker compose down`

Le code est **copié** (pas monté) dans `spark-master`, et `numpy` n'y est pas persistant :

```powershell
docker cp src spark-master:/opt/
docker exec -u root spark-master pip3 install numpy
```

### 5. Nettoyer les données

Produit le dataset nettoyé + échantillonné au format **Parquet** dans HDFS :

```powershell
docker exec -e HADOOP_USER_NAME=root spark-master /opt/spark/bin/spark-submit `
  --master spark://spark-master:7077 `
  --conf spark.hadoop.fs.defaultFS=hdfs://namenode:9000 `
  /opt/src/cleaning.py
```

Attendez le message `FINAL ROWS: ...` (succès).

>  **Toujours lancer `spark-submit` depuis `spark-master`**, jamais depuis `jupyter` :
> les images diffèrent (`jupyter/pyspark-notebook` vs `apache/spark:3.4.1`) et provoquent
> une erreur Kryo `EOFException` lors d'une soumission croisée.

---

##  Entraînement & MLflow

```powershell
python src/main.py
```

`main.py` synchronise le code dans `spark-master`, soumet chaque modèle de régression via
`spark-submit`, récupère ses métriques (RMSE / R² / temps), les enregistre dans MLflow,
puis affiche un **tableau comparatif** et désigne le **meilleur modèle** (meilleur R²).

### Variable cible & features (régression)

- **Cible** : `fare_amount`
- **Features** : `trip_distance`, `passenger_count`, `pickup_hour`, `pickup_day`,
  `pickup_month`, `pickup_weekday`, `is_weekend`, `RateCodeID`, `payment_type`
- **Split** : 80 % entraînement / 20 % test (`seed=42`)

### Modèles disponibles (`src/models/`)

| Type           | Modèles                                                                                       |
|----------------|-----------------------------------------------------------------------------------------------|
| **Régression** | `linear_regression`, `decision_tree`, `random_forest`, `gradient_boosting`, `xgboost_model`    |
| **Clustering** | `kmeans_clustering`, `gmm_clustering`, `bisecting_kmeans_clustering` (K optimal via silhouette) |

> Les 5 modèles de **régression** sont ceux orchestrés par `main.py`.
> Les scripts de **clustering** se lancent individuellement (voir ci-dessous) et écrivent
> leurs résultats dans `hdfs:///results/clustering/...`.

Lancer **un seul modèle de régression** manuellement :

```powershell
docker exec -e HADOOP_USER_NAME=root spark-master /opt/spark/bin/spark-submit `
  --master spark://spark-master:7077 `
  --conf spark.hadoop.fs.defaultFS=hdfs://namenode:9000 `
  /opt/src/models/linear_regression.py
```

### Lancer les modèles de Clustering

> KMeans doit tourner en premier — il détermine le K optimal pour les deux autres.

```powershell
# 1. Copier les scripts dans le conteneur
docker cp src/models/kmeans_clustering.py spark-master:/tmp/kmeans_clustering.py
docker cp src/models/bisecting_kmeans_clustering.py spark-master:/tmp/bisecting_kmeans_clustering.py
docker cp src/models/gmm_clustering.py spark-master:/tmp/gmm_clustering.py

# 2. Corriger les permissions HDFS
docker exec namenode hdfs dfs -mkdir -p /results/clustering/bisecting_kmeans /results/clustering/gmm
docker exec namenode hdfs dfs -chmod -R 777 /results

# 3. KMeans — K optimal automatique (teste K=2 à 6 via score silhouette)
docker exec -e HADOOP_USER_NAME=root spark-master /opt/spark/bin/spark-submit `
  --master spark://spark-master:7077 `
  --conf spark.hadoop.fs.defaultFS=hdfs://namenode:9000 `
  /tmp/kmeans_clustering.py

# 4. BisectingKMeans
docker exec -e HADOOP_USER_NAME=root -e BEST_K=2 spark-master /opt/spark/bin/spark-submit `
  --master spark://spark-master:7077 `
  --conf spark.hadoop.fs.defaultFS=hdfs://namenode:9000 `
  /tmp/bisecting_kmeans_clustering.py

# 5. GaussianMixture
docker exec -e HADOOP_USER_NAME=root -e BEST_K=2 spark-master /opt/spark/bin/spark-submit `
  --master spark://spark-master:7077 `
  --conf spark.hadoop.fs.defaultFS=hdfs://namenode:9000 `
  /tmp/gmm_clustering.py
```

Résultats du clustering :

| Algorithme | K | Silhouette | Temps |
|-----------|---|-----------|-------|
| KMeans | 2 | **0.7006** | 29s |
| BisectingKMeans | 2 | 0.6807 | 23s |
| GaussianMixture | 2 | 0.5511 | 30s |

Résultats sauvegardés dans HDFS : `hdfs:///results/clustering/`

 Tous les résultats sont visibles sur **http://localhost:5001**.

---

##  Arrêter / redémarrer

```powershell
docker compose stop        # arrêter (données + code conservés)
docker compose start       # redémarrer
docker compose down        # supprimer les conteneurs (HDFS conservé) → REFAIRE l'étape 4
docker compose down -v     # TOUT effacer, y compris HDFS (repartir de zéro)
```

##  Dépôt

<https://github.com/Ayachahid/spark-ml-prediction.git>

```powershell
git clone https://github.com/Ayachahid/spark-ml-prediction.git
cd spark-ml-prediction
```
