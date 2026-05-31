"""
kmeans_clustering.py — KMeans Clustering with Spark MLlib
==========================================================
Finds the optimal number of clusters (K) by testing K=2..6
and selecting the K with the highest Silhouette score.
Output is saved back to HDFS as parquet.
"""

import os
import time
from pyspark.sql import SparkSession
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.sql import functions as F

# ─────────────────────────────────────────────
# Spark Session
# ─────────────────────────────────────────────
spark = SparkSession.builder \
    .appName("NYC_Taxi_KMeans") \
    .getOrCreate()

spark.sparkContext.setLogLevel("WARN")

# ─────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────
INPUT_PATH  = "hdfs:///datasets/nyc_taxi_cleaned_parquet"
OUTPUT_PATH = "hdfs:///results/clustering/kmeans"

# ─────────────────────────────────────────────
# Features — exact column names from cleaning.py
# ─────────────────────────────────────────────
FEATURE_COLS = [
    "trip_distance",
    "trip_duration_minutes",
    "passenger_count",
    "pickup_hour",
    "pickup_weekday",
    "speed_kmh"
]

print("\n[INFO] Reading cleaned parquet from HDFS...")
df = spark.read.parquet(INPUT_PATH).select(FEATURE_COLS).dropna()
print(f"[INFO] Rows loaded: {df.count():,}")

assembler    = VectorAssembler(inputCols=FEATURE_COLS, outputCol="raw_features")
scaler       = StandardScaler(inputCol="raw_features", outputCol="features",
                               withStd=True, withMean=True)
df_assembled = assembler.transform(df)
scaler_model = scaler.fit(df_assembled)
df_scaled    = scaler_model.transform(df_assembled).select("features", *FEATURE_COLS)
df_scaled.cache()

# ─────────────────────────────────────────────
# Find optimal K
# ─────────────────────────────────────────────
evaluator = ClusteringEvaluator(featuresCol="features", metricName="silhouette")
k_scores  = {}

print("\n[INFO] Searching for optimal K (2 to 6)...")
for k in range(2, 7):
    start   = time.time()
    model   = KMeans(featuresCol="features", predictionCol="prediction",
                     k=k, seed=42, maxIter=20).fit(df_scaled)
    preds   = model.transform(df_scaled)
    score   = evaluator.evaluate(preds)
    elapsed = time.time() - start
    k_scores[k] = score
    print(f"  k={k} | silhouette={score:.4f} | time={elapsed:.1f}s")

best_k = max(k_scores, key=k_scores.get)
print(f"\n[INFO] Best K = {best_k} (silhouette = {k_scores[best_k]:.4f})")
os.environ["BEST_K"] = str(best_k)

# ─────────────────────────────────────────────
# Final run with best K
# ─────────────────────────────────────────────
best_model  = KMeans(featuresCol="features", predictionCol="prediction",
                     k=best_k, seed=42, maxIter=20).fit(df_scaled)
predictions = best_model.transform(df_scaled)

print("\n[INFO] Répartition par cluster :")
predictions.groupBy("prediction").count().orderBy("prediction").show()

print("\n[INFO] Caractéristiques moyennes par cluster :")
predictions.groupBy("prediction").agg(
    F.count("*").alias("Nb_trajets"),
    F.round(F.avg("trip_distance"),         2).alias("Distance_Moy"),
    F.round(F.avg("trip_duration_minutes"), 2).alias("Durée_Moy_min"),
    F.round(F.avg("speed_kmh"),             2).alias("Vitesse_Moy_kmh"),
    F.round(F.avg("pickup_hour"),           2).alias("Heure_Moy"),
    F.round(F.avg("passenger_count"),       2).alias("Passagers_Moy"),
    F.round(F.avg("pickup_weekday"),        2).alias("Jour_Moy")
).orderBy("prediction").show(truncate=False)

predictions.write.mode("overwrite").parquet(OUTPUT_PATH)
print(f"[INFO] Saved to {OUTPUT_PATH}")

df_scaled.unpersist()
spark.stop()
print("[INFO] KMeans done.")
