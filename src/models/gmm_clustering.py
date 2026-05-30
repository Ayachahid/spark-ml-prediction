"""
gmm_clustering.py — Gaussian Mixture Model with Spark MLlib
"""

import os
import time
from pyspark.sql import SparkSession
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.clustering import GaussianMixture
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.sql import functions as F

spark = SparkSession.builder \
    .appName("NYC_Taxi_GaussianMixture") \
    .getOrCreate()

spark.sparkContext.setLogLevel("WARN")

INPUT_PATH  = "hdfs://namenode:9000/datasets/nyc_taxi_cleaned_parquet"
OUTPUT_PATH = "hdfs://namenode:9000/results/clustering/gmm"

K = int(os.getenv("BEST_K", "2"))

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

# Sample to 20% for speed
df = df.sample(fraction=0.01, seed=42)
print(f"[INFO] Rows used (20% sample): {df.count():,}")

assembler    = VectorAssembler(inputCols=FEATURE_COLS, outputCol="raw_features")
scaler       = StandardScaler(inputCol="raw_features", outputCol="features",
                               withStd=True, withMean=True)
df_assembled = assembler.transform(df)
scaler_model = scaler.fit(df_assembled)
df_scaled    = scaler_model.transform(df_assembled).select("features", *FEATURE_COLS)
df_scaled.cache()

print(f"\n[INFO] Training GaussianMixture with k={K}...")
t0          = time.time()
model       = GaussianMixture(featuresCol="features", predictionCol="prediction",
                               k=K, seed=42, maxIter=20).fit(df_scaled)
predictions = model.transform(df_scaled)
evaluator   = ClusteringEvaluator(featuresCol="features", metricName="silhouette")
score       = evaluator.evaluate(predictions)
elapsed     = time.time() - t0

print(f"[RESULT] GaussianMixture | k={K} | silhouette={score:.4f} | time={elapsed:.1f}s")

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

print("\n[INFO] Exemple affectation douce (GMM uniquement) :")
predictions.select("prediction", "probability", "trip_distance", "pickup_hour") \
           .limit(10).show(truncate=False)

predictions.write.mode("overwrite").parquet(OUTPUT_PATH)
print(f"[INFO] Saved to {OUTPUT_PATH}")

df_scaled.unpersist()
spark.stop()
print("[INFO] GaussianMixture done.")
