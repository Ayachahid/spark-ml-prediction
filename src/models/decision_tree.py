# ============================================================
# DECISION TREE REGRESSION - NYC TAXI (PYSPARK)
# ============================================================

import time

from pyspark.sql import SparkSession
from pyspark.sql.functions import *
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import DecisionTreeRegressor
from pyspark.ml.evaluation import RegressionEvaluator

# ============================================================
# 1. CREATE SPARK SESSION
# ============================================================

spark = SparkSession.builder \
    .appName("DecisionTree_NYC_Taxi") \
    .getOrCreate()

# ============================================================
# 2. LOAD CLEAN DATASET FROM HDFS
# ============================================================

df = spark.read.parquet("hdfs://namenode:9000/datasets/nyc_taxi_cleaned_parquet")

# ============================================================
# 3. SELECT FEATURES
# ============================================================

feature_columns = [
    "trip_distance",
    "passenger_count",
    "pickup_hour",
    "pickup_day",
    "pickup_month",
    "pickup_weekday",
    "is_weekend",
    "RateCodeID",
    "payment_type"
]

label_column = "fare_amount"

# ============================================================
# 4. REMOVE NULLS (SAFETY)
# ============================================================

df = df.dropna()

# ============================================================
# 5. VECTOR ASSEMBLER
# ============================================================

assembler = VectorAssembler(
    inputCols=feature_columns,
    outputCol="features"
)

data = assembler.transform(df)

final_data = data.select("features", label_column)

# ============================================================
# 6. TRAIN / TEST SPLIT
# ============================================================

train_data, test_data = final_data.randomSplit([0.8, 0.2], seed=42)

# ============================================================
# 7. DECISION TREE MODEL
# FIX: maxDepth réduit de 12 à 6 pour éviter l'overfitting
# ============================================================

dt = DecisionTreeRegressor(
    featuresCol="features",
    labelCol=label_column,
    maxDepth=6
)

# ============================================================
# 8. TRAIN MODEL + TIME
# ============================================================

start_time = time.time()

model = dt.fit(train_data)

training_time = time.time() - start_time

# ============================================================
# 9. PREDICTIONS
# ============================================================

predictions = model.transform(test_data)

# ============================================================
# 10. EVALUATION METRICS
# ============================================================

rmse_eval = RegressionEvaluator(
    labelCol=label_column,
    predictionCol="prediction",
    metricName="rmse"
)

r2_eval = RegressionEvaluator(
    labelCol=label_column,
    predictionCol="prediction",
    metricName="r2"
)

rmse = rmse_eval.evaluate(predictions)
r2 = r2_eval.evaluate(predictions)

# ============================================================
# 11. RESULTS
# ============================================================

print("=" * 60)
print("DECISION TREE RESULTS")
print("=" * 60)

print(f"RMSE : {rmse}")
print(f"R2   : {r2}")
print(f"TIME : {training_time:.2f} seconds")

# ============================================================
# 12. SHOW SAMPLE PREDICTIONS
# ============================================================

predictions.select(
    "prediction",
    label_column
).show(10)

# ============================================================
# 13. SAVE MODEL
# ============================================================

model.write().overwrite().save("hdfs:///models/decision_tree_model")

# ============================================================
# 14. SAVE RESULTS CSV
# ============================================================

predictions.select("prediction", label_column).write.mode("overwrite") \
    .option("header", True) \
    .csv("hdfs:///results/decision_tree_predictions")

# ============================================================
# 15. STOP SPARK
# ============================================================

spark.stop()