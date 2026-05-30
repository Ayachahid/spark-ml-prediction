# ============================================================
# XGBOOST REGRESSION - NYC TAXI (PYSPARK)
# ============================================================

import time

from pyspark.sql import SparkSession
from pyspark.sql.functions import *
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.evaluation import RegressionEvaluator
from xgboost.spark import SparkXGBRegressor

# ============================================================
# 1. SPARK SESSION
# ============================================================

spark = SparkSession.builder \
    .appName("XGBoost_NYC_Taxi") \
    .getOrCreate()

# ============================================================
# 2. LOAD DATASET FROM HDFS
# ============================================================

df = spark.read.parquet(
    "hdfs:///datasets/nyc_taxi_cleaned_parquet"
)

# ============================================================
# 3. FEATURES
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
# 4. CLEAN DATA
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
# 7. XGBOOST MODEL
<<<<<<< HEAD
=======
# FIX: n_estimators → num_boost_round (paramètre correct pour SparkXGBRegressor)
>>>>>>> origin/dev
# ============================================================

xgb = SparkXGBRegressor(
    features_col="features",
    label_col=label_column,
    max_depth=8,
<<<<<<< HEAD
    n_estimators=150,
=======
    num_boost_round=150,
>>>>>>> origin/dev
    learning_rate=0.1,
    objective="reg:squarederror"
)

# ============================================================
# 8. TRAINING TIME
# ============================================================

start_time = time.time()

model = xgb.fit(train_data)

training_time = time.time() - start_time

# ============================================================
# 9. PREDICTIONS
# ============================================================

predictions = model.transform(test_data)

# ============================================================
# 10. EVALUATION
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
print("XGBOOST RESULTS")
print("=" * 60)

print(f"RMSE : {rmse}")
print(f"R2   : {r2}")
print(f"TIME : {training_time:.2f} seconds")

# ============================================================
# 12. SAMPLE OUTPUT
# ============================================================

predictions.select("prediction", label_column).show(10)

# ============================================================
# 13. SAVE MODEL
# ============================================================

model.save("hdfs:///models/xgboost_model")

# ============================================================
# 14. SAVE PREDICTIONS
# ============================================================

predictions.write.mode("overwrite") \
    .option("header", True) \
    .csv("hdfs:///results/xgboost_predictions")

# ============================================================
# 15. STOP SPARK
# ============================================================

spark.stop()