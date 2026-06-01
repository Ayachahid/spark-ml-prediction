# ============================================================
# LINEAR REGRESSION - NYC TAXI (PYSPARK)
# ============================================================

import time

from pyspark.sql import SparkSession
from pyspark.sql.functions import *
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import LinearRegression
from pyspark.ml.evaluation import RegressionEvaluator

# ============================================================
# 1. CREATE SPARK SESSION
# ============================================================

spark = SparkSession.builder \
    .appName("LinearRegression_NYC_Taxi") \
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
# 5. VECTOR ASSEMBLER (FEATURE ENGINEERING)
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
# 7. LINEAR REGRESSION MODEL
# ============================================================

lr = LinearRegression(
    featuresCol="features",
    labelCol=label_column,
    maxIter=100,
    regParam=0.1,
    elasticNetParam=0.0   # 0.0 = Ridge, 1.0 = Lasso
)

# ============================================================
# 8. TRAIN MODEL + TIME
# ============================================================

start_time = time.time()

model = lr.fit(train_data)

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
print("LINEAR REGRESSION RESULTS")
print("=" * 60)

print(f"RMSE        : {rmse}")
print(f"R2          : {r2}")
print(f"TIME        : {training_time:.2f} seconds")
print(f"Coefficients: {model.coefficients}")
print(f"Intercept   : {model.intercept}")

# ============================================================
# 12. SHOW SAMPLE PREDICTIONS
# ============================================================

predictions.select("prediction", label_column).show(10)

# ============================================================
# 13. SAVE MODEL (SPARK FORMAT)
# ============================================================

model.write().overwrite().save("hdfs:///models/linear_regression_model")

# ============================================================
# 14. SAVE RESULTS CSV
# ============================================================

predictions.select("prediction", label_column).write.mode("overwrite") \
    .option("header", True) \
    .csv("hdfs:///results/linear_regression_predictions")

# ============================================================
# 15. STOP SPARK
# ============================================================

spark.stop()