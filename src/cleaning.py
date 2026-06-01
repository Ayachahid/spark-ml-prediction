# ============================================================
# NYC TAXI DATA CLEANING WITH PYSPARK
# ============================================================

from pyspark.sql import SparkSession
from pyspark.sql.functions import *
from pyspark.sql.types import *

# ============================================================
# 1. SPARK SESSION
# ============================================================

spark = SparkSession.builder \
    .appName("NYC_Taxi_Cleaning_Final") \
    .getOrCreate()

# ============================================================
# 2. LOAD DATA FROM HDFS
# ============================================================

df = spark.read.csv(
    "hdfs://namenode:9000/data/raw/dataset.csv",
    header=True,
    inferSchema=True
)

# ============================================================
# 3. SHOW DATA
# ============================================================

print("ORIGINAL DATA")
df.show(5)

print("SCHEMA")
df.printSchema()

print("TOTAL ROWS:", df.count())

# ============================================================
# 4. REMOVE DUPLICATES
# ============================================================

df = df.dropDuplicates()

# ============================================================
# 5. DROP NULL VALUES
# ============================================================

df = df.dropna()

# ============================================================
# 6. CONVERT DATETIME COLUMNS
# ============================================================

df = df.withColumn(
    "tpep_pickup_datetime",
    to_timestamp(col("tpep_pickup_datetime"))
)

df = df.withColumn(
    "tpep_dropoff_datetime",
    to_timestamp(col("tpep_dropoff_datetime"))
)

# ============================================================
# 7. CREATE TRIP DURATION
# ============================================================

df = df.withColumn(
    "trip_duration_minutes",
    (
        unix_timestamp("tpep_dropoff_datetime") -
        unix_timestamp("tpep_pickup_datetime")
    ) / 60
)

# ============================================================
# 8. FILTER INVALID VALUES
# ============================================================

df = df.filter(col("passenger_count") > 0)
df = df.filter(col("trip_distance") > 0)
df = df.filter(col("fare_amount") > 0)
df = df.filter(col("total_amount") > 0)
df = df.filter(col("trip_duration_minutes") > 0)

# ============================================================
# 9. REMOVE OUTLIERS
# ============================================================

df = df.filter(col("passenger_count") <= 6)
df = df.filter(col("trip_distance") < 100)
df = df.filter(col("fare_amount") < 500)
df = df.filter(col("total_amount") < 1000)
df = df.filter(col("tip_amount") < 200)
df = df.filter(col("tolls_amount") < 100)

# ============================================================
# 10. CLEAN GPS COORDINATES (NEW YORK RANGE)
# ============================================================

df = df.filter(
    (col("pickup_longitude") < -72) &
    (col("pickup_longitude") > -75)
)

df = df.filter(
    (col("dropoff_longitude") < -72) &
    (col("dropoff_longitude") > -75)
)

df = df.filter(
    (col("pickup_latitude") > 40) &
    (col("pickup_latitude") < 42)
)

df = df.filter(
    (col("dropoff_latitude") > 40) &
    (col("dropoff_latitude") < 42)
)

# ============================================================
# 11. CLEAN CATEGORICAL COLUMNS
# ============================================================

df = df.withColumn("store_and_fwd_flag", trim(col("store_and_fwd_flag")))
df = df.withColumn("store_and_fwd_flag", upper(col("store_and_fwd_flag")))

df = df.filter(col("store_and_fwd_flag").isin("Y", "N"))

# ============================================================
# 12. FILTER VALID CODES
# ============================================================

df = df.filter(col("VendorID").isin(1, 2))
df = df.filter(col("RateCodeID").isin(1, 2, 3, 4, 5, 6))
df = df.filter(col("payment_type").isin(1, 2, 3, 4))

# ============================================================
# 13. FEATURE ENGINEERING
# ============================================================

df = df.withColumn("pickup_hour", hour(col("tpep_pickup_datetime")))
df = df.withColumn("pickup_day", dayofmonth(col("tpep_pickup_datetime")))
df = df.withColumn("pickup_month", month(col("tpep_pickup_datetime")))
df = df.withColumn("pickup_weekday", dayofweek(col("tpep_pickup_datetime")))

df = df.withColumn(
    "is_weekend",
    when(col("pickup_weekday").isin(1, 7), 1).otherwise(0)
)

# ============================================================
# 14. SPEED FEATURE (VERY IMPORTANT)
# ============================================================

df = df.withColumn(
    "trip_hours",
    col("trip_duration_minutes") / 60
)

df = df.withColumn(
    "speed_kmh",
    col("trip_distance") / col("trip_hours")
)

df = df.filter(col("speed_kmh") < 120)

# ============================================================
# 14b. ÉCHANTILLONNAGE À ~500k LIGNES
# (le dataset complet de 2 Go fait planter les executors de 1 Go
#  par manque de mémoire — on réduit pour un cluster léger)
# ============================================================

df = df.sample(fraction=0.05, seed=42)

# ============================================================
# 15. FINAL DATA CHECK
# ============================================================

print("CLEANED DATA")
df.show(5)

print("FINAL ROWS:", df.count())

df.printSchema()

# ============================================================
# 16. SAVE CLEAN DATASET
# ============================================================

df.write.mode("overwrite") \
    .option("header", True) \
    .csv("hdfs:///datasets/nyc_taxi_cleaned")

# Parquet version (recommended for Spark)
df.write.mode("overwrite") \
    .parquet("hdfs:///datasets/nyc_taxi_cleaned_parquet")

# ============================================================
# 17. STOP SPARK
# ============================================================

spark.stop()