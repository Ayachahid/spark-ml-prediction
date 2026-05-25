# spark-ml-prediction

1. Clone the repo
+git clone https://github.com/Ayachahid/spark-ml-prediction.git
+cd spark-ml-prediction

2. Install dependencies
+python -m venv .venv
+.venv\Scripts\activate        
+pip install -r requirements.txt
# lien de dataset kaggle :
https://www.kaggle.com/datasets/elemento/nyc-yellow-taxi-trip-data
# description de dataset:
# NYC Yellow Taxi Trip Data (2015)

## Dataset Overview

This project uses the **NYC Yellow Taxi Trip Data (January 2015)** dataset published by the New York City Taxi and Limousine Commission (TLC). The dataset contains detailed information about taxi trips performed by New York City's iconic yellow taxis.

Each record represents a single taxi trip and includes information about:

- Pickup and dropoff timestamps
- Pickup and dropoff GPS coordinates
- Trip distance
- Passenger count
- Fare details
- Payment method
- Tip amount
- Toll charges
- Vendor information

The dataset is widely used for:

- Big Data analytics
- Data Engineering projects
- Machine Learning
- Time Series Analysis
- Transportation and Mobility Analysis
- Fare Prediction
- Demand Forecasting
- Geospatial Analysis

Dataset source: NYC Taxi and Limousine Commission (TLC). :contentReference[oaicite:0]{index=0}

---

## Dataset Used

Only the following file was used in this project:

```text
yellow_tripdata_2015-01.csv

Dataset size:

Approximately 12.7 million taxi trips
File size around 2 GB
Period covered: January 2015

```
## Dataset Schema

| Column | Data Type | Description |
|----------|-----------|-------------|
| VendorID | Integer | Identifier of the technology provider that recorded the trip. |
| tpep_pickup_datetime | Timestamp | Date and time when the taxi trip started. |
| tpep_dropoff_datetime | Timestamp | Date and time when the taxi trip ended. |
| passenger_count | Integer | Number of passengers transported during the trip. |
| trip_distance | Float | Total distance traveled during the trip (in miles). |
| pickup_longitude | Float | Longitude coordinate of the pickup location. |
| pickup_latitude | Float | Latitude coordinate of the pickup location. |
| RateCodeID | Integer | Code representing the fare rate applied to the trip. |
| store_and_fwd_flag | String | Indicates whether the trip record was temporarily stored before being sent to the server. |
| dropoff_longitude | Float | Longitude coordinate of the dropoff location. |
| dropoff_latitude | Float | Latitude coordinate of the dropoff location. |
| payment_type | Integer | Payment method used by the passenger. |
| fare_amount | Float | Base fare charged for the trip. |
| extra | Float | Additional charges and surcharges. |
| mta_tax | Float | Tax imposed by the Metropolitan Transportation Authority (MTA). |
| improvement_surcharge | Float | Additional surcharge introduced by the TLC in 2015. |
| tip_amount | Float | Tip paid by the passenger. |
| tolls_amount | Float | Total toll charges incurred during the trip. |
| total_amount | Float | Final amount paid by the passenger, including fares, taxes, tips, and tolls. |

## Payment Type Codes

| Code | Payment Method |
|------|----------------|
| 1 | Credit Card |
| 2 | Cash |
| 3 | No Charge |
| 4 | Dispute |
| 5 | Unknown |
| 6 | Voided Trip |

## Rate Code IDs

| Code | Description |
|------|-------------|
| 1 | Standard Rate |
| 2 | JFK Airport |
| 3 | Newark Airport |
| 4 | Nassau or Westchester |
| 5 | Negotiated Fare |
| 6 | Group Ride |


# lien de raw et cleaned dataset avec 500_000 row
+https://drive.google.com/drive/folders/1rj5hhzjJWY9pD7EIK6UmoOa0xoNuDS1N?usp=sharing

