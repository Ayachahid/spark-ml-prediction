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

Dataset Schema
Column	Description
VendorID	Identifier of the technology provider that recorded the trip
tpep_pickup_datetime	Date and time when the trip started
tpep_dropoff_datetime	Date and time when the trip ended
passenger_count	Number of passengers in the taxi
trip_distance	Distance traveled in miles
pickup_longitude	Pickup longitude coordinate
pickup_latitude	Pickup latitude coordinate
RateCodeID	Fare rate code used for the trip
store_and_fwd_flag	Indicates whether the trip data was stored before transmission
dropoff_longitude	Dropoff longitude coordinate
dropoff_latitude	Dropoff latitude coordinate
payment_type	Payment method used by the passenger
fare_amount	Base fare amount
extra	Additional surcharges
mta_tax	MTA tax amount
improvement_surcharge	Improvement surcharge introduced in 2015
tip_amount	Tip amount paid by passenger
tolls_amount	Toll charges
total_amount	Total amount paid for the trip

Payment Types
Code	Payment Method
1	Credit Card
2	Cash
3	No Charge
4	Dispute
5	Unknown
6	Voided Trip

Rate Codes
Code	Description
1	Standard Rate
2	JFK Airport
3	Newark Airport
4	Nassau or Westchester
5	Negotiated Fare
6	Group Ride

Project Objectives

The main objectives of this project are:

Explore taxi demand patterns in New York City.
Analyze passenger behavior.
Study trip distances and durations.
Analyze fare distribution and tipping behavior.
Identify peak hours and busiest days.
Perform data cleaning and preprocessing.
Build visualizations and dashboards.
Develop machine learning models for prediction tasks.




# lien de raw et cleaned dataset avec 500_000 row
+https://drive.google.com/drive/folders/1rj5hhzjJWY9pD7EIK6UmoOa0xoNuDS1N?usp=sharing

