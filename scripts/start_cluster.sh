#!/bin/bash
# ============================================================
# start_cluster.sh 
# Starts the full Hadoop + Spark + MLflow Docker cluster
# ============================================================

set -e

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
COMPOSE_FILE="$PROJECT_ROOT/docker-compose.yml"

echo "============================================"
echo "  spark-ml-prediction — Starting Cluster"
echo "============================================"

# Check Docker is running
if ! docker info > /dev/null 2>&1; then
  echo "[ERROR] Docker is not running. Please start Docker and retry."
  exit 1
fi

# Check docker-compose file exists
if [ ! -f "$COMPOSE_FILE" ]; then
  echo "[ERROR] docker-compose.yml not found at $PROJECT_ROOT"
  exit 1
fi

echo "[1/4] Pulling latest images..."
docker compose -f "$COMPOSE_FILE" build 

echo "[2/4] Starting containers..."
docker compose -f "$COMPOSE_FILE" up -d

echo "[3/4] Waiting for services to be healthy..."
sleep 10

echo "[4/4] Checking container status..."
docker compose -f "$COMPOSE_FILE" ps

echo ""
echo "✅ Cluster is up!"
echo "   HDFS NameNode UI  → http://localhost:9870"
echo "   Spark Master UI   → http://localhost:8080"
echo "   JupyterLab        → http://localhost:8888  (token: projet123)"
echo "   MLflow UI         → http://localhost:5001  (once  added)"
echo ""