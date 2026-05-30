#!/usr/bin/env bash
set -e

# ─────────────────────────────────────────────
#  HDFS Health & Dataset Check
# ─────────────────────────────────────────────

NAMENODE_CONTAINER="namenode"
NAMENODE="namenode:9000"
HDFS_DATA_PATH="hdfs://$NAMENODE/data/raw/dataset.csv"
HDFS_DIR="hdfs://$NAMENODE/data/raw"

echo "============================================"
echo "  HDFS Health & Dataset Check"
echo "============================================"

if ! docker ps --format '{{.Names}}' | grep -q "^${NAMENODE_CONTAINER}$"; then
  echo "[ERROR] NameNode container is not running."
  echo "        Run scripts/start_cluster.sh first."
  exit 1
fi

echo "[1/5] HDFS overall report:"
docker exec "$NAMENODE_CONTAINER" hdfs dfsadmin -report 2>/dev/null | head -20

echo ""
echo "[2/5] Checking HDFS safe mode status:"
docker exec "$NAMENODE_CONTAINER" hdfs dfsadmin -safemode get

echo ""
echo "[3/5] Listing $HDFS_DIR:"
docker exec "$NAMENODE_CONTAINER" hdfs dfs -ls "$HDFS_DIR" 2>/dev/null \
  || echo "  [WARN] /data/raw/ not found — run upload_to_hdfs.sh first"

echo ""
echo "[4/5] Checking dataset.csv exists and getting size:"
if docker exec "$NAMENODE_CONTAINER" hdfs dfs -test -e "$HDFS_DATA_PATH" 2>/dev/null; then
  docker exec "$NAMENODE_CONTAINER" hdfs dfs -du -h "$HDFS_DATA_PATH"
  echo "  ✅ dataset.csv is present on HDFS"
else
  echo "  ❌ dataset.csv NOT found at $HDFS_DATA_PATH"
  echo "     Run scripts/upload_to_hdfs.sh to upload it."
fi

echo ""
echo "[5/5] Verifying first 3 lines of dataset.csv from HDFS:"
docker exec "$NAMENODE_CONTAINER" hdfs dfs -cat "$HDFS_DATA_PATH" 2>/dev/null \
  | head -3 || echo "  [SKIP] Could not read file."

echo ""
echo "✅ Check complete."