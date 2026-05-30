#!/usr/bin/env bash
set -euo pipefail

# ─────────────────────────────────────────────
#  NYC Taxi Dataset — HDFS Upload
#  Assumes dataset.csv already exists in data/raw/
# ─────────────────────────────────────────────

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

# Windows/Git Bash: docker cp needs a Windows-style path
if command -v cygpath &>/dev/null; then
  DOCKER_DATA_PATH="$(cygpath -w "$PROJECT_ROOT/data/raw/dataset.csv")"
else
  DOCKER_DATA_PATH="$PROJECT_ROOT/data/raw/dataset.csv"
fi

LOCAL_DATA_PATH="$PROJECT_ROOT/data/raw/dataset.csv"
HDFS_URI="hdfs://namenode:9000"
HDFS_DIR="$HDFS_URI/data/raw"
HDFS_DEST="$HDFS_DIR/dataset.csv"
CONTAINER_TMP="/tmp/dataset.csv"
NAMENODE_CONTAINER="namenode"
JUPYTER_CONTAINER="jupyter"

info()    { echo "[INFO]  $*"; }
skip()    { echo "[SKIP]  $*"; }
success() { echo "[OK]    $*"; }
error()   { echo "[ERROR] $*" >&2; exit 1; }

container_running() {
  docker ps --format '{{.Names}}' | grep -q "^${1}$"
}

echo "============================================"
echo "  NYC Taxi Dataset — HDFS Upload"
echo "============================================"

[ -f "$LOCAL_DATA_PATH" ] \
  || error "dataset.csv not found at $LOCAL_DATA_PATH"

container_running "$NAMENODE_CONTAINER" \
  || error "NameNode not running. Run scripts/start_cluster.sh first."

# Step 1: Create HDFS directory
info "Ensuring HDFS directory exists: $HDFS_DIR"
docker exec "$NAMENODE_CONTAINER" hdfs dfs -mkdir -p "$HDFS_DIR"

# Step 2: Copy file into container
info "Copying dataset into namenode container..."
docker cp "$DOCKER_DATA_PATH" "$NAMENODE_CONTAINER:$CONTAINER_TMP"

# Step 3: Upload from container's /tmp to HDFS
info "Uploading to HDFS: $HDFS_DEST"
docker exec "$NAMENODE_CONTAINER" \
  hdfs dfs -put -f "file://$CONTAINER_TMP" "$HDFS_DEST"

# Step 4: Cleanup
docker exec "$NAMENODE_CONTAINER" rm -f "$CONTAINER_TMP"

# Step 5: Verify
docker exec "$NAMENODE_CONTAINER" hdfs dfs -ls "$HDFS_DEST" \
  || error "Upload verification failed."

success "HDFS upload complete!"
echo "   Local : $LOCAL_DATA_PATH"
echo "   HDFS  : $HDFS_DEST"
echo ""

# Step 6: Copy to Jupyter
if container_running "$JUPYTER_CONTAINER"; then
  info "Copying dataset into JupyterLab container..."
  docker exec "$JUPYTER_CONTAINER" mkdir -p /home/jovyan/data/raw
  docker cp "$DOCKER_DATA_PATH" "$JUPYTER_CONTAINER:/home/jovyan/data/raw/dataset.csv" && \
  docker exec -u root "$JUPYTER_CONTAINER" chmod 777 //home/jovyan/data/raw/dataset.csv
  success "Available in JupyterLab at: /home/jovyan/data/raw/dataset.csv"
else
  skip "Jupyter container not running — skipping."
fi

echo ""
info "Reminder: data/raw/ is in .gitignore — do not commit the dataset."