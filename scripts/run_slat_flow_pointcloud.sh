#!/bin/bash
# Point-cloud-conditioned SLat Flow multi-dataset launch script.
set -euo pipefail

GPUS_PER_NODE=${GPUS_PER_NODE:-8}
CONFIG_FILE=${CONFIG_FILE:-configs/trellis2/gen/slat_flow_point2octbvh_bf16.json}
LOG_DIR=${LOG_DIR:-logs/slat_flow_point}
SHAPE_LATENT_NAME=${SHAPE_LATENT_NAME:-octbvh}
POINT_CLOUD_NAME=${POINT_CLOUD_NAME:-hunyuan3d_omni_40960}
CKPT=${CKPT:-none}
PYTHON_BIN=${PYTHON_BIN:-python}

DATA_DIR="{
  \"3D-FUTURE\": {\"metadata\": \"data/Objaverse/3D-FUTURE\", \"shape_latent\": \"data/Objaverse/3D-FUTURE/shape_latents/${SHAPE_LATENT_NAME}\", \"point_cloud\": \"data/Objaverse/3D-FUTURE/point_clouds/${POINT_CLOUD_NAME}\"},
  \"ABO\": {\"metadata\": \"data/Objaverse/ABO\", \"shape_latent\": \"data/Objaverse/ABO/shape_latents/${SHAPE_LATENT_NAME}\", \"point_cloud\": \"data/Objaverse/ABO/point_clouds/${POINT_CLOUD_NAME}\"},
  \"HSSD\": {\"metadata\": \"data/Objaverse/HSSD\", \"shape_latent\": \"data/Objaverse/HSSD/shape_latents/${SHAPE_LATENT_NAME}\", \"point_cloud\": \"data/Objaverse/HSSD/point_clouds/${POINT_CLOUD_NAME}\"},
  \"ObjaverseXL_github\": {\"metadata\": \"data/Objaverse/ObjaverseXL_github\", \"shape_latent\": \"data/Objaverse/ObjaverseXL_github/shape_latents/${SHAPE_LATENT_NAME}\", \"point_cloud\": \"data/Objaverse/ObjaverseXL_github/point_clouds/${POINT_CLOUD_NAME}\"},
  \"ObjaverseXL_sketchfab\": {\"metadata\": \"data/Objaverse/ObjaverseXL_sketchfab\", \"shape_latent\": \"data/Objaverse/ObjaverseXL_sketchfab/shape_latents/${SHAPE_LATENT_NAME}\", \"point_cloud\": \"data/Objaverse/ObjaverseXL_sketchfab/point_clouds/${POINT_CLOUD_NAME}\"}
}"

NNODES=${NODE_SIZE:-1}
NODE_RANK=${NODE_RANK:-0}
MASTER_ADDR=${MASTER_IP:-127.0.0.1}
MASTER_PORT=${MASTER_PORT:-28500}

ulimit -c 0
mkdir -p "$LOG_DIR"

PYTHONUNBUFFERED=1 "$PYTHON_BIN" train_trellis2.py \
  --config "$CONFIG_FILE" \
  --output_dir "$LOG_DIR" \
  --data_dir "$DATA_DIR" \
  --ckpt "$CKPT" \
  --num_nodes "$NNODES" \
  --node_rank "$NODE_RANK" \
  --num_gpus "$GPUS_PER_NODE" \
  --master_addr "$MASTER_ADDR" \
  --master_port "$MASTER_PORT" \
  --auto_retry 0 \
  2>&1 | tee "$LOG_DIR/output_node${NODE_RANK}.txt"
