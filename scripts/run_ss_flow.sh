#!/bin/bash
# Image-conditioned SS Flow multi-dataset launch script.
set -euo pipefail

GPUS_PER_NODE=${GPUS_PER_NODE:-8}
CONFIG_FILE=${CONFIG_FILE:-configs/trellis2/gen/ss_flow_img_dit_1_3B_64_bf16.json}
LOG_DIR=${LOG_DIR:-logs/ss_flow_img}
SS_LATENT_NAME=${SS_LATENT_NAME:-ss_vae}
CKPT=${CKPT:-none}
AUTO_RETRY=${AUTO_RETRY:-0}
PYTHON_BIN=${PYTHON_BIN:-python}

DATA_DIR="{
  \"ObjaverseXL_sketchfab\": {\"metadata\": \"data/Objaverse/ObjaverseXL_sketchfab\", \"ss_latent\": \"data/Objaverse/ObjaverseXL_sketchfab/ss_latents/${SS_LATENT_NAME}\", \"render_cond\": \"data/Objaverse/ObjaverseXL_sketchfab/renders_cond\"},
  \"ObjaverseXL_github\": {\"metadata\": \"data/Objaverse/ObjaverseXL_github\", \"ss_latent\": \"data/Objaverse/ObjaverseXL_github/ss_latents/${SS_LATENT_NAME}\", \"render_cond\": \"data/Objaverse/ObjaverseXL_github/renders_cond\"},
  \"ABO\": {\"metadata\": \"data/Objaverse/ABO\", \"ss_latent\": \"data/Objaverse/ABO/ss_latents/${SS_LATENT_NAME}\", \"render_cond\": \"data/Objaverse/ABO/renders_cond\"},
  \"HSSD\": {\"metadata\": \"data/Objaverse/HSSD\", \"ss_latent\": \"data/Objaverse/HSSD/ss_latents/${SS_LATENT_NAME}\", \"render_cond\": \"data/Objaverse/HSSD/renders_cond\"},
  \"3D-FUTURE\": {\"metadata\": \"data/Objaverse/3D-FUTURE\", \"ss_latent\": \"data/Objaverse/3D-FUTURE/ss_latents/${SS_LATENT_NAME}\", \"render_cond\": \"data/Objaverse/3D-FUTURE/renders_cond\"}
}"

NNODES=${NODE_SIZE:-1}
NODE_RANK=${NODE_RANK:-0}
MASTER_ADDR=${MASTER_IP:-127.0.0.1}
MASTER_PORT=${MASTER_PORT:-29500}

ulimit -c 0
mkdir -p "$LOG_DIR"

"$PYTHON_BIN" train_trellis2.py \
  --config "$CONFIG_FILE" \
  --output_dir "$LOG_DIR" \
  --data_dir "$DATA_DIR" \
  --ckpt "$CKPT" \
  --num_nodes "$NNODES" \
  --node_rank "$NODE_RANK" \
  --num_gpus "$GPUS_PER_NODE" \
  --master_addr "$MASTER_ADDR" \
  --master_port "$MASTER_PORT" \
  --auto_retry "$AUTO_RETRY" \
  2>&1 | tee "$LOG_DIR/output_node${NODE_RANK}.txt"
