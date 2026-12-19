#!/bin/bash
set -euo pipefail

CONFIG=${CONFIG:-configs/bvhvae.yaml}
CKPT=${CKPT:-checkpoints/octbvh_vae/octbvh_vae.pth}
SUBSET=${SUBSET:-ObjaverseXL_sketchfab}
DATA_ROOT=${DATA_ROOT:-data/Objaverse/$SUBSET}
FILELIST=${FILELIST:-data/Objaverse/filelist/$SUBSET.txt}
LATENT_NAME=${LATENT_NAME:-octbvh}
LOGDIR=${LOGDIR:-logs/shape_latent_exports/$SUBSET}

torchrun \
  --nproc_per_node "${GPUS_PER_NODE:-8}" \
  --master_port "${MASTER_PORT:-29501}" \
  main_octbvh.py \
  --config "$CONFIG" \
  SOLVER.run evaluate \
  SOLVER.ddp_mode torchrun \
  SOLVER.logdir "$LOGDIR" \
  SOLVER.ckpt "$CKPT" \
  SOLVER.eval_epoch 1 \
  SOLVER.eval_step -1 \
  SOLVER.inference_mode shape_latent \
  SOLVER.shape_latent_root "$DATA_ROOT" \
  SOLVER.shape_latent_name "$LATENT_NAME" \
  DATA.test.filelist "$FILELIST" \
  DATA.test.location 'data/Objaverse/%s/mesh_dumps/%s.pickle' \
  DATA.test.batch_size 1 \
  DATA.test.num_workers 8 \
  DATA.test.shuffle False
