#!/bin/bash
# Point-cloud-conditioned SS/SLat/OctBVH/EdgeMatch inference (and optional Normal FID).
#
# Usage:
#   bash scripts/run_inference_pointcloud.sh
#   LIMIT=32 RUN_FID=0 bash scripts/run_inference_pointcloud.sh
set -euo pipefail

DATA_ROOT=${DATA_ROOT:-data/Objaverse}
SUBSET=${SUBSET:-Toys4k}
FILELIST=${FILELIST:-data/Objaverse/filelist/Toys4k.txt}
LIMIT=${LIMIT:-50}
RUN_MODE=${RUN_MODE:-full}
POINT_CLOUD_NAME=${POINT_CLOUD_NAME:-hunyuan3d_omni_40960}
SHAPE_LATENT_NAME=${SHAPE_LATENT_NAME:-octbvh}

SS_FLOW_CONFIG=${SS_FLOW_CONFIG:-configs/trellis2/gen/ss_flow_point_dit_1_3B_64_bf16.json}
SS_FLOW_CKPT=${SS_FLOW_CKPT:-checkpoints/point_to_mesh/ss_flow.pt}
SS_POINT_ENCODER_CKPT=${SS_POINT_ENCODER_CKPT:-checkpoints/point_to_mesh/ss_point_encoder.pt}
SS_VAE_CONFIG=${SS_VAE_CONFIG:-configs/trellis2/scvae/ss_vae_conv3d_16l8_fp16.json}
SS_VAE_DECODER_CKPT=${SS_VAE_DECODER_CKPT:-checkpoints/ss_vae/ss_vae_decoder.pt}
SLAT_FLOW_CONFIG=${SLAT_FLOW_CONFIG:-configs/trellis2/gen/slat_flow_point2octbvh_bf16.json}
SLAT_FLOW_CKPT=${SLAT_FLOW_CKPT:-checkpoints/point_to_mesh/slat_flow.pt}
SLAT_POINT_ENCODER_CKPT=${SLAT_POINT_ENCODER_CKPT:-checkpoints/point_to_mesh/slat_point_encoder.pt}
OCTBVH_CONFIG=${OCTBVH_CONFIG:-configs/bvhvae.yaml}
OCTBVH_CKPT=${OCTBVH_CKPT:-checkpoints/octbvh_vae/octbvh_vae.pth}
OCTEDGE_CONFIG=${OCTEDGE_CONFIG:-configs/octedge_bvh.yaml}
OCTEDGE_CKPT=${OCTEDGE_CKPT:-checkpoints/edgematch/edgematch.pth}

STEPS=${STEPS:-25}
SS_CFG_STRENGTH=${SS_CFG_STRENGTH:-1.5}
SLAT_CFG_STRENGTH=${SLAT_CFG_STRENGTH:-3.0}
CFG_INTERVAL_START=${CFG_INTERVAL_START:-0.0}
CFG_INTERVAL_END=${CFG_INTERVAL_END:-1.0}
RESCALE_T=${RESCALE_T:-1.0}
SEED=${SEED:-42}
AMP_DTYPE=${AMP_DTYPE:-bfloat16}
OVERWRITE=${OVERWRITE:-0}

RUN_FID=${RUN_FID:-0}
FID_RESOLUTION=${FID_RESOLUTION:-512}
FID_BATCH_SIZE=${FID_BATCH_SIZE:-32}
OUTPUT_DIR=${OUTPUT_DIR:-outputs/inference_pointcloud_${SUBSET}}

PYTHON_BIN=${PYTHON_BIN:-python}
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

mkdir -p "$OUTPUT_DIR"

INFER_ARGS=(
  tools/run_point_to_octmesh.py
  --run-mode "$RUN_MODE"
  --data-root "$DATA_ROOT"
  --subset "$SUBSET"
  --point-cloud-name "$POINT_CLOUD_NAME"
  --filelist "$FILELIST"
  --slat-flow-config "$SLAT_FLOW_CONFIG"
  --slat-flow-ckpt "$SLAT_FLOW_CKPT"
  --slat-point-encoder-ckpt "$SLAT_POINT_ENCODER_CKPT"
  --shape-latent-name "$SHAPE_LATENT_NAME"
  --octbvh-config "$OCTBVH_CONFIG"
  --octbvh-ckpt "$OCTBVH_CKPT"
  --octedge-config "$OCTEDGE_CONFIG"
  --output-dir "$OUTPUT_DIR"
  --steps "$STEPS"
  --slat-cfg-strength "$SLAT_CFG_STRENGTH"
  --cfg-interval "$CFG_INTERVAL_START" "$CFG_INTERVAL_END"
  --rescale-t "$RESCALE_T"
  --seed "$SEED"
  --device cuda
  --amp-dtype "$AMP_DTYPE"
)

if [ -n "$OCTEDGE_CKPT" ]; then
  INFER_ARGS+=(--octedge-ckpt "$OCTEDGE_CKPT")
fi
if [ "$RUN_MODE" = "full" ]; then
  INFER_ARGS+=(
    --ss-flow-config "$SS_FLOW_CONFIG"
    --ss-flow-ckpt "$SS_FLOW_CKPT"
    --ss-point-encoder-ckpt "$SS_POINT_ENCODER_CKPT"
    --ss-vae-config "$SS_VAE_CONFIG"
    --ss-vae-decoder-ckpt "$SS_VAE_DECODER_CKPT"
    --ss-cfg-strength "$SS_CFG_STRENGTH"
  )
fi
if [ -n "$LIMIT" ]; then
  INFER_ARGS+=(--limit "$LIMIT")
fi
if [ "$OVERWRITE" = "1" ]; then
  INFER_ARGS+=(--overwrite)
fi

"$PYTHON_BIN" "${INFER_ARGS[@]}" 2>&1 | tee "${OUTPUT_DIR}.log"

if [ "$RUN_FID" != "1" ]; then
  exit 0
fi

mkdir -p "$OUTPUT_DIR/eval"
"$PYTHON_BIN" tools/compute_image_cond_metrics.py \
  --metrics normal_fid \
  --filelist "$FILELIST" \
  ${LIMIT:+--limit "$LIMIT"} \
  --gt-template "$DATA_ROOT/%s/mesh_dumps/%s.pickle" \
  --pred-template "$OUTPUT_DIR/%s/meshes/%s/output.obj" \
  --device cuda:0 \
  --resolution "$FID_RESOLUTION" \
  --batch-size "$FID_BATCH_SIZE" \
  --output-json "$OUTPUT_DIR/eval/normal_fid.json" \
  2>&1 | tee "$OUTPUT_DIR/eval/normal_fid.log"
