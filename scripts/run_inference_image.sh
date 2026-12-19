#!/bin/bash
# Full image -> SS -> SLat -> OctBVH/EdgeMatch inference (and optional evaluation).
#
# Usage:
#   bash scripts/run_inference_image.sh
#   LIMIT=10 RUN_FID=0 bash scripts/run_inference_image.sh
set -euo pipefail

DATA_ROOT=${DATA_ROOT:-data/Objaverse}
SUBSET=${SUBSET:-Toys4k}
FILELIST=${FILELIST:-data/Objaverse/filelist/Toys4k.txt}
LIMIT=${LIMIT:-50}

SS_FLOW_CONFIG=${SS_FLOW_CONFIG:-configs/trellis2/gen/ss_flow_img_dit_1_3B_64_bf16.json}
SS_FLOW_CKPT=${SS_FLOW_CKPT:-checkpoints/image_to_mesh/ss_flow.pt}
SS_VAE_CONFIG=${SS_VAE_CONFIG:-configs/trellis2/scvae/ss_vae_conv3d_16l8_fp16.json}
SS_VAE_DECODER_CKPT=${SS_VAE_DECODER_CKPT:-checkpoints/ss_vae/ss_vae_decoder.pt}
SLAT_FLOW_CONFIG=${SLAT_FLOW_CONFIG:-configs/trellis2/gen/slat_flow_img2octbvh_bf16.json}
SLAT_FLOW_CKPT=${SLAT_FLOW_CKPT:-checkpoints/image_to_mesh/slat_flow.pt}
OCTBVH_CONFIG=${OCTBVH_CONFIG:-configs/bvhvae.yaml}
OCTBVH_CKPT=${OCTBVH_CKPT:-checkpoints/octbvh_vae/octbvh_vae.pth}
OCTEDGE_CONFIG=${OCTEDGE_CONFIG:-configs/octedge_bvh.yaml}
OCTEDGE_CKPT=${OCTEDGE_CKPT:-checkpoints/edgematch/edgematch.pth}

STEPS=${STEPS:-25}
SS_CFG_STRENGTH=${SS_CFG_STRENGTH:-4.0}
SLAT_CFG_STRENGTH=${SLAT_CFG_STRENGTH:-5.0}
CFG_INTERVAL_START=${CFG_INTERVAL_START:-0.5}
CFG_INTERVAL_END=${CFG_INTERVAL_END:-1.0}
RESCALE_T=${RESCALE_T:-3.0}
SEED=${SEED:-42}
AMP_DTYPE=${AMP_DTYPE:-bfloat16}
OVERWRITE=${OVERWRITE:-0}

RUN_FID=${RUN_FID:-0}
FID_RESOLUTION=${FID_RESOLUTION:-512}
FID_BATCH_SIZE=${FID_BATCH_SIZE:-32}
OUTPUT_DIR=${OUTPUT_DIR:-outputs/inference_image_${SUBSET}}

PYTHON_BIN=${PYTHON_BIN:-python}
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

mkdir -p "$OUTPUT_DIR"

INFER_ARGS=(
  tools/run_image_to_octmesh.py
  --run-mode full
  --data-root "$DATA_ROOT"
  --subset "$SUBSET"
  --filelist "$FILELIST"
  --ss-flow-config "$SS_FLOW_CONFIG"
  --ss-flow-ckpt "$SS_FLOW_CKPT"
  --ss-vae-config "$SS_VAE_CONFIG"
  --ss-vae-decoder-ckpt "$SS_VAE_DECODER_CKPT"
  --slat-flow-config "$SLAT_FLOW_CONFIG"
  --slat-flow-ckpt "$SLAT_FLOW_CKPT"
  --octbvh-config "$OCTBVH_CONFIG"
  --octbvh-ckpt "$OCTBVH_CKPT"
  --octedge-config "$OCTEDGE_CONFIG"
  --output-dir "$OUTPUT_DIR"
  --steps "$STEPS"
  --ss-cfg-strength "$SS_CFG_STRENGTH"
  --slat-cfg-strength "$SLAT_CFG_STRENGTH"
  --cfg-interval "$CFG_INTERVAL_START" "$CFG_INTERVAL_END"
  --rescale-t "$RESCALE_T"
  --seed "$SEED"
  --device cuda
  --amp-dtype "$AMP_DTYPE"
)

if [ -n "$LIMIT" ]; then
  INFER_ARGS+=(--limit "$LIMIT")
fi
if [ -n "$OCTEDGE_CKPT" ]; then
  INFER_ARGS+=(--octedge-ckpt "$OCTEDGE_CKPT")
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
  --filelist "$FILELIST" \
  ${LIMIT:+--limit "$LIMIT"} \
  --metrics normal_fid uni3d_sim ulip_sim \
  --gt-template "$DATA_ROOT/%s/mesh_dumps/%s.pickle" \
  --pred-template "$OUTPUT_DIR/%s/meshes/%s/output.obj" \
  --cond-image-dir-template "$DATA_ROOT/%s/renders_cond/%s" \
  --cond-view 5 \
  --device cuda:0 \
  --resolution "$FID_RESOLUTION" \
  --batch-size "$FID_BATCH_SIZE" \
  --output-json "$OUTPUT_DIR/eval/image_cond_metrics.json" \
  2>&1 | tee "$OUTPUT_DIR/eval/image_cond_metrics.log"
