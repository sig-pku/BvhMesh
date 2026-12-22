<div align="center">

# BvhMesh: Face-First Mesh Generation on a Bounding Volume Hierarchy

<p>
  <a href="https://wst2001.github.io/">Si-Tong Wei</a><sup>1*</sup>,
  Ran Dan<sup>1</sup>,
  Enyu Luo<sup>1</sup>,
  <a href="https://justimyhxu.github.io/">Yinghao Xu</a><sup>2,3</sup>,
  <a href="https://baoquanchen.info/">Baoquan Chen</a><sup>1</sup>,
  <a href="https://wang-ps.github.io/">Peng-Shuai Wang</a><sup>1&dagger;</sup>
</p>
<p>
  <sup>1</sup>Peking University &nbsp;&nbsp;
  <sup>2</sup>Hong Kong University of Science and Technology &nbsp;&nbsp;
  <sup>3</sup>Robbyant
</p>
<p>
  <sup>*</sup>Work done during an internship at Robbyant. &nbsp;&nbsp;
  <sup>&dagger;</sup>Corresponding author.
</p>
<p><strong>Accepted to ICLR 2027</strong></p>

<p>
  <a href="https://arxiv.org/abs/2612.33031"><img src="https://img.shields.io/badge/arXiv-2612.33031-b31b1b.svg" alt="arXiv"></a>
  <a href="https://bvhmesh.pages.dev/"><img src="https://img.shields.io/badge/Project-Page-blue.svg" alt="Project Page"></a>
  <a href="https://huggingface.co/wst2001/BvhMesh"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-yellow.svg" alt="Hugging Face"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License"></a>
</p>

</div>

![Teaser](assets/teaser.png)

Official implementation of **BvhMesh**, a face-first flow-based framework for generating compact, artist-style 3D meshes with clean topology from point clouds or single images.

### Highlights
- **Face-First Parallel Generation**: Directly predicts triangles in parallel via a hierarchical VAE and two-stage conditional flow matching, generating compact artist-style meshes in ~15 seconds per mesh even beyond 10,000 faces.
- **OctBVH Representation**: Organizes triangles in an octree-aligned bounding volume hierarchy whose nested bounding boxes provide coarse-to-fine local coordinate frames, while octree alignment enables efficient sparse convolutions across the hierarchy.
- **EdgeMatch Stitching**: Recovers mesh connectivity through learned one-to-one half-edge matching with explicit topology and orientability checks (rejecting collapsed triangles, duplicate faces, non-manifold edges, and non-orientable loops) followed by per-component normal unification, yielding zero non-manifold edges and 100% winding-consistent meshes.

---

## Table of Contents
- [Overview](#overview)
- [Installation](#installation)
- [Pretrained Checkpoints](#pretrained-checkpoints)
- [Quick Start & Inference](#quick-start--inference)
- [Data Preparation](#data-preparation)
- [Training](#training)
- [Evaluation](#evaluation)
- [Acknowledgements, License & Citation](#acknowledgements-license--citation)

---

## Overview

![Pipeline](assets/pipeline.png)

BvhMesh decouples artist-style mesh generation into three modular stages across `trellis2/` and `octbvh/`:

1. **Stage 1 — Sparse Structure (`trellis2/`)**: A conditional flow matching model (`SparseStructureFlowModel`) and 3D convolutional VAE (`SparseStructureDecoder`) predict a $64^3$ sparse voxel occupancy grid from an image or point cloud.
2. **Stage 2 — Structured Latent & OctBVH VAE (`trellis2/` + `octbvh/`)**: A sparse flow model (`ElasticSLatFlowModel`) generates per-voxel 32-channel structured latents on the occupied $64^3$ voxels, which the hierarchical `OctBVH` VAE (`BVHVAE`) decodes in parallel into a triangle soup.
3. **Stage 3 — EdgeMatch Stitching (`octbvh/octedge/`)**: `OctEdgeBVH` denoises triangle corners, predicts one-to-one half-edge matches, filters proposals with an incremental manifold + parity union-find, and unifies per-component face normals via `fix_normals(multibody=True)`.

---

## Installation

Tested on Linux with Python 3.10, PyTorch 2.8.0, and CUDA 12.8 (CUDA 12.4 and 13.0 are also supported).  

```bash
git clone https://github.com/sig-pku/BvhMesh.git
cd BvhMesh

# One-click setup: creates conda env `bvhmesh` and installs all dependencies (default: CUDA 12.8).
bash setup.sh
conda activate bvhmesh
```

You can optionally specify `--cuda <12.4|12.8|13.0>`, `--env-name <name>`, or `--no-new-env` to install into the currently active environment.

---

## Pretrained Checkpoints

Download the pretrained checkpoints from [Hugging Face](https://huggingface.co/wst2001/BvhMesh) into `checkpoints/`:

```bash
huggingface-cli download wst2001/BvhMesh --local-dir checkpoints
```

| Module | Description | Config | Checkpoint (`checkpoints/`) |
|---|------|---|---|
| **SS VAE** | $64^3 \leftrightarrow 16^3 \times 8$ sparse structure VAE | `configs/trellis2/scvae/ss_vae_conv3d_16l8_fp16.json` | `ss_vae/ss_vae_{encoder,decoder}.pt` |
| **OctBVH VAE** | Hierarchical OctBVH VAE (outputs triangle soup) | `configs/bvhvae.yaml` | `octbvh_vae/octbvh_vae.pth` |
| **EdgeMatch** | Learned half-edge stitching (`OctEdgeBVH`) | `configs/octedge_bvh.yaml` | `edgematch/edgematch.pth` |
| **Point-to-Mesh Flows** | Point-conditioned SS Flow & SLat Flow (with paired point encoders) | `configs/trellis2/gen/*_point*.json` | `point_to_mesh/{ss,slat}_{flow,point_encoder}.pt` |
| **Image-to-Mesh Flows** | Image-conditioned SS Flow & SLat Flow | `configs/trellis2/gen/*_img*.json` | `image_to_mesh/{ss,slat}_flow.pt` |
| **Condition Encoders** | [Hunyuan3D-Omni](https://huggingface.co/tencent/Hunyuan3D-Omni) point encoder (for training from scratch) / DINOv3 (auto-downloaded for image conditioning) | — | Official Links |

---

## Quick Start & Inference

We provide verified example inputs under `assets/examples/`:
- **Images**: `assets/examples/images/{chair,suv,bottle,sheep}.png`
- **Point clouds** (40,960 points + normals in Z-up canonical frame): `assets/examples/pointclouds/{armored_soldier,sports_car,stylized_cat,mechanical_robot,raised_pavilion}.npz`

### 1. Single-Sample Inference (Python API)

#### Single Image to Mesh
```python
import torch
from PIL import Image
from trellis2.pipelines import Trellis2ImageToOctMeshPipeline

pipe = Trellis2ImageToOctMeshPipeline.from_components(
    ss_flow_config="configs/trellis2/gen/ss_flow_img_dit_1_3B_64_bf16.json",
    ss_flow_ckpt="checkpoints/image_to_mesh/ss_flow.pt",
    ss_vae_config="configs/trellis2/scvae/ss_vae_conv3d_16l8_fp16.json",
    ss_vae_decoder_ckpt="checkpoints/ss_vae/ss_vae_decoder.pt",
    slat_flow_config="configs/trellis2/gen/slat_flow_img2octbvh_bf16.json",
    slat_flow_ckpt="checkpoints/image_to_mesh/slat_flow.pt",
    octbvh_config="configs/bvhvae.yaml",
    octbvh_ckpt="checkpoints/octbvh_vae/octbvh_vae.pth",
    octedge_config="configs/octedge_bvh.yaml",
    octedge_ckpt="checkpoints/edgematch/edgematch.pth",
    load_octmesh=True,
    device="cuda",
    steps=25,
    cfg_interval=(0.5, 1.0),
    rescale_t=3.0,
)

image = Image.open("assets/examples/images/chair.png")
with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
    out = pipe.run(
        image,
        seed=42,
        sparse_structure_sampler_params={"guidance_strength": 4.0},
        slat_sampler_params={"guidance_strength": 5.0},
        preprocess_image=True,  # Uses existing alpha if RGBA, else removes background via rembg
    )

out["mesh"].export("output.obj")
out["triangle_soup"].export("triangle_soup.obj")
```

#### Point Cloud to Mesh
```python
import numpy as np
import torch
from trellis2.pipelines import Trellis2PointToOctMeshPipeline

pipe = Trellis2PointToOctMeshPipeline.from_components(
    ss_flow_config="configs/trellis2/gen/ss_flow_point_dit_1_3B_64_bf16.json",
    ss_flow_ckpt="checkpoints/point_to_mesh/ss_flow.pt",
    ss_point_encoder_checkpoint="checkpoints/point_to_mesh/ss_point_encoder.pt",
    ss_vae_config="configs/trellis2/scvae/ss_vae_conv3d_16l8_fp16.json",
    ss_vae_decoder_ckpt="checkpoints/ss_vae/ss_vae_decoder.pt",
    slat_flow_config="configs/trellis2/gen/slat_flow_point2octbvh_bf16.json",
    slat_flow_ckpt="checkpoints/point_to_mesh/slat_flow.pt",
    slat_point_encoder_checkpoint="checkpoints/point_to_mesh/slat_point_encoder.pt",
    octbvh_config="configs/bvhvae.yaml",
    octbvh_ckpt="checkpoints/octbvh_vae/octbvh_vae.pth",
    octedge_config="configs/octedge_bvh.yaml",
    octedge_ckpt="checkpoints/edgematch/edgematch.pth",
    load_octmesh=True,
    device="cuda",
    steps=25,
    cfg_interval=(0.0, 1.0),
    rescale_t=1.0,
)

with np.load("assets/examples/pointclouds/sports_car.npz") as data:
    pts = torch.from_numpy(data["points"].astype(np.float32))
    nrm = torch.from_numpy(data["normals"].astype(np.float32))
pc = torch.cat([pts, nrm, torch.zeros(pts.shape[0], 1)], dim=-1).unsqueeze(0)

with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
    out = pipe.run(
        pc,
        seed=42,
        sparse_structure_sampler_params={"guidance_strength": 1.5},
        slat_sampler_params={"guidance_strength": 3.0},
    )

out["mesh"].export("output.obj")
out["triangle_soup"].export("triangle_soup.obj")
```

Each inference run produces the final stitched mesh (`output.obj`), the pre-stitching triangle soup (`triangle_soup.obj`), and (in dataset batch mode) the Stage-1 sparse voxels (`voxels.ply`).

### 2. Batch Dataset Inference (e.g., Toys4K Evaluation)

- **Image-conditioned**: `tools/run_image_to_octmesh.py` (template: `scripts/run_inference_image.sh`)
- **Point-cloud-conditioned**: `tools/run_point_to_octmesh.py` (template: `scripts/run_inference_pointcloud.sh`)

```bash
# Image-conditioned full pipeline
python tools/run_image_to_octmesh.py \
  --run-mode full \
  --data-root data/Objaverse \
  --subset Toys4k \
  --filelist data/Objaverse/filelist/Toys4k.txt \
  --ss-flow-config configs/trellis2/gen/ss_flow_img_dit_1_3B_64_bf16.json \
  --ss-flow-ckpt checkpoints/image_to_mesh/ss_flow.pt \
  --ss-vae-config configs/trellis2/scvae/ss_vae_conv3d_16l8_fp16.json \
  --ss-vae-decoder-ckpt checkpoints/ss_vae/ss_vae_decoder.pt \
  --slat-flow-config configs/trellis2/gen/slat_flow_img2octbvh_bf16.json \
  --slat-flow-ckpt checkpoints/image_to_mesh/slat_flow.pt \
  --octbvh-config configs/bvhvae.yaml \
  --octbvh-ckpt checkpoints/octbvh_vae/octbvh_vae.pth \
  --octedge-config configs/octedge_bvh.yaml \
  --octedge-ckpt checkpoints/edgematch/edgematch.pth \
  --output-dir outputs/image_inference \
  --steps 25 --ss-cfg-strength 4.0 --slat-cfg-strength 5.0 \
  --amp-dtype bfloat16
```

Supported `--run-mode` values:
- `full`: end-to-end Condition → SS Flow + SS VAE → SLat Flow → OctBVH VAE → EdgeMatch → mesh
- `slat_bvhvae`: ground-truth voxel coords → SLat Flow → OctBVH VAE → EdgeMatch → mesh
- `bvhvae` (image script): ground-truth structured latents → OctBVH VAE → EdgeMatch → mesh
- `ss_voxel`: Stage-1 sparse voxel prediction only (`voxels/*.ply`)

---

## Data Preparation

All models are trained on **175,039** filtered meshes curated from Objaverse-XL, ABO, HSSD, and 3D-FUTURE (following TRELLIS-500K), and evaluated on **1,373** held-out meshes from Toys4K.

See [`data_toolkit/README.md`](data_toolkit/README.md) for detailed instructions. In brief, run the following steps for each subset (and re-run `data_toolkit/build_metadata.py` after each step to merge `metadata.csv`):

1. **Download & metadata**: `data_toolkit/download.py` and `data_toolkit/build_metadata.py`
2. **Mesh extraction & filtering**: `data_toolkit/dump_mesh.py` (Blender) and `tools/build_filelist.py`
3. **Sparse voxelization ($64^3$, unit cube)**: `data_toolkit/voxelize.py --root <ROOT>`
4. **Conditioning inputs**:
   - Multi-view conditioning images: `data_toolkit/render_cond.py <SUBSET> --root <ROOT>`
   - Oriented point clouds (40,960 points + normals): `data_toolkit/sample_point_cloud.py --root <ROOT> --num_points 40960`
5. **Pre-encode latents**:
   - Stage-1 SS latents: `data_toolkit/encode_ss_latent.py --root <ROOT> --resolution 64 ...`
   - Stage-2 OctBVH shape latents: `main_octbvh.py` with `SOLVER.inference_mode shape_latent` (see Stage 2b below)

---

## Training

Train the five components in dependency order:

### Stage 1a: Sparse Structure VAE (`SS VAE`)
```bash
python train_trellis2.py \
  --config configs/trellis2/scvae/ss_vae_conv3d_16l8_fp16.json \
  --output_dir logs/ss_vae \
  --data_dir data/Objaverse/ObjaverseXL_sketchfab,data/Objaverse/ObjaverseXL_github,data/Objaverse/ABO,data/Objaverse/HSSD,data/Objaverse/3D-FUTURE \
  --ckpt none \
  --num_gpus 8
```

### Stage 1b: Sparse Structure Flow (`SS Flow`, Image or Point)
First encode `ss_latents/` with `data_toolkit/encode_ss_latent.py`, then launch `train_trellis2.py` with a JSON `--data_dir` mapping (see `scripts/run_ss_flow.sh` and `scripts/run_ss_flow_pointcloud.sh`):
```bash
# Image-conditioned SS Flow (swap config for ss_flow_point_dit_1_3B_64_bf16.json for point clouds)
python train_trellis2.py \
  --config configs/trellis2/gen/ss_flow_img_dit_1_3B_64_bf16.json \
  --output_dir logs/ss_flow_img \
  --data_dir '<JSON_DATA_MAPPING>' \
  --ckpt none \
  --num_gpus 8
```

### Stage 2a: OctBVH VAE
```bash
torchrun --nproc_per_node 8 main_octbvh.py \
  --config configs/bvhvae.yaml \
  SOLVER.run train \
  SOLVER.ddp_mode torchrun \
  SOLVER.logdir logs/octbvh_vae \
  DATA.train.filelist data/Objaverse/filelist/train.txt \
  DATA.test.filelist data/Objaverse/filelist/Toys4k.txt
```

### Stage 2b: Structured Latent Flow (`SLat Flow`, Image or Point)
First export `shape_latents/` with the trained OctBVH VAE encoder (template: `scripts/gen_slat.sh`), merge metadata via `data_toolkit/build_metadata.py`, and compute latent normalization statistics with `tools/compute_normalization.py`:
```bash
torchrun --nproc_per_node 8 main_octbvh.py \
  --config logs/octbvh_vae/all_configs.yaml \
  SOLVER.run evaluate \
  SOLVER.ddp_mode torchrun \
  SOLVER.ckpt logs/octbvh_vae/checkpoints/<CKPT>.model.pth \
  SOLVER.logdir logs/shape_latent_exports \
  SOLVER.eval_epoch 1 SOLVER.eval_step -1 \
  SOLVER.inference_mode shape_latent \
  SOLVER.shape_latent_root data/Objaverse/<SUBSET> \
  SOLVER.shape_latent_name <LATENT_NAME> \
  DATA.test.filelist data/Objaverse/filelist/<SUBSET>.txt

python tools/compute_normalization.py --data_dir '<JSON_DATA_MAPPING>'
```
Update `dataset.args.normalization` in the SLat Flow config, then train (templates: `scripts/run_slat_flow_pointcloud.sh`):
```bash
python train_trellis2.py \
  --config configs/trellis2/gen/slat_flow_img2octbvh_bf16.json \
  --output_dir logs/slat_flow_img \
  --data_dir '<JSON_DATA_MAPPING>' \
  --ckpt none \
  --num_gpus 8
```

### Stage 3: EdgeMatch (`OctEdgeBVH`)
```bash
torchrun --nproc_per_node 8 main_octedge.py \
  --config configs/octedge_bvh.yaml \
  SOLVER.run train \
  SOLVER.ddp_mode torchrun \
  SOLVER.logdir logs/edgematch \
  DATA.train.filelist data/Objaverse/filelist/train.txt \
  DATA.test.filelist data/Objaverse/filelist/Toys4k.txt
```

---

## Evaluation

- **Geometric Accuracy (CD / HD / NC)**:
  ```bash
  python tools/compute_mesh_chamfer.py \
    --filelist data/Objaverse/filelist/Toys4k.txt \
    --train-template 'data/Objaverse/%s/mesh_dumps/%s.pickle' \
    --recon-template 'outputs/inference/%s/meshes/%s/output.obj' \
    --num-samples 100000 \
    --output-json outputs/eval/chamfer.json
  ```
- **Topology & Surface Quality** (non-manifold edges/vertices, degenerate/duplicate faces, boundary edges, winding consistency, surface precision/recall):
  ```bash
  python tools/evaluate_mesh_quality.py --help
  # Optional area-capacitated surface matching (redundant / unsupported area):
  python tools/evaluate_area_capacity.py --help
  ```
- **Image-Conditioned Perceptual Metrics (Normal FID / Uni3D-Sim / ULIP-Sim)**:
  ```bash
  python tools/compute_image_cond_metrics.py \
    --filelist data/Objaverse/filelist/Toys4k.txt \
    --metrics normal_fid uni3d_sim ulip_sim \
    --gt-template 'data/Objaverse/%s/mesh_dumps/%s.pickle' \
    --pred-template 'outputs/image_inference/%s/meshes/%s/output.obj' \
    --cond-image-dir-template 'data/Objaverse/%s/renders_cond/%s' \
    --cond-view 5 \
    --output-json outputs/eval/image_cond_metrics.json
  ```

---

## Acknowledgements, License & Citation

### Acknowledgements
Our implementation builds upon several open-source projects:
- [TRELLIS.2](https://github.com/microsoft/TRELLIS.2) for the sparse structure VAE and conditional flow matching framework
- [O-CNN](https://github.com/octree-nn/ocnn-pytorch) and [OctFormer](https://github.com/octree-nn/octformer) for octree representations and sparse transformer layers
- [Hunyuan3D-Omni](https://github.com/Tencent-Hunyuan/Hunyuan3D-Omni) for the point-cloud conditioning encoder
- [Uni3D](https://github.com/baaivision/Uni3D) and [ULIP](https://github.com/salesforce/ULIP) for image-conditioned evaluation metrics

### License
This project is released under the **MIT License** (see `LICENSE`). Third-party components retain their respective upstream licenses (see notices under `tools/metrics/`).

### Citation
If you find BvhMesh useful in your research, please consider citing:
```bibtex
@inproceedings{wei2027bvhmesh,
  title         = {{BvhMesh}: Face-First Mesh Generation on a Bounding Volume Hierarchy},
  author        = {Wei, Si-Tong and Dan, Ran and Luo, Enyu and Xu, Yinghao and Chen, Baoquan and Wang, Peng-Shuai},
  booktitle     = {International Conference on Learning Representations (ICLR)},
  year          = {2027},
  eprint        = {2612.33031},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV}
}
```
