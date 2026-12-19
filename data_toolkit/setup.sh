#!/usr/bin/env bash
set -euo pipefail

pip install pillow imageio imageio-ffmpeg tqdm easydict opencv-python-headless pandas trimesh ocnn objaverse "huggingface_hub[cli]"
pip install "git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8"
