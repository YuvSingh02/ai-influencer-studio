#!/usr/bin/env bash
# v4 setup on the GPU box (after v3/setup_v3.sh). Adds:
#  - Qwen-Image-Edit 2511 (better face consistency than 2509) + its 4-step Lightning LoRA
#  - FASHN VTON v1.5 (Apache-2.0, commercial OK) in its own venv, ~2 GB weights
set -e
cd /workspace/ComfyUI/models
wget -q -c -O diffusion_models/qwen_image_edit_2511_bf16.safetensors https://huggingface.co/Comfy-Org/Qwen-Image-Edit_ComfyUI/resolve/main/split_files/diffusion_models/qwen_image_edit_2511_bf16.safetensors
wget -q -c -O loras/Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors https://huggingface.co/lightx2v/Qwen-Image-Edit-2511-Lightning/resolve/main/Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors
cd /workspace
[ -d fashn ] || git clone -q https://github.com/fashn-AI/fashn-vton-1.5 fashn
python3 -m venv --system-site-packages /workspace/fashn_venv
/workspace/fashn_venv/bin/pip -q install -e /workspace/fashn
cd /workspace/fashn && HF_HOME=/workspace/hf_cache /workspace/fashn_venv/bin/python scripts/download_weights.py --weights-dir ./weights
cp "$(dirname "$0")/mira4.py" "$(dirname "$0")/vton_run.py" /workspace/influencer/ 2>/dev/null || true
echo "SETUP V4 DONE"
