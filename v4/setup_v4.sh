#!/usr/bin/env bash
# v4 setup on the GPU box (after v3/setup_v3.sh). Adds:
#  - Qwen-Image-Edit 2511 (better face consistency than 2509) + its 4-step Lightning LoRA
#  - FASHN VTON v1.5 (Apache-2.0, commercial OK) in its own venv, ~2 GB weights
#  - BiRefNet person mask (MIT), the identity gate (qc.py + 40 approved Mira photos in base/), content recipe (v31_settings.json)
# These public models are not stored in our Hugging Face repo on purpose: they download free from their official repos.
set -e
cd /workspace/ComfyUI/models
wget -q -c -O diffusion_models/qwen_image_edit_2511_bf16.safetensors https://huggingface.co/Comfy-Org/Qwen-Image-Edit_ComfyUI/resolve/main/split_files/diffusion_models/qwen_image_edit_2511_bf16.safetensors
wget -q -c -O loras/Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors https://huggingface.co/lightx2v/Qwen-Image-Edit-2511-Lightning/resolve/main/Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors
cd /workspace
[ -d fashn ] || git clone -q https://github.com/fashn-AI/fashn-vton-1.5 fashn
python3 -m venv --system-site-packages /workspace/fashn_venv
/workspace/fashn_venv/bin/pip -q install -e /workspace/fashn
cd /workspace/fashn && HF_HOME=/workspace/hf_cache /workspace/fashn_venv/bin/python scripts/download_weights.py --weights-dir ./weights
cp "$(dirname "$0")/mira4.py" "$(dirname "$0")/vton_run.py" "$(dirname "$0")/build_catalog.py" /workspace/influencer/ 2>/dev/null || true
# BiRefNet (MIT, built into ComfyUI) - person mask for the garment gate
mkdir -p /workspace/ComfyUI/models/background_removal
wget -q -c -O /workspace/ComfyUI/models/background_removal/birefnet.safetensors https://huggingface.co/Comfy-Org/BiRefNet/resolve/main/background_removal/birefnet.safetensors
# identity gate: approved Mira photos (base/), gate code and the content recipe (v2 LoRA + v2 face pass)
cp "$(dirname "$0")/../v3/qc.py" "$(dirname "$0")/../v3/v31_settings.json" /workspace/influencer/ 2>/dev/null || true
/venv/main/bin/python - <<'PY'
import os, glob, shutil
from huggingface_hub import snapshot_download
p = snapshot_download("yuvraj1205/mira-lora", allow_patterns=["v2/dataset_v2/*.png"], local_dir="/workspace/influencer/hf_base", token=os.environ["HF_TOKEN"])
os.makedirs("/workspace/influencer/base", exist_ok=True)
for f in glob.glob(p + "/v2/dataset_v2/*.png"): shutil.copy(f, "/workspace/influencer/base/")
print("base photos:", len(os.listdir("/workspace/influencer/base")))
PY
echo "SETUP V4 DONE"
