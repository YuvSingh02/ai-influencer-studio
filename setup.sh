#!/bin/bash
# One-time setup on a fresh Vast.ai "ComfyUI" instance (48 GB GPU recommended).
# Downloads the models (~52 GB), installs AI-Toolkit, and optionally pulls the trained LoRA from Hugging Face.
# A private LoRA repo needs the HF_TOKEN environment variable (set it in your Vast.ai account settings, never paste it in code).
set -e
cd /workspace/ComfyUI/models
Z=https://huggingface.co/Comfy-Org/z_image_turbo/resolve/main/split_files
E=https://huggingface.co/Comfy-Org/Qwen-Image-Edit_ComfyUI/resolve/main/split_files
Q=https://huggingface.co/Comfy-Org/Qwen-Image_ComfyUI/resolve/main/split_files
L=https://huggingface.co/lightx2v/Qwen-Image-Lightning/resolve/main
cat > /workspace/dl.txt <<EOT
diffusion_models $Z/diffusion_models/z_image_turbo_bf16.safetensors
text_encoders $Z/text_encoders/qwen_3_4b.safetensors
vae $Z/vae/ae.safetensors
diffusion_models $E/diffusion_models/qwen_image_edit_2509_fp8_e4m3fn.safetensors
text_encoders $Q/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors
vae $Q/vae/qwen_image_vae.safetensors
loras $L/Qwen-Image-Edit-2509/Qwen-Image-Edit-2509-Lightning-8steps-V1.0-bf16.safetensors
EOT
cat /workspace/dl.txt | xargs -P 8 -n 2 sh -c 'wget -nv -c -P $0 $1'
echo "models done"

if [ "$1" == "--train" ]; then
  cd /workspace && git clone https://github.com/ostris/ai-toolkit.git
  python3 -m venv /workspace/aitk_venv && . /workspace/aitk_venv/bin/activate
  pip install --upgrade pip
  pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
  pip install -r /workspace/ai-toolkit/requirements.txt
  deactivate
  echo "trainer done"
fi

# Optional: pull a trained character LoRA from YOUR Hugging Face repo into ComfyUI.
# Usage: bash setup.sh [--train] [your-hf-name/your-lora-repo]   (skipped if not given or no access)
REPO="${2:-${1#--train}}"
if [ -n "$REPO" ] && [ "$REPO" != "--train" ]; then
/venv/main/bin/python - "$REPO" <<'PY' || echo "Could not download the LoRA (private repo or wrong name) - skipped."
import sys, shutil
from huggingface_hub import hf_hub_download, list_repo_files
repo = sys.argv[1]
for f in list_repo_files(repo):
    if f.endswith(".safetensors") and "/" not in f:
        shutil.copy(hf_hub_download(repo, f), "/workspace/ComfyUI/models/loras/" + f)
        print("LoRA ready:", f)
PY
fi
