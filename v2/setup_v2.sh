#!/bin/bash
# Mira v2 - one-time setup on a fresh Vast.ai "ComfyUI" instance.
#   bash setup_v2.sh            -> content mode: photo + video models + Mira LoRAs (needs 24-48 GB GPU)
#   bash setup_v2.sh --train    -> also installs the AI-Toolkit trainer (training needs 48 GB, e.g. RTX A6000)
# A private LoRA repo needs the HF_TOKEN environment variable (Vast.ai account settings). Never paste tokens in code.
# All models below are Apache-2.0 (commercial use OK).
set -e
M=/workspace/ComfyUI/models
mkdir -p $M/model_patches $M/loras $M/onnx /workspace/influencer
HF=https://huggingface.co
Z=$HF/Comfy-Org/z_image_turbo/resolve/main/split_files
W=$HF/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files
W1=$HF/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files
cat > /workspace/dl_v2.txt <<EOT
diffusion_models $Z/diffusion_models/z_image_turbo_bf16.safetensors
text_encoders $Z/text_encoders/qwen_3_4b.safetensors
vae $Z/vae/ae.safetensors
loras $HF/diobrando0/realstagram-zimg/resolve/main/REALSTAGRAM_ZIMG.safetensors
model_patches $HF/alibaba-pai/Z-Image-Turbo-Fun-Controlnet-Union-2.1/resolve/main/Z-Image-Turbo-Fun-Controlnet-Union-2.1-2602-8steps.safetensors
diffusion_models $W/diffusion_models/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors
diffusion_models $W/diffusion_models/wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors
loras $W/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors
loras $W/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors
text_encoders $W1/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors
vae $W1/vae/wan_2.1_vae.safetensors
EOT
cat /workspace/dl_v2.txt | xargs -P 6 -n 2 sh -c 'wget -nv -c -P '"$M"'/$0 $1'
# face-similarity models for dataset scoring (OpenCV Zoo, Apache-2.0)
G=https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models
wget -nv -c -P $M/onnx $G/face_detection_yunet/face_detection_yunet_2023mar.onnx
wget -nv -c -P $M/onnx $G/face_recognition_sface/face_recognition_sface_2021dec.onnx
/venv/main/bin/pip install -q opencv-python-headless   # face scoring (mira2.py score)
echo "models done"; du -sh $M

if [ "$1" == "--train" ]; then
  cd /workspace && [ -d ai-toolkit ] || git clone https://github.com/ostris/ai-toolkit.git
  python3 -m venv /workspace/aitk_venv && . /workspace/aitk_venv/bin/activate
  pip install -q --upgrade pip
  pip install -q torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
  pip install -q -r /workspace/ai-toolkit/requirements.txt
  deactivate; echo "trainer done"
fi

# Mira LoRAs (v1 photo LoRA is needed to build the v2 dataset; v2 photo + video LoRAs once trained)
/venv/main/bin/python - <<'PY' || echo "LoRA download skipped (no HF access)"
import shutil
from huggingface_hub import hf_hub_download, list_repo_files
repo = "yuvraj1205/mira-lora"; L = "/workspace/ComfyUI/models/loras/"
files = list_repo_files(repo)
for f in ["mira.safetensors", "v2/mira_v2.safetensors", "v2/mira_wan_high.safetensors", "v2/mira_wan_low.safetensors"]:
    if f in files:
        shutil.copy(hf_hub_download(repo, f), L + f.split("/")[-1]); print("LoRA ready:", f)
for f in files:   # v1 design + dataset refs for face scoring
    if f.startswith("design/G") or f in ("dataset/000.png", "dataset/014.png", "dataset/046.png"):
        p = hf_hub_download(repo, f); d = "/workspace/influencer/refs/"; import os; os.makedirs(d, exist_ok=True)
        shutil.copy(p, d + f.replace("/", "_"))
PY
echo "SETUP DONE"
