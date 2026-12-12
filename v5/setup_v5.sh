#!/bin/bash
# Mira v5 - Goal 1: photo perfection (poses x camera angles x emotions), measured against the identity gate.
# One-time setup on a fresh Vast.ai "ComfyUI" instance (48 GB GPU). Needs HF_TOKEN in the Vast account env.
# Video models are NOT installed (video is paused until photos pass Goal 1).
# Licences: Z-Image Turbo, ControlNet Union 2.1, Qwen-Image-Edit 2511 + Lightning, fal Multiple-Angles LoRA: Apache-2.0;
# Z-Image-Turbo-SDA: MIT; BiRefNet: MIT; YuNet/SFace (OpenCV Zoo): Apache-2.0; rtmlib/DWPose: Apache-2.0.
set -e
M=/workspace/ComfyUI/models; HF=https://huggingface.co; W=/workspace/influencer
mkdir -p $M/model_patches $M/loras $M/onnx $M/background_removal $W
Z=$HF/Comfy-Org/z_image_turbo/resolve/main/split_files
E=$HF/Comfy-Org/Qwen-Image-Edit_ComfyUI/resolve/main/split_files
Q=$HF/Comfy-Org/Qwen-Image_ComfyUI/resolve/main/split_files
cat > /workspace/dl_v5.txt <<EOT
diffusion_models $Z/diffusion_models/z_image_turbo_bf16.safetensors
text_encoders $Z/text_encoders/qwen_3_4b.safetensors
vae $Z/vae/ae.safetensors
loras $HF/diobrando0/realstagram-zimg/resolve/main/REALSTAGRAM_ZIMG.safetensors
loras $HF/F16/z-image-turbo-sda/resolve/main/zit_sda_v1.safetensors
model_patches $HF/alibaba-pai/Z-Image-Turbo-Fun-Controlnet-Union-2.1/resolve/main/Z-Image-Turbo-Fun-Controlnet-Union-2.1-2602-8steps.safetensors
diffusion_models $E/diffusion_models/qwen_image_edit_2511_bf16.safetensors
text_encoders $Q/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors
vae $Q/vae/qwen_image_vae.safetensors
loras $HF/lightx2v/Qwen-Image-Edit-2511-Lightning/resolve/main/Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors
loras $HF/fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA/resolve/main/qwen-image-edit-2511-multiple-angles-lora.safetensors
background_removal $HF/Comfy-Org/BiRefNet/resolve/main/background_removal/birefnet.safetensors
EOT
cat /workspace/dl_v5.txt | xargs -P 6 -n 2 sh -c 'wget -nv -c -P '"$M"'/$0 $1'
G=https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models
wget -nv -c -P $M/onnx $G/face_detection_yunet/face_detection_yunet_2023mar.onnx
wget -nv -c -P $M/onnx $G/face_recognition_sface/face_recognition_sface_2021dec.onnx
/venv/main/bin/pip install -q opencv-python-headless rtmlib onnxruntime-gpu nudenet
# code
cd /workspace && [ -d ai-influencer-studio ] || git clone -q https://github.com/YuvSingh02/ai-influencer-studio.git
cd ai-influencer-studio && git pull -q
cp *.py v2/*.py v3/*.py v3/*.json v4/*.py v5/*.py $W/ 2>/dev/null || true
# Mira's own files from the private Hugging Face repo: LoRAs, approved photos (identity gate base), design refs
/venv/main/bin/python - <<'PY'
import os, glob, shutil
from huggingface_hub import hf_hub_download, snapshot_download
R, T, L, W = "yuvraj1205/mira-lora", os.environ["HF_TOKEN"], "/workspace/ComfyUI/models/loras/", "/workspace/influencer"
for f in ["v2/mira_v2.safetensors", "v3/mira_v3.safetensors"]:
    shutil.copy(hf_hub_download(R, f, token=T), L + f.split("/")[-1]); print("LoRA", f)
p = snapshot_download(R, allow_patterns=["v2/dataset_v2/*", "design/G*.png"], local_dir=W + "/hf_base", token=T)
os.makedirs(W + "/base", exist_ok=True); os.makedirs(W + "/refs", exist_ok=True)
for f in glob.glob(p + "/v2/dataset_v2/*.png"): shutil.copy(f, W + "/base/")
for f in glob.glob(p + "/design/G*.png"): shutil.copy(f, W + "/refs/design_" + os.path.basename(f))
print("base photos", len(os.listdir(W + "/base")))
PY
du -sh $M; echo "SETUP V5 DONE"
