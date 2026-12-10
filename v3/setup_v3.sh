#!/bin/bash
# Mira v3 setup = v2 setup + Qwen-Image-Edit 2509 (dress try-on / product placement). Apache-2.0 models.
#   bash setup_v3.sh [--train]
set -e
bash "$(dirname "$0")/setup_v2.sh" "$@"
M=/workspace/ComfyUI/models; HF=https://huggingface.co
E=$HF/Comfy-Org/Qwen-Image-Edit_ComfyUI/resolve/main/split_files
Q=$HF/Comfy-Org/Qwen-Image_ComfyUI/resolve/main/split_files
L=$HF/lightx2v/Qwen-Image-Lightning/resolve/main
cat > /workspace/dl_v3.txt <<EOT
diffusion_models $E/diffusion_models/qwen_image_edit_2509_fp8_e4m3fn.safetensors
text_encoders $Q/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors
vae $Q/vae/qwen_image_vae.safetensors
loras $L/Qwen-Image-Edit-2509/Qwen-Image-Edit-2509-Lightning-8steps-V1.0-bf16.safetensors
EOT
cat /workspace/dl_v3.txt | xargs -P 4 -n 2 sh -c 'wget -nv -c -P '"$M"'/$0 $1'
echo "SETUP V3 DONE"
