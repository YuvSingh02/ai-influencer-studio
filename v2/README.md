# Mira v2: phone-photo realism + photos AND reels

Status: **v2 trained + tested end to end (Dec 8-9, 2026)**. Photo LoRA (same face in every shot, phone-photo look) and Wan 2.2 video LoRA (face holds across all 81 frames). First 15-s reel made.

**Measured on an RTX A6000:** photo ≈ 10 s · 5-s clip at 720×896 ≈ 170 s · at 720×1280 ≈ 290 s · photo LoRA training 3500 steps ≈ 3.5 h · video LoRA 2500 steps ≈ 3.3 h.

**Hugging Face (`yuvraj1205/mira-lora/v2/`):** `mira_v2.safetensors` (photo), `mira_wan_high.safetensors` + `mira_wan_low.safetensors` (video), dataset, checkpoints, samples (photos, clip, reel).

**Tested defaults:** photo LoRA `mira_v2` (= step 2500) at **0.9** + realism **0.6**; body prompt *"toned slim-waisted figure, fit and healthy"* (the LoRA alone makes her fuller than the 25 % body-fat target).
Why v2 and what changed: see [../PLAN_v2.md](../PLAN_v2.md).

| Step | GPU | Time |
|---|---|---|
| Train (once) | 48 GB (RTX A6000) | ~6–7 h total |
| Make content later | 24–48 GB (32–48 GB best for reels) | photo ≈ 10 s, 5-s clip ≈ 2–4 min |

All models are Apache-2.0: Z-Image Turbo, Realstagram realism LoRA, Z-Image ControlNet Union 2.1, Wan 2.2 I2V 14B (fp8) + lightx2v 4-step.

## 0. Setup (copy-paste in the Jupyter terminal)
```bash
cd /workspace && git clone https://github.com/YuvSingh02/ai-influencer-studio.git
mkdir -p /workspace/influencer && cp ai-influencer-studio/*.py /workspace/influencer/ && cp ai-influencer-studio/v2/* /workspace/influencer/
bash /workspace/influencer/setup_v2.sh --train      # leave out --train when you only make content
cd /workspace/influencer
```

## 1. Build the v2 dataset (≈30 min)
```bash
/venv/main/bin/python mira2.py candidates 200     # 200 phone-style photos made with the v1 LoRA + realism LoRA
/venv/main/bin/python mira2.py score              # scores every face vs her reference photos
```
Open `sheets/score_1.jpg` … `score_4.jpg` (best first). Note any IDs that look wrong (age, body, hands), then:
```bash
/venv/main/bin/python mira2.py select 40 "017,052"   # 40 best, 40% close / 35% half / 25% full body, minus your rejects
```

## 2. Train both LoRAs (free ComfyUI's GPU memory first)
```bash
curl -s -X POST http://127.0.0.1:18188/free -H 'Content-Type: application/json' -d '{"unload_models":true,"free_memory":true}'
cd /workspace/ai-toolkit && . /workspace/aitk_venv/bin/activate
python run.py /workspace/influencer/train_photo_v2.yaml > /workspace/influencer/train_photo_v2.log 2>&1   # ~2.5 h
python /workspace/influencer/make_wan_yaml.py
python run.py /workspace/influencer/train_video_v2.yaml > /workspace/influencer/train_video_v2.log 2>&1   # ~3 h
```
Pick the best checkpoints (same test prompts, side by side), copy them to `ComfyUI/models/loras/` as
`mira_v2.safetensors`, `mira_wan_high.safetensors`, `mira_wan_low.safetensors`, and upload them to `yuvraj1205/mira-lora/v2/`.

## 3. Make content
```bash
/venv/main/bin/python mira2.py photo "mirror selfie in her bathroom, wearing a green satin slip dress, phone flash" 4
/venv/main/bin/python mira2.py clip posts_v2/0001.png "she laughs and fixes her hair, handheld phone video"
/venv/main/bin/python mira2.py reel coffee_walk      # 3 photos -> 3 clips -> 15 s 9:16 reel
```
Settings: photo LoRA 0.9 + realism 0.6 (set REAL_W=0.4 if her face drifts).
