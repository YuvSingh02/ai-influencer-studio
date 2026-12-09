# AI Influencer — "Mira" (consistent AI character with a LoRA)

> **Use [v2](v2/README.md)** (phone-photo realism, photo + video LoRAs, reels). This page documents v1.

This folder makes an **original, clearly-labeled AI influencer** whose face stays the same in every photo.
Everything here is open-source and allowed for commercial use (Z-Image Turbo, Qwen-Image-Edit, Apache 2.0).

How it works, in one line:
**design a face → make ~48 photos of that same face → train a LoRA (a small "face memory" file) → generate unlimited posts with it.**

| Where | What is stored |
|---|---|
| **GitHub** (this folder) | the code: `inf.py`, `setup.sh`, `train.yaml`, this guide |
| **Hugging Face** `yuvraj1205/mira-lora` (private) | the trained LoRA file, the training photos + captions, the design photos |

You can destroy the GPU at any time — nothing important lives only on it.

---

## Part A — Rent the GPU (5 min)

1. Go to **vast.ai** → *Templates* → pick **ComfyUI**.
2. Choose a GPU with **48 GB** VRAM (RTX A6000 / L40S / A100). 24 GB works too (see Part E, tip 1).
3. Disk: **150 GB**. Click **Rent**.
4. One-time only: in Vast.ai *Account → Environment variables* add
   `HF_TOKEN` = your Hugging Face **write** token. (Never paste the token into code or chat.)
5. When the instance is running, click **Open** → **Jupyter** → **New → Terminal**.

## Part B — Use the finished character (no training needed)

Copy-paste into the terminal, one block at a time:

```bash
cd /workspace && git clone https://github.com/YuvSingh02/ai-influencer-studio.git
mkdir -p /workspace/influencer && cp ai-influencer-studio/*.py ai-influencer-studio/*.sh ai-influencer-studio/*.yaml /workspace/influencer/
bash /workspace/influencer/setup.sh yuvraj1205/mira-lora   # ~10-15 min: models + the Mira LoRA (private: owner only)
```

Generate 4 photos of Mira (they appear in `/workspace/influencer/posts/`):

```bash
cd /workspace/influencer
/venv/main/bin/python inf.py gen "full-body photo walking in Tokyo at night wearing a red puffer jacket, neon lights" 4
```

Download: in Jupyter's file browser open `workspace/influencer/posts`, tick the files → **Download**.

Better prompts → see **GENERATING.md**.

### Make a week of Instagram posts (5 carousels × 6 slides)

```bash
/venv/main/bin/python week1.py        # → /workspace/influencer/week1/<1_Intro..., 2_..., ...>/01.jpg..06.jpg + caption.txt
```
Edit the `POSTS` list in `week1.py` for new weeks: each slide is `("mira", ...)` (her), `("scene", ...)` (detail/place)
or `("art", ...)` (AI artwork). Each `caption.txt` has the caption, hashtags and US posting time.

## Part C — Train a NEW character from zero (~2.5 h, about $1.50 on an A6000)

```bash
cd /workspace && git clone https://github.com/YuvSingh02/ai-influencer-studio.git
mkdir -p /workspace/influencer && cp ai-influencer-studio/*.py ai-influencer-studio/*.sh ai-influencer-studio/*.yaml /workspace/influencer/
bash /workspace/influencer/setup.sh --train   # models + AI-Toolkit trainer (~20 min, needs no HF account)
cd /workspace/influencer
```

1. **Describe your characters.** Open `inf.py`, edit the `CHARS = {...}` block (one letter per character:
   age 21+, skin, eyes, hair, 1–2 signature features like freckles or a nose ring). Also put the signature
   features of your chosen letter in `SIGN = {...}`.
   *Own trigger word?* Replace `zmira` everywhere (the `select` command, `train.yaml`, `TRIGGER` in `inf.py`).
2. **Make design photos:** `/venv/main/bin/python inf.py design`
   → look at `sheets/design.jpg` (open it in Jupyter). Pick one photo label, e.g. `G1`.
3. **Make 48 training photos of that face (~15 min):**
   `/venv/main/bin/python inf.py dataset G1`
   → look at `sheets/raw_1.jpg`, `raw_2.jpg`, `raw_3.jpg`. Write down the numbers of photos whose face
   does NOT match, or that look too young / weird.
4. **Pick the good ones + write captions** (list the numbers you keep, 30–40 is ideal):
   `/venv/main/bin/python inf.py select zmira 0,1,2,3,6,7,8`  ← your numbers
   (`zmira` is the trigger word — a made-up word the LoRA links to her face.)
5. **Free the GPU from ComfyUI, then train:**
   ```bash
   curl -s -X POST http://127.0.0.1:18188/free -H 'Content-Type: application/json' -d '{"unload_models":true,"free_memory":true}'
   cd /workspace/ai-toolkit && . /workspace/aitk_venv/bin/activate
   nohup python run.py /workspace/influencer/train.yaml > /workspace/influencer/train.log 2>&1 &
   tail -f /workspace/influencer/train.log      # Ctrl+C just stops watching, training continues
   ```
   It saves a checkpoint every 250 steps in `/workspace/influencer/train_out/mira_zimage_lora/`.
6. **Test checkpoints** (copy 2–3 into ComfyUI, compare side by side):
   ```bash
   cp /workspace/influencer/train_out/mira_zimage_lora/mira_zimage_lora_000002000.safetensors /workspace/ComfyUI/models/loras/
   cp /workspace/influencer/train_out/mira_zimage_lora/mira_zimage_lora.safetensors /workspace/ComfyUI/models/loras/
   cd /workspace/influencer
   /venv/main/bin/python inf.py test zmira mira_zimage_lora_000002000.safetensors,mira_zimage_lora.safetensors
   ```
   Open `sheets/test.jpg`. Pick the row where the face matches best **and** the clothes/places still follow the prompt.
7. **Save to Hugging Face (private):**
   `/venv/main/bin/python inf.py upload yuvraj1205/mira-lora /workspace/ComfyUI/models/loras/<best file>.safetensors`
8. Destroy the instance on Vast.ai.

## Part D — Problems we hit (and the fix)

| Problem | Fix |
|---|---|
| `No module named 'torchaudio'` when training | `pip install torchaudio --index-url https://download.pytorch.org/whl/cu128` (already in `setup.sh --train`) |
| `CUDA out of memory` while "Caching text embeddings" | keep `cache_text_embeddings: false` in `train.yaml` |
| Out of memory at start of training | ComfyUI was still holding models → run the `curl .../free` line first |
| Generated photos lost the freckles / nose ring | name the signature features in `SIGN = {...}` in `inf.py` |
| Image model made unclothed images when the prompt described the body | never describe body parts; always name the outfit (`PHOTO` adds "fully clothed") |
| Faces all look the same / generic | give each character 1–2 unusual features (freckles, scar, nose ring, rare eye color) |

## Part E — Tips

1. **24 GB GPU:** in `train.yaml` set `quantize: true`, `quantize_te: true`, `low_vram: true`.
2. Hair colour can change in posts ("with pastel pink hair") — the face stays because of the LoRA.
3. Always label the account as an AI creator (Instagram "AI info" label + bio), as Lil Miquela and Aitana do.
