# Mira v3: emotions, full-body phone photos, reference-post carousels, continuous reels

Status (Dec 10, 2026): **trained to step 3400 and used for 4 carousels + 1 reel.**
Known issue: **the face drifted away from v1/v2 Mira** (measured, see [Face identity audit](#face-identity-audit)). Fix in progress (v3.1).

| | |
|---|---|
| Trigger word | `zmira` |
| Base model | Z-Image Turbo (bf16, 8 steps, cfg 1) + Realstagram realism LoRA |
| Hugging Face (private) | `yuvraj1205/mira-lora/v3/` |
| Final LoRA | `v3/mira_v3.safetensors` (= step 3400) |
| Checkpoints | `v3/checkpoints/` (1500, 2000, 2500, 3000) |
| Datasets | `v3/dataset_v3/` (48 photos) and `v3/dataset_v3b/` (48 + 19 everyday-outfit photos = 67, used from step 3000) |
| Configs | `train_photo_v3.yaml` (steps 0-3000), `train_photo_v3b.yaml` (resume 3000 → 3400) |
| GPU used | RTX 6000 Ada 48 GB, ≈ 6 s/step, ≈ 6.5 h total |

## What v3 adds over v2
- **11 emotions** in the captions (laughing, shy, playful, dreamy, serious, surprised, …) so you can ask for an expression.
- **Full-length shots** (head to feet) and a mix of close / half / full body (10 / 14 / 24 in the first 48).
- **Agency "digitals"** (plain front/side/back shots) so the LoRA learns face and body, not the outfit.
- **Training upgrades**: differential output preservation (keeps the base model's realism), EMA, 1024–1280 buckets.
- **Outfit top-up** (step 3000 → 3400): 19 photos in covered everyday clothes (coats, sweaters, hoodies, jeans), because at step 2500 the LoRA ignored clothing prompts.
- **Face pass** (`face_detail`): crops the face, redraws it at 1024 px, blends it back.

## Tested settings (use these)
| Use | LoRA strength | Realism | Face pass |
|---|---|---|---|
| Carousel / life photo | **0.65** | 0.4 | v3 at 1.0 |
| Reel start frame | 0.65 | 0.4 | v3 at 1.0 |
Body prompt: *"with a natural slim figure and a small natural bust, an ordinary real girl"*. At strength 1.0 the bust is exaggerated and outfits are ignored.

## Copy-paste: run v3 on a new GPU (Vast.ai ComfyUI template)
```bash
cd /workspace && git clone https://github.com/YuvSingh02/ai-influencer-studio.git
mkdir -p /workspace/influencer && cp ai-influencer-studio/*.py ai-influencer-studio/v2/* ai-influencer-studio/v3/* /workspace/influencer/
bash /workspace/influencer/setup_v3.sh            # v2 stack + Qwen edit model (HF_TOKEN must be set in the Vast env)
cd /workspace/influencer
# get the v3 LoRA from Hugging Face
/venv/main/bin/python -c "from huggingface_hub import hf_hub_download as d; import os, shutil; shutil.copy(d('yuvraj1205/mira-lora','v3/mira_v3.safetensors',token=os.environ['HF_TOKEN']),'/workspace/ComfyUI/models/loras/mira_v3.safetensors')"
```

## Copy-paste: make content
```bash
/venv/main/bin/python mira3.py post refs_batch1.json post1     # one carousel from a reference-post shot list -> posts_v3/post1/
/venv/main/bin/python mira3.py reel refs_batch1.json reel5     # continuous reel (each clip starts on the last frame) -> reels_v3/reel5.mp4
```
Shot lists live in `refs_batch1.json` (pose, emotion, outfit, place, light per slide). Reference posts are used for pose and composition only.

## Copy-paste: rebuild and retrain v3
```bash
/venv/main/bin/python mira3.py candidates           # 12 digitals x 5 takes + 160 life shots (v2 LoRA)
/venv/main/bin/python mira3.py score                # face score vs refs/ -> sheets/v3_digital_*.jpg, v3_life_*.jpg
/venv/main/bin/python mira3.py select "l041,l048"   # your rejects; writes dataset_v3/ with captions
curl -s -X POST http://127.0.0.1:18188/free -H 'Content-Type: application/json' -d '{"unload_models":true,"free_memory":true}'
cd /workspace/ai-toolkit && . /workspace/aitk_venv/bin/activate
python run.py /workspace/influencer/train_photo_v3.yaml       # 3000 steps
```

## Face identity audit
`face_audit.py` scores every output against Mira's original reference faces (SFace cosine; ≥ 0.363 = same person, ≥ 0.50 strong).
Results, Dec 10 2026: [`../docs/AUDIT_face_identity.md`](../docs/AUDIT_face_identity.md).
```bash
/venv/main/bin/python face_audit.py      # writes face_audit.json / .csv and sheets/face_audit_worst.jpg
```

## v3.1 (in training, Dec 10 2026): identity locked by the quality gate
- **Gate** (`qc.py`): every photo is compared with the 40 approved v2 photos (`base/`). Calibration: each approved photo vs the others scores ≥ 0.467. Training photos must score **≥ 0.47**, posts/brand photos **≥ 0.45**; failures are regenerated (up to 5 tries) or dropped. Every decision goes to `qc_log.jsonl`.
- **Recipe test** (`qc_exp.py`, 8 prompts, score vs approved set): v2 LoRA 1.0 + v2 face pass (denoise 0.5) = 0.472 (best); v2 0.9 = 0.432; old v3 recipe = 0.425; v3 0.65 = 0.420. Delivered v3 carousels = 0.36.
- **Dataset** (`build_v31.py`): 40 approved v2 photos + 27 new gated photos (48 made, 39 passed the gate, 12 rejected by eye for exaggerated bust / low necklines) = 67.
- **Training**: `train_photo_v31.yaml` (as v3, differential output preservation lowered to 0.5 so identity wins).
- **Checkpoint gate** (`ckpt_gate.py <step>`): 8 fixed prompts per checkpoint; a checkpoint is used only if it beats the current setup.
```bash
/venv/main/bin/python build_v31.py make 48 && /venv/main/bin/python build_v31.py reject "n01,n04" && /venv/main/bin/python build_v31.py assemble
cd /workspace/ai-toolkit && . /workspace/aitk_venv/bin/activate && python run.py /workspace/influencer/train_photo_v31.yaml
/venv/main/bin/python ckpt_gate.py 1500     # score a checkpoint
```

## Decisions (Dec 10, 2026)
- **Goals right now:** photo quality, phone-camera realism, face + body consistency, expression quality. Video paused until photos are right.
- **Backgrounds stay AI-generated.** Real-location compositing (`scenes.py`) is shelved: backgrounds were sharp and real, faces passed the gate (0.45-0.49), but she looked pasted in. Kept for later research.
- **v3.1 decision rule (no retraining loop):** at step 2000 the checkpoint gate decides. v3.1 is used only if its mean is >= 0.47 with >= 6/8 photos >= 0.47 (= the v2 recipe). Otherwise content uses the **v2 recipe + gate** (`v31_settings.json`, mean 0.472) and v3.1 is dropped. No further retraining before content starts.
- Checkpoint scores: step 1000 = 0.425, 1500 = 0.415, **2000 = 0.457 (3/8 >= 0.47) -> below the rule, v3.1 not used.** Training stopped at 2050 to save GPU time.
- **Decision: content uses the v2 recipe + gate** (`v31_settings.json`: v2 LoRA 1.0 + realism 0.4 + v2 face pass, denoise 0.5; every photo >= 0.45 vs the approved set or regenerated). v3.1 checkpoints 1500/2000 are kept on Hugging Face (`v3/v31/`) for later research: 2000 was still rising.
