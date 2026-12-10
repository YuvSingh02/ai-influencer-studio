---
license: apache-2.0
base_model: Tongyi-MAI/Z-Image-Turbo
tags: [lora, z-image, wan2.2, character, ai-influencer]
---
# Mira: character LoRAs for Z-Image Turbo and Wan 2.2 (private)

Original AI character (fashion and travel creator), always labelled as AI. Trigger word: **`zmira`**.
Code, setup and beginner copy-paste guides: **https://github.com/YuvSingh02/ai-influencer-studio**

## Which file do I use?
| Version | File | Use for | Strength | Status |
|---|---|---|---|---|
| v1 | `mira.safetensors` | first studio-style LoRA | 0.8 | kept for reference |
| v2 | `v2/mira_v2.safetensors` | phone-photo realism, **best face match to Mira today** | 0.9 (+ realism 0.6) | ✅ identity reference |
| v2 video | `v2/mira_wan_high.safetensors` + `v2/mira_wan_low.safetensors` | Wan 2.2 I2V reels | 1.0 | ✅ |
| v3 | `v3/mira_v3.safetensors` (step 3400) | emotions, full body, follows outfit prompts | 0.65 (+ realism 0.4) + face pass | ⚠ face drifted from v1/v2 (see audit) |

## Face identity audit (Dec 10, 2026)
SFace cosine vs Mira's original reference faces (≥ 0.363 = same person, ≥ 0.50 strong):

| Set | Mean | Same person |
|---|---|---|
| v1 training set | 0.56 | 100 % |
| v2 training set | 0.49 | 100 % |
| v3 training set | 0.33 | 24 % |
| v3 carousels / v4 catalog / reel | 0.20–0.32 | 0–5 % |

The v3 dataset was generated with the v2 LoRA at 0.85 plus emotion and full-body prompts; the face drifted there and v3 learned the drifted face.
Details and the fix: `v3/audit/` and https://github.com/YuvSingh02/ai-influencer-studio/blob/main/docs/AUDIT_face_identity.md

## Layout
| Folder | Contents |
|---|---|
| root | v1: `mira.safetensors`, `dataset/` (36 photos + captions), `design/` (original design, G1 = chosen face), `raw/`, `samples/`, `sheets/`, `train.yaml`, `inf.py`, `GENERATING.md`, `checkpoints/` |
| `v2/` | photo + video LoRAs, `dataset_v2/` (40), checkpoints, candidates, scores, clips, reels, sheets, training configs, `mira2.py`, `setup_v2.sh` |
| `v3/` | `mira_v3.safetensors`, `checkpoints/` (1500–3000), `dataset_v3/` (48), `dataset_v3b/` (67 = 48 + 19 outfit top-up), `scores.json`, `samples/`, `train_photo_v3.yaml`, `train_photo_v3b.yaml`, `audit/` |

## Download one file
```bash
python -c "from huggingface_hub import hf_hub_download as d; import os; print(d('yuvraj1205/mira-lora','v2/mira_v2.safetensors',token=os.environ['HF_TOKEN']))"
```

## Rules
Original character, clothed and non-explicit only, always labelled as AI. Client/brand photos and brand-shoot outputs are **not** stored here.
