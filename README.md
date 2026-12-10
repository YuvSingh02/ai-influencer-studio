# AI Influencer Studio

Open-source tools to build a **consistent AI character** (same face and body in every photo and video) and to make **AI short films**.
Everything runs on a rented GPU (Vast.ai, ComfyUI template). All models are free for commercial use (Apache 2.0).

> Want faceless **YouTube documentaries** (like "How Nokia Lost Everything")? Use **[ai-video-studio](https://github.com/YuvSingh02/ai-video-studio)** instead.

| What you want | Where | GPU |
|---|---|---|
| Phone-style photos + reels of the character (**start here**) | [`v2/`](v2/README.md) | train 48 GB, use 24–48 GB |
| How to get the best photos (prompts, settings) | [`GENERATING.md`](GENERATING.md) | |
| Original v1 pipeline (design → dataset → LoRA) | [`V1_GUIDE.md`](V1_GUIDE.md) | 48 GB |
| A week of Instagram carousel posts | [`week1.py`](week1.py) | 24–48 GB |
| 1-minute AI short film with consistent characters | [`short-film/`](short-film/AI_Short_Film_Pipeline.ipynb) | 48 GB |
| Why v2, what changed, research notes | [`PLAN_v2.md`](PLAN_v2.md) | |
| Roadmap (v3 emotions → v4 client products) | [`docs/ROADMAP.md`](docs/ROADMAP.md) | |
| Business plan: Mira as a virtual model for brands | [`docs/BUSINESS_PLAN.md`](docs/BUSINESS_PLAN.md) | |
| v3 research (realism, emotions, reference posts, continuous reels) | [`docs/RESEARCH_v3.md`](docs/RESEARCH_v3.md) | |
| v4 plan: Mira as a virtual model for brands (paid shoots) | [`docs/PLAN_v4_brand_modelling.md`](docs/PLAN_v4_brand_modelling.md) | |
| v4 research: try-on models and licenses | [`docs/RESEARCH_v4.md`](docs/RESEARCH_v4.md) | |
| **v3 guide** (emotions, carousels, reels) | [`v3/README.md`](v3/README.md) | 48 GB |
| **v4 guide** (client products, catalog) | [`v4/README.md`](v4/README.md) | 48 GB |
| Face identity audit (Dec 10) | [`docs/AUDIT_face_identity.md`](docs/AUDIT_face_identity.md) | |

## Roadmap
| Version | Status | Purpose |
|---|---|---|
| v1 | ✅ done | first character LoRA |
| v2 | ✅ done | phone-photo realism, photo + video LoRAs |
| v3 | ⚠ trained (step 3400), face drifted, fix in progress | emotions, 50 % full body, face-detail, reference posts, continuous reels (Mira's Instagram) |
| v4 | 🔨 working: try-on, product in hand, pitch catalog | brand shoots: dress try-on, product in hand, product reels (paid work) |

## Files
```
├── v2/                    # current pipeline: mira2.py, setup_v2.sh, train configs
├── inf.py                 # v1 pipeline + shared helpers (v2 imports it, keep it next to v2/)
├── setup.sh, train.yaml   # v1 setup and LoRA config
├── week1.py               # 5 carousel posts with captions + US posting times
├── GENERATING.md          # best settings and prompt recipe
├── short-film/            # AI short film notebook + "Last Light" example
└── assets/                # previews
```

## Where the trained models live
Hugging Face (private): `yuvraj1205/mira-lora`: v1 LoRA at the root, v2 photo + video LoRAs in `v2/`, v3 LoRA, checkpoints, datasets and audit in `v3/`.

## Rules we follow
- The character is original and always labeled as AI (Instagram "AI info" label).
- Clothed, non-explicit content only.
- Reference posts are used for pose and composition only, never to copy a real person.

License: code MIT ([LICENSE](LICENSE)), media CC BY-SA ([MEDIA_LICENSE.md](MEDIA_LICENSE.md)).
