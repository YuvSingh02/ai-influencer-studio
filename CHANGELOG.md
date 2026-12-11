# Changelog

All notable changes to this project are documented here.
Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) · Versioning: [SemVer](https://semver.org/).

## [Unreleased]
### Added
- `v3/qc.py`: identity quality gate (calibrated on the 40 approved v2 photos; dataset >= 0.47, content >= 0.45; retry + log).
- `v3/build_v31.py`, `v3/qc_exp.py`, `v3/ckpt_gate.py`, `v3/train_photo_v31.yaml`, `v3/v31_settings.json`: gated v3.1 dataset, recipe test, checkpoint gate. v3.1 reached 0.457 at step 2000 (< 0.47) and is not used; content uses the v2 recipe + gate.
- `v4/mira4.py studio`: white-studio catalog (front / three-quarter / side / back) with face gate and garment gate (colour Delta E <= 10 + pattern ratio, clothing pixels only).
- `v3/scenes.py`: real-location compositing (shelved by owner decision; kept for research).
- `v5/setup_v5.sh`, `v5/bench.py`: Goal 1 benchmark (20 fixed shots; face gate, DINOv2 variety, background sharpness, pose PCK).
  Results Dec 11: A_base face 0.468 / 70% pass; ControlNet pose 0.8 -> 40% pass, pose match 0.07; pose 1.0 -> 30%, 0.08
  (Z-Image ControlNet Union ignores the skeleton). Work continues in github.com/YuvSingh02/ai-influencer-flux.
- `v3/qc.py safety()`: NudeNet gate - images with exposed nudity are deleted and regenerated (Instagram / brand content).
- `v3/README.md`, `v4/README.md`: copy-paste guides. `v3/face_audit.py` + `docs/AUDIT_face_identity.md`: face identity audit (v3 drift found).
- v3 final LoRA (step 3400): 48-image emotion dataset + 19 everyday-outfit images (`dataset_v3b`), natural-body prompt; carousels use body 0.65 + face pass 1.0. Weights on Hugging Face `v3/mira_v3.safetensors`.
- v4 `wear`: exact garment try-on with FASHN VTON v1.5 (Apache-2.0) + refine + face pass; varied poses per take (`WEAR_SHOTS`).
- v4 `label_auto`: pastes the real product (exact label) over the generated one, fingers kept on top.
- v4 uses Qwen-Image-Edit 2511 + 4-step Lightning when installed; frees ComfyUI VRAM before FASHN.
- `v4/build_catalog.py`: private pitch-catalog PDF (cover, one page per brand with spec-sample note, packages).
- `docs/ROADMAP.md` (v1–v5, v3 = emotions, v4 = client products, acceptance tests) and `docs/BUSINESS_PLAN.md` (virtual model for brands).
- `v3/mira3.py`: agency-digitals + life-shot dataset with emotion captions (50% full body), face-detail pass, reference-post carousels, continuous reels via last-frame chaining.
- `v3/train_photo_v3.yaml`.
- Client products on Mira (v4): `v4/mira4.py product dress|product <image> "<scene>" [reel]` (Qwen-Image-Edit 2509 try-on / product in hand, face-detail pass, 3 takes, optional continuous reel) and `label` to paste the exact client label.
- `v3/setup_v3.sh` (adds the edit model).
- `v3/train_photo_v3.yaml` upgrades: differential output preservation, EMA, 1024–1280 buckets.
- `docs/PLAN_v4_brand_modelling.md`: v4 = v3 LoRA + edit model for paid brand shoots (dresses, swimwear, skincare; jewellery skipped), acceptance test, offer, client rules. README roadmap.
- `docs/RESEARCH_v4.md`: try-on model research and licenses (Qwen-Image-Edit 2511, FASHN VTON v1.5).
- `v3/refs_batch1.json`: shot lists for 4 carousels + 1 reel recreated from owner-picked reference posts.
- `docs/RESEARCH_v3.md`: research and plan for v3 (dataset mix, real-photo look, reference posts, continuous reels).

## [2.0.0] - 2026-12-09
### Added
- **v2 pipeline** (`v2/mira2.py`): 200 phone-style candidates from the v1 LoRA + Realstagram realism LoRA, automatic face scoring (OpenCV YuNet + SFace), balanced 40-photo dataset (40/35/25 close/half/full).
- Photo LoRA v2 (Z-Image Turbo, step 2500) and video LoRA (Wan 2.2 14B, high + low noise).
- Image-to-video clips and multi-clip reels (`clip`, `reel`), tested on an RTX A6000.
- `week1.py`: 5 Instagram carousel posts with captions and US posting times.
- Repo split from ai-video-studio; short-film notebook moved here.
### Changed
- Body prompt for generation ("toned slim-waisted figure") to hit the ~25 % body-fat target.

## [1.0.0] - 2026-12-08
### Added
- v1 pipeline (`inf.py`): character design, Qwen-Image-Edit dataset, Z-Image Turbo LoRA (AI-Toolkit), checkpoint testing, Hugging Face upload, `gen`.
- Beginner guide (`V1_GUIDE.md`) and generation guide (`GENERATING.md`).

[Unreleased]: https://github.com/YuvSingh02/ai-influencer-studio/compare/v2.0.0...HEAD
[2.0.0]: https://github.com/YuvSingh02/ai-influencer-studio/releases/tag/v2.0.0
