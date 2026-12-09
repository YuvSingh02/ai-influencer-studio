# Roadmap

Add-on document: earlier plans (`PLAN_v2.md`, `docs/RESEARCH_v3.md`) stay as they are.

| Version | Goal | Status |
|---|---|---|
| v1 | First consistent character (design → dataset → LoRA) | ✅ done (Dec 8, 2026) |
| v2 | Phone-photo realism, photo + video LoRAs, first reel | ✅ done (Dec 9, 2026) |
| **v3** | **Emotions + full consistency**: 12 agency digitals + 36 life shots (50 % full body), captions name the emotion so every photo/video can show a chosen feeling; face-detail pass; continuous reels; owner's reference posts (batch 1) | 🔜 next GPU session (code on branch `feat/v3-pipeline`) |
| **v4** | **Client products on Mira**: exact dress / swimwear / jewellery / skincare placement, GRWM product reels, label accuracy | 📋 planned (first tool already drafted in `v3/mira3.py product`) |
| v5 | Automation: order form → shoot → QC → delivery folder | idea |

## v3: done when
- Same face and body in every shot (face score + owner check), at close, half and full body.
- At least 8 emotions render on request (laughing, soft smile, big smile, serious, playful, surprised, dreamy, shy).
- Batch-1 reference posts (4 carousels) + 1 continuous GRWM reel approved by the owner.

## v4: product accuracy work
| Category | Method | Difficulty |
|---|---|---|
| Dresses, tops | Qwen-Image-Edit 2509: Mira photo + garment photo → try-on, then face-detail pass | easy |
| Swimwear | same as dresses | easy |
| Bags, bottles, skincare | edit model puts the item in her hand; paste the client's real label (`label` tool) | medium |
| Jewellery | edit + close-up check; if details drift, train a small product LoRA per piece | hard |
| Product reels (GRWM) | start frame from the edit step, short steady motions, last-frame chaining | medium |
v4 is done when 3 portfolio shoots (dress, swimwear, skincare) pass a side-by-side check against the real product photos.
