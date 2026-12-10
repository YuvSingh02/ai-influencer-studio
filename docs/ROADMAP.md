# Roadmap

Each version adds on top of the previous one; nothing is removed.

| Version | Goal | Status |
|---|---|---|
| v1 | First consistent character (Mira) with a Z-Image LoRA | ✅ done (Dec 8, 2026) |
| v2 | Phone-photo realism, scored dataset, photo + Wan 2.2 video LoRAs, first reel | ✅ done (Dec 9, 2026) |
| **v3** | **Emotions + 100 % consistent face and body**: 12 agency digitals + 36 life shots (50 % full body), 11 labeled emotions, face-detail pass, continuous reels, posts from reference links | 🔨 code on branch `feat/v3-pipeline`, training next GPU session |
| **v4** | **Client products on Mira**: dress / swimwear / top try-on, product in hand (skincare, bags), product GRWM reels, exact-label patch | 🔨 first tool written (`mira3.py product`), tested after v3 |
| v5 | Portfolio + first paying clients (see [BUSINESS_PLAN.md](BUSINESS_PLAN.md)) | planned |

## v3 acceptance test (must pass before v4)
- Same face in 20/20 test images across close, half and full body.
- Each of the 11 emotions renders when asked.
- 4 reference-post carousels + 1 continuous GRWM reel approved by the owner.

## v4 acceptance test
- 3 garments (dress, swimsuit, top) and 2 products (skincare, bag): color, pattern, cut and label match the client photo.
- 1 product reel with the product steady and readable.
- Jewellery is **out of scope** for now (small details distort; low value for the effort).
