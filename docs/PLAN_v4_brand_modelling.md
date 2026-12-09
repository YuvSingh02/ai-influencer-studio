# v4 plan: Mira as a virtual model for brands (Dec 10, 2026)

**Goal: make money fastest.** Small fashion, swimwear and skincare brands (Shopify, Etsy) pay for product photos and reels.
Mira wears or holds their **real products**. No followers needed; her Instagram becomes the portfolio.

## Versions (each builds on the previous; nothing is removed)
| Version | What it is | Used for |
|---|---|---|
| v1 | first character LoRA | history |
| v2 | phone-photo realism, photo + video LoRAs | current content |
| **v3** | **emotion-controllable**, 50 % full-body dataset, face-detail pass, reference-post carousels, continuous reels | **Mira's own Instagram** |
| **v4** | v3 LoRA **+ edit model** (Qwen-Image-Edit 2509): dress try-on, product in hand, product reels, exact-label patch | **paid brand shoots** |

v4 can do everything v3 does (it uses the v3 LoRA). One repo; `v3/` and `v4/` folders.

## What is easy and what we skip
| Category | Status |
|---|---|
| Dresses, tops, co-ords | ✅ focus |
| Swimwear | ✅ focus |
| Skincare / sunscreen / bottles | ✅ focus (real label pasted back if text is garbled) |
| Bags, shoes | ⚠️ later |
| Jewellery | ❌ skip for now (small details distort) |

Character consistency (v3) ≠ product accuracy. Product accuracy (color, pattern, cut, label) is the edit model's job and is tested separately in v4.

## v4 acceptance test (before selling)
1. 3 dresses with different patterns (solid, floral, stripes): color, pattern, neckline, length match the client photo.
2. 1 swimsuit.
3. 1 skincare bottle: shape, cap, label readable (patched if needed).
4. 1 GRWM-style product reel, one continuous shot, product steady.
5. Mira's face passes the face-score check in every frame/photo.

## Offer (draft)
- **Per shoot:** 5 photos + 1 reel, delivered in 48 h, **$100–300**.
- **Monthly:** 4 shoots, discounted.
- Cost per shoot: a few dollars of GPU time.

## Client rules
- Ask for a clean product photo: plain background, front view, label readable.
- The product must match the real item (no misleading changes).
- Mira is labeled as AI where platforms require it; sponsored posts use Instagram's "Paid partnership" label.
- Short contract: usage rights, number of revisions, payment terms.
- **Client photos and outputs never go to public GitHub**, only private Hugging Face / owner PC.

## Order of work
1. Train **v3** (emotions) → Mira's Instagram posts + GRWM reel.
2. Build and test **v4** with our own sample products → **portfolio** (3 shoots).
3. Outreach to small brands (offer page + email drafts) → first paid shoot.
