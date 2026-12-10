# Mira v4: brand shoots (a client's real product on Mira)

Status (Dec 10, 2026): **working, first pitch catalog made** (5 garments + 1 skincare serum from small US brands, as private spec samples).
v4 = the v3 character LoRA + three product tools. It does everything v3 does (it imports `mira3`).

| Tool | Use it for | How it works |
|---|---|---|
| `wear` | clothing, swimwear (exact garment) | Mira base photo in a similar garment → **FASHN VTON v1.5** try-on → upscale + low-denoise refine with the Mira LoRA → face pass |
| `product` | product in hand (bottle, tube, jar) | **Qwen-Image-Edit 2511** (falls back to 2509): Mira photo + product photo → she holds it |
| `label_auto` | fix garbled label text | pastes the real product (exact label) over the generated one, matches brightness, keeps her fingers in front |
| `label` | manual label fix | paste the product photo into a box you give |
| `build_catalog.py` | pitch PDF | cover, one page per product (with the brand's photo), packages page |

All models are licensed for commercial use: FASHN VTON v1.5 (Apache-2.0), Qwen-Image-Edit 2511/2509 (Apache-2.0), Z-Image Turbo (Apache-2.0).
Not used on purpose: IDM-VTON and CatVTON (non-commercial licenses). See [`../docs/RESEARCH_v4.md`](../docs/RESEARCH_v4.md).

## White-studio catalog with accuracy gates (Dec 10, 2026) - use this for brand shoots
`python mira4.py studio <tops|bottoms|one-pieces|dress> brands/item.jpg "<short description>" "front,three-quarter,back"`
- Plain white seamless background, e-commerce lighting, front / three-quarter / side / back views.
- Identity: v2 recipe (best face match) + face gate (>= 0.45 vs approved Mira).
- **Garment gate:** colour palette Delta E <= 10 and pattern (edge density at the same garment scale) ratio 0.6-1.8, measured on clothing pixels only (person minus her own skin colour minus head; tops = upper body, bottoms = lower body). Calibrated on the Andie swimsuit: same product 2.6-6.1, other products 25.7-34.5.
- Body: automatic silhouette check was unreliable and is off; body = identity recipe + visual check of `sheets/studio_<item>.jpg`.
- Up to 3 takes per view; the gate report is `posts_v4/studio_<item>/qc_studio.json`.

## Copy-paste: brand-new GPU, from zero (Vast.ai ComfyUI template, 48 GB, HF_TOKEN set in the Vast account env)
```bash
cd /workspace && git clone https://github.com/YuvSingh02/ai-influencer-studio.git
mkdir -p /workspace/influencer && cp ai-influencer-studio/*.py ai-influencer-studio/v2/* ai-influencer-studio/v3/* ai-influencer-studio/v4/* /workspace/influencer/
bash /workspace/influencer/setup_v2.sh          # Z-Image, realism LoRA, face models, Mira LoRAs (v1, v2, video) from Hugging Face
bash /workspace/ai-influencer-studio/v3/setup_v3.sh   # + Qwen edit model
bash /workspace/ai-influencer-studio/v4/setup_v4.sh   # + Qwen 2511, FASHN try-on, BiRefNet, identity gate (base/ photos, settings)
cd /workspace/influencer && mkdir -p brands     # put the client's product photos here
/venv/main/bin/python mira4.py studio one-pieces brands/swim.jpg "a burgundy ribbed one-piece swimsuit" "front,three-quarter,back"
```
What gets downloaded (about 100 GB, 20-30 min): public models from their official repos (not copied into our repo), and only Mira's own files (LoRAs, approved photos) from the private Hugging Face repo.

## Copy-paste: setup (after v3 setup)
```bash
bash /workspace/influencer/setup_v4.sh       # FASHN VTON v1.5 in its own venv + weights; Qwen-Image-Edit 2511 + 4-step Lightning
cp /workspace/ai-influencer-studio/v4/* /workspace/influencer/
```

## Copy-paste: a shoot
```bash
cd /workspace/influencer; mkdir -p brands     # put client photos here (white background or on-model)
# garment: category tops | bottoms | one-pieces | dress, then scene, short description, takes, emotion
/venv/main/bin/python mira4.py wear one-pieces brands/swim.jpg "on a sunny beach by the water, bright afternoon sun" "a burgundy ribbed one-piece swimsuit" 3 laughing
# product in hand, then fix the label
/venv/main/bin/python mira4.py product product brands/serum.png "close-up front-camera selfie in a bright bathroom, soft morning light"
/venv/main/bin/python mira4.py label_auto posts_v3/product_product_serum/take1.png brands/serum.png posts_v3/product_product_serum/label1.png
# catalog PDF from your picks (see the docstring for picks.json)
/venv/main/bin/python build_catalog.py picks.json deliver/catalog.pdf
```
Outputs: `posts_v4/wear_<name>/takeN.png` (+ a review sheet in `sheets/`), `posts_v3/product_*/`.
Takes use different poses (`WEAR_SHOTS`): standing, walking, hand in hair, leaning on a wall, laughing.

## Measured (RTX 6000 Ada)
- One `wear` take ≈ 1.5–3 min (base photo, FASHN 50 steps, refine, face pass). One `product` take ≈ 1 min.
- Garment colour, cut and print kept in all 20 test takes. FASHN output is 576×864 before the refine pass.
- Known limits: long dresses can come out shorter than the real one; label text from the edit model is garbled (use `label_auto`).

## Rules
- Client and brand photos and all outputs stay private: Hugging Face private repo or the owner's PC, **never this public repo**.
- Spec samples made from a brand's public photos go only to that brand, marked "not affiliated, AI-generated".
- Sponsored posts use Instagram's Paid partnership label; every image is labelled as AI.
- Jewellery is out of scope.
