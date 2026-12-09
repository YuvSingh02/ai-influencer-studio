# Mira v2 — plan (research done Dec 8, 2026)

Goals: **same face + same body in every photo**, **real phone-photo look** (not studio portraits), a **mid-size curvy figure (~25% body fat)**, and the ability to **copy a reference post's pose**.

## What went wrong in v1
| Problem | Cause |
|---|---|
| Face drifts, esp. full-body | Training photos were *edits* of one image → small face drift got learned. Too few full-body photos where the face is still readable. |
| Black turtleneck everywhere | Outfit imbalance in the dataset (many dark tops). |
| "AI / studio" look | Prompts said "full-frame camera, 50mm, shallow depth of field" → polished portraits. Real phone photos are wide (24–26 mm), everything sharp, flat light, clutter, slight noise. |
| Body slimmer than wanted | Body type was never shown consistently in the training photos. |

## v2 dataset (use the v1 LoRA to make it, as you suggested)
1. Generate **~200 candidates** with LoRA v1 (strength 0.9) + a realism LoRA, in phone-photo style.
2. **Auto-score every face** against her reference photos (face-similarity model) and keep only the closest ones, then a quick human check. Target **35–40 photos**.
3. Mix, following the RunComfy Z-Image dataset guide: **~40 % close-up / ~35 % half-body / ~25 % full-body**, with front, ¾ and profile views and different expressions. Full-body only when the face is still clear.
4. **Body (owner spec): full bust (34D), proportionate curvy hourglass, mid-size, ~25 % body fat. Clearly a woman in her mid-20s (mature face styling).** Body: mid-size, soft curvy build (~25 % body fat) in every half/full-body photo, so the LoRA learns it. Prompt it through fit and clothing ("mid-size curvy build, fitted high-waisted jeans"), always with a full outfit named. (Lesson from v1: describing body parts without an outfit made the model drop clothes.)
5. **Outfit variety:** no repeated top; light, dark and colours balanced; swimwear and gym wear included.
6. **Captions:** trigger + only what is *visible and changeable* (shot type, pose, outfit, place, light, "phone photo"). Do **not** caption face, freckles, bangs or body; those should stick to the trigger.
7. Keep 4 photos out of training to judge likeness fairly.

## v2 training
Same proven config (AI-Toolkit, Z-Image Turbo + adapter v2, rank 32, lr 1e-4, 3000 steps, save every 250, `cache_text_embeddings: false`), 1024 px, no flipping. Compare v1 vs v2 on the same seeds, then pick the checkpoint.

## Real phone-photo look (generation)
- **Realism LoRA:** *Realstagram ZIMG* (Apache 2.0, HF `diobrando0/realstagram-zimg`), stacked at **0.2–0.6** on top of Mira's LoRA. Its author designed it for character LoRAs; higher strength can override the face.
- **Prompt language:** "candid iPhone photo, 24 mm wide main camera, handheld, slight motion blur / noise, flat natural or harsh flash light, lived-in background with some clutter, imperfect framing, natural skin texture, no retouching". Avoid "studio, 85 mm, bokeh, cinematic, perfect".
- **Shot types like Miquela / Aitana:** mirror selfies, front-camera selfies, a friend's candid shot (laughing, mid-walk), back view looking over the shoulder, flash at night, car/elevator/bathroom selfies, gym mirror, plus non-person slides (coffee, outfit flat lay, place, art).
- Their teams plan a whole "week of her life" with places and story; posts are a story, not only portraits.

## Copy a reference post's pose
- **Z-Image-Turbo Fun ControlNet Union 2.1** (Apache 2.0, alibaba-pai), which supports Pose, Depth and Canny and runs in ComfyUI.
- Workflow: you paste an Instagram post link (or a screenshot) → I open it → extract the pose skeleton → generate Mira in that pose with her LoRA + realism LoRA → your outfit/place changes.
- References are used for **pose/composition only**, never to copy another person's face or the photo itself.

## Next session order (≈3.5 h on a 48 GB GPU, ≈$2)
1. setup (15 min) → 2. 200 candidates + face scoring (30 min) → 3. pick 40 + train v2 (2.5 h; I check in hourly) → 4. test v1 vs v2 → 5. remake Week 1 in phone style → 6. reference-pose tool.

Sources: RunComfy *Z-Image Character LoRA Dataset Guide*; Civitai *Realstagram ZIMG*; alibaba-pai *Z-Image-Turbo-Fun-Controlnet-Union-2.1*; Comfy docs (Z-Image Turbo ControlNet workflow).

## End goal: photos AND reels (one pipeline, tested end to end)
1. **Photo model** (Z-Image Turbo LoRA v2): every post photo, and the first frame of every reel clip.
2. **Video model** (Wan 2.2 LoRA, same 40-photo dataset): keeps her face while she moves.
3. **Reel = photo → video:** make the start photo with (1), animate 5 s clips with Wan 2.2 image-to-video + (2), join 3–4 clips into a 15–20 s reel, add music (very low) / voice.
4. **Talking reels:** her photo + a voice → lip-synced talking clip (InfiniteTalk), same face.
5. **Acceptance test before calling it done:** 1 full carousel + 1 motion reel + 1 talking clip, face checked frame by frame.
