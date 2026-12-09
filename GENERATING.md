# How to get the best photos of Mira

## The fast way

```bash
cd /workspace/influencer
/venv/main/bin/python inf.py gen "<your scene>" 4
```

Photos land in `/workspace/influencer/posts/`. Make 4, keep the best 1.

## Settings that worked best (tested)

| Setting | Value | Why |
|---|---|---|
| Model | Z-Image Turbo bf16 | fast (≈8 s/photo on A6000), Apache 2.0 = OK for money-making |
| LoRA | `mira.safetensors` (= training step **2750** of 3000) | step 3000 started forcing a black turtleneck into every outfit (over-trained); 2000 had weaker freckles |
| LoRA strength | **0.8** (default in `inf.py`). Use 0.9–1.0 for close-ups if the face drifts | at 1.0 a black turtleneck sneaks into outfits |
| Steps / CFG | 8 steps, CFG 1.0, sampler `res_multistep`, scheduler `simple`, shift 3 | Turbo model is made for this |
| Size | 896×1344 (Instagram 2:3 portrait) or 1024×1280 (4:5 feed) | |
| Trigger word | `zmira` — always first in the prompt | it switches on her face |

## Prompt recipe

```
zmira, a woman, <shot type>, <what she wears>, <where>, <light>, <mood/action>
```

- **Shot type:** close-up portrait / waist-up photo / full-body photo / mirror photo / candid
- **Wear:** name every piece, **including what is under a jacket**: "red puffer jacket over a white crop top, black mini skirt, boots"
- **Where:** a real, specific place: "Shibuya crossing at night", "Positano balcony"
- **Light:** golden hour / soft overcast / neon night / window light

`inf.py` automatically adds the photo-realism words (50mm lens, real skin texture, fully clothed, no watermark).

### Examples that worked
- `full-body street-style photo walking in Tokyo Shibuya at night, wearing an oversized red puffer jacket, black mini skirt and boots, neon lights`
- `waist-up photo sipping an iced latte at a Paris cafe terrace, wearing a cream knit cardigan, morning sunlight`
- `close-up selfie-style portrait with pastel pink hair, wearing a black leather jacket, city rooftop at sunset` ← hair colour can change, the face stays

## Rules

0. **Known quirk of this LoRA (v1):** it likes black turtlenecks (too many in the training photos). Always name the top under jackets/cardigans and use strength 0.8. For v2, retrain with fewer dark tops in `OUTFITS`.

1. **Never describe body parts.** The model may then drop the clothes. Describe the outfit instead.
2. Keep her **bangs** in most posts; they are her signature (with the freckles).
3. Faces get smaller in full-body shots, so post a mix: about 1/3 close-ups, 1/3 waist-up, 1/3 full-body.
4. For a carousel post, keep the outfit text the same and change only pose/place.
5. Label the account as AI (Instagram "AI info" + bio).

## Using it in ComfyUI by hand (no code)

Load the normal Z-Image Turbo workflow → add **LoraLoaderModelOnly** between the model loader and
`ModelSamplingAuraFlow` → choose `mira.safetensors`, strength 0.8 → start your prompt with `zmira, a woman,`.

## Next: talking videos
The same face can be animated later (image → talking video with InfiniteTalk / Wan S2V) from any photo made here.
