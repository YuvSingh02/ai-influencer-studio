# v3 research: real-looking photos, continuous reels, posts from reference links

Research date: Dec 9, 2026. Goal: Mira's feed should look like a real person's Instagram (like Lil Miquela / Aitana) and be made mostly **from reference posts** the owner picks.

## 1. What v2 got wrong (owner feedback + evidence)
| Problem | Cause |
|---|---|
| Same angle, same smile, same framing in most photos | A LoRA learns whatever never changes. v2's dataset had the same smiling selfie look in most images. |
| Too few full-body shots, body drifts in full-body | v2 mix was 40 % close / 35 % half / **25 % full**. A published plan for a stable influencer LoRA uses 48 shots: **10 face / 14 half / 24 full (50 % full body)**. |
| Background "too soft", polished look | Studio-like prompts plus realism LoRA mixing; mixing clean studio and phone-candid looks in one feed is a known mistake. |
| Reel didn't feel continuous | 3 separate clips, each started from a new photo, then hard-cut together. |
| Video face drift | Video LoRA trained from the T2V example on stills only. |

## 2. How real people actually post (what to copy)
- **Photo dumps:** carousels of **4–10 slides** mixing candids, scenery, food and small moments; the first slide is the strongest.
- **Candid > posed:** real settings, photos that feel lived-in, not staged. Light edits only (often just lower exposure).
- **Variety inside one post:** selfie, friend-taken full body, detail shot (hands, coffee, shoes), place shot, a "caught in motion" shot (hair/fabric moving), unusual angle (overhead, low).
- **Natural poses:** touching hair, walking, looking away, laughing mid-sentence; not all straight-to-camera smiles.
- **One consistent feed look:** same color preset on every post.

## 3. v3 dataset (fixes face + body + variety)
1. **Core "agency digitals" (12 images):** neutral makeup, plain soft light, plain background: front, left profile, right profile, both ¾ views, full body front / side / back-turn, one neutral and one **real** smile. This teaches the identity itself.
2. **Life set (36 images):** phone candids in varied places and light, with **50 % full-body overall**, expressions deliberately varied (neutral, laughing, smirk, talking, eyes closed, looking away), angles varied (high selfie, low angle, overhead, profile, from behind).
3. **Captions name the changeable things** (shot distance, angle, expression, outfit, place, light) so they become controllable instead of baked in; face, hair and body are never captioned.
4. **Pre-training checklist:** both eyes visible in most images, light from more than one direction, minimal consistent makeup, all 3 distances, a natural smile and several profiles.
5. Keep scoring faces automatically (v2 tool), but also check body and age by eye.

## 4. Photo generation upgrades
- **From reference posts (main workflow):** owner pastes a post link or screenshot → two methods, pick the better per post:
  - **Pose control:** Z-Image ControlNet Union 2.1 (pose / depth) + Mira LoRA → same pose and framing, her face, our outfit and place.
  - **Edit-recreate:** Qwen-Image-Edit 2509 with two images (reference composition + Mira) → recreate the shot with Mira.
  - The reference is used only for pose and composition, never to copy a person.
- **Face detail pass:** in full-body shots the face is small, so crop the face, regenerate it at high resolution with the LoRA, paste it back. This is the standard fix for face drift at distance.
- Keep **one feed preset** and phone-camera prompts (wide lens, deep focus, flash or mixed light, imperfect framing, real clutter).

## 5. Continuous reels
- **Chain clips from the last frame:** each new 5-s clip starts from the **last frame of the previous clip** (same LoRA, same prompt style), so motion continues without a cut.
- For longer shots, **SVI 2.0 Pro** workflows extend Wan 2.2 I2V indefinitely in one continuous video.
- **First-last frame (FLF2V)**, native in ComfyUI for Wan 2.2: give the opening and the closing frame and the model animates between them. Good for "walk into frame → sit down" type reels.
- Real influencer reels are mostly **one continuous 7–15 s shot** + trending audio; cuts only when intentional.
- **Video LoRA v3:** train on the I2V model with a few short clips (not only stills), and test face drift frame by frame (v2 QC tool).

## 6. v3 session plan (48 GB GPU, ~7 h)
1. Build v3 dataset: 12 digitals + 36 life shots (≈50 % full body) using the v2 LoRA + edit model, score, check list → 48 images.
2. Train photo LoRA v3 (same proven config), test vs v2 on the same seeds.
3. Add face-detail pass + reference-post tools (pose control, edit-recreate).
4. Continuous reel tool (last-frame chaining) and video LoRA v3.
5. Acceptance test: recreate 3 reference posts + 1 continuous 10-s reel; owner approves.

## Sources
- Civitai article *Pretty images don't train consistent characters* (agency digitals, 10/14/24 mix, checklist): https://civitai.com/articles/39168
- CivArchive *How we post 30 AI-influencer photos a week without the face changing*: https://civarchive.com/articles/37253
- Mega Asia *Instagram photo dump guide* (4–10 slides): https://mega-asia.com/lifestyle/instagram-photo-dump-guide/
- ContentStudio *Instagram photo trends 2026* (candid, real settings): https://contentstudio.io/blog/trending-visuals-for-instagram/
- Comfy blog *Wan2.2 FLF2V native support*: https://blog.comfy.org/p/wan22-flf2v-comfyui-native-support
- Civitai *Long videos with full control - Wan 2.2 I2V (SVI 2 Pro)*: https://civitai.com/models/2368359
- wanx-troopers *extensions* (last-frame chaining): https://wanx-troopers.github.io/extensions.html
