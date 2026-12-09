"""Mira v2 pipeline: phone-photo realism, scored dataset, photo + video LoRAs, reels.

Run on the GPU box (ComfyUI running):  /venv/main/bin/python mira2.py <stage> [args]

  candidates [n]            make n phone-style candidate photos with the v1 LoRA (+ realism LoRA)
  score                     face-similarity score vs her reference photos -> sheets/score_*.jpg
  select [k]                keep the best k (default 40) -> dataset_v2/ with captions
  photo "<scene>" [n]       final photos with the v2 LoRA (+ realism LoRA)
  clip <img> "<motion>" [o] 5 s video from a photo (Wan 2.2 image-to-video + Mira video LoRA)
  reel <name>               build a reel from REELS[name]: photos -> clips -> 15-20 s 9:16 mp4
"""
import os, sys, json, glob, random, shutil, subprocess
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # ../inf.py
from inf import post, sheet, CU, INP

W = "/workspace/influencer"
for d in ["cand", "dataset_v2", "posts_v2", "clips", "reels", "sheets", "refs"]:
    os.makedirs(f"{W}/{d}", exist_ok=True)

TRIGGER = "zmira"
LORA_V1, LORA_V2 = "mira.safetensors", "mira_v2.safetensors"   # mira_v2 = training step 2500 (best in tests)
REAL = "REALSTAGRAM_ZIMG.safetensors"
AGE = "a woman in her mid-20s"
BODY_TRAIN = "with a normal healthy curvy build, clothing size medium"   # used to make dataset_v2 (LoRA learned a fuller body)
BODY = "with a toned slim-waisted figure, fit and healthy"           # generation: brings the v2 LoRA back to ~25% body fat (tested)
SIGN = "with her signature blunt straight bangs and freckles"
PHONE = ("amateur smartphone snapshot, IMG_4821.HEIC, shot on an iPhone wide camera, everything in focus with a sharp detailed background, "
         "no bokeh, slightly tilted casual framing, uneven natural light, slight overexposure, visible noise and JPEG compression, "
         "unedited, realistic skin texture with pores, real everyday background with clutter, not a professional photo, "
         "fully clothed, no text, no watermark")
REAL_W = float(os.environ.get("REAL_W", "0.6"))   # realism LoRA strength (face holds up to ~0.6)

# ------------------------------------------------------------------ Z-Image workflow with several LoRAs
def wf_photo(prompt, prefix, loras, w=1024, h=1280, seed=None, steps=8):
    seed = seed or random.randint(1, 10**12)
    wf = {"1": {"class_type": "UNETLoader", "inputs": {"unet_name": "z_image_turbo_bf16.safetensors", "weight_dtype": "default"}},
          "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen_3_4b.safetensors", "type": "lumina2"}},
          "3": {"class_type": "VAELoader", "inputs": {"vae_name": "ae.safetensors"}},
          "6": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": prompt}},
          "7": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["6", 0]}},
          "8": {"class_type": "EmptySD3LatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}},
          "10": {"class_type": "VAEDecode", "inputs": {"samples": ["9", 0], "vae": ["3", 0]}},
          "11": {"class_type": "SaveImage", "inputs": {"images": ["10", 0], "filename_prefix": prefix}}}
    m = ["1", 0]
    for i, (name, wt) in enumerate(loras):
        k = f"L{i}"; wf[k] = {"class_type": "LoraLoaderModelOnly", "inputs": {"model": m, "lora_name": name, "strength_model": wt}}; m = [k, 0]
    wf["5"] = {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": m, "shift": 3.0}}
    wf["9"] = {"class_type": "KSampler", "inputs": {"model": ["5", 0], "seed": seed, "steps": steps, "cfg": 1.0, "sampler_name": "res_multistep",
                                                    "scheduler": "simple", "positive": ["6", 0], "negative": ["7", 0], "latent_image": ["8", 0], "denoise": 1.0}}
    return wf

def mira_prompt(shot, outfit, place, light, body=True):
    b = f" {BODY_TRAIN},"   # dataset prompts (kept for reproducibility)
    return f"{TRIGGER}, {AGE}{b} {SIGN}, {shot}, wearing {outfit}, {place}, {light}. {PHONE}"

# ------------------------------------------------------------------ 1. candidates (dataset v2 source)
SHOTS = [  # (shot text, crop group, body visible)
    ("front-camera selfie with her arm extended, looking into the lens", "close", False),
    ("close-up candid photo, looking into the camera", "close", False),
    ("close-up candid photo in side profile, looking into the distance", "close", False),
    ("close-up candid photo in three-quarter view, laughing", "close", False),
    ("mirror selfie holding the phone at chest height, her face fully visible", "half", True),
    ("candid half-body photo taken by a friend, she is laughing and looking away", "half", True),
    ("half-body photo from behind, she looks back over her shoulder at the camera", "half", True),
    ("half-body flash photo at night, smiling at the camera", "half", True),
    ("candid half-body photo sitting at a table, chin resting on her hand", "half", True),
    ("full-body photo taken by a friend, she walks toward the camera and smiles", "full", True),
    ("full-body mirror selfie, her face visible next to the phone", "full", True),
    ("full-body candid photo leaning against a wall, looking at the camera", "full", True),
]
OUTFITS = ["a white cotton t-shirt and high-waisted blue jeans", "a red knit sweater", "a pastel blue sundress", "a beige oversized hoodie",
           "a black leather jacket over a white tank top", "a green satin slip dress", "a matching grey gym set with leggings",
           "a striped button-up shirt", "a yellow summer top and denim shorts", "a navy wool coat and cream scarf",
           "a white linen shirt and beige trousers", "a pink cropped cardigan and jeans", "a black one-piece swimsuit and a sarong",
           "a floral wrap dress", "a denim jacket over a white dress", "a lilac zip-up hoodie", "a burgundy fitted dress",
           "a cream ribbed knit top and jeans", "an olive bomber jacket and black jeans", "a light blue oxford shirt"]
PLACES = ["in her bathroom", "in her bedroom", "in a car passenger seat", "at a busy gym", "on a city sidewalk", "in a small coffee shop",
          "on a beach", "at an airport gate", "in her kitchen", "in an elevator", "in a park", "on a rooftop", "in a restaurant booth",
          "in a hotel room", "in a grocery store aisle", "in a subway car", "in a museum", "on a wooden boardwalk", "in a bookstore",
          "at a farmers market"]
LIGHTS = ["harsh midday sun", "soft overcast daylight", "warm indoor lamp light", "phone flash", "golden hour light", "fluorescent ceiling light"]

def stage_candidates(n=200, seed=11):
    rnd = random.Random(seed); mp = f"{W}/cand/meta.json"
    meta = json.load(open(mp)) if os.path.exists(mp) else {}
    for i in range(int(n)):
        out_p = f"{W}/cand/{i:03d}.png"
        if os.path.exists(out_p): continue
        shot, crop, body = SHOTS[i % len(SHOTS)]
        o, p, l = rnd.choice(OUTFITS), rnd.choice(PLACES), rnd.choice(LIGHTS)
        if "swimsuit" in o: p = rnd.choice(["on a beach", "by a hotel pool"])
        pr = mira_prompt(shot, o, p, l, body)
        out = post(wf_photo(pr, f"infl/cand/c{i:03d}", [(LORA_V1, 0.9), (REAL, REAL_W)], seed=rnd.randint(1, 10**9)))
        shutil.copy(out[0], out_p)
        meta[f"{i:03d}"] = dict(shot=shot, crop=crop, outfit=o, place=p, light=l)
        json.dump(meta, open(mp, "w"), indent=1)
        print("cand", i, crop, flush=True)

# ------------------------------------------------------------------ 2. face scoring (OpenCV YuNet + SFace, Apache-2.0)
def _face_tools():
    import cv2
    on = "/workspace/ComfyUI/models/onnx/"
    det = cv2.FaceDetectorYN.create(on + "face_detection_yunet_2023mar.onnx", "", (320, 320), 0.7)
    rec = cv2.FaceRecognizerSF.create(on + "face_recognition_sface_2021dec.onnx", "")
    return cv2, det, rec

def embed(path, cv2, det, rec):
    img = cv2.imread(path); h, w = img.shape[:2]
    det.setInputSize((w, h)); _, faces = det.detect(img)
    if faces is None or len(faces) == 0: return None, 0
    f = max(faces, key=lambda r: r[2] * r[3])          # biggest face
    return rec.feature(rec.alignCrop(img, f)), int(f[2])

def stage_score():
    cv2, det, rec = _face_tools()
    refs = [e for e, _ in (embed(p, cv2, det, rec) for p in sorted(glob.glob(f"{W}/refs/*.png"))) if e is not None]
    assert refs, "no reference faces in refs/"
    meta = json.load(open(f"{W}/cand/meta.json")); res = {}
    for p in sorted(glob.glob(f"{W}/cand/*.png")):
        k = os.path.basename(p)[:3]; e, size = embed(p, cv2, det, rec)
        s = 0.0 if e is None else sum(rec.match(e, r, cv2.FaceRecognizerSF_FR_COSINE) for r in refs) / len(refs)
        res[k] = dict(score=round(float(s), 3), face_px=size, **meta.get(k, {}))
    json.dump(res, open(f"{W}/cand/scores.json", "w"), indent=1)
    ranked = sorted(res, key=lambda k: -res[k]["score"])
    for g in range(0, min(len(ranked), 96), 24):
        part = ranked[g:g + 24]
        sheet([f"{W}/cand/{k}.png" for k in part], f"{W}/sheets/score_{g//24+1}.jpg", cols=6, w=220,
              labels=[f"{k} {res[k]['score']:.2f}" for k in part])
    print("scored", len(res), "| >=0.45:", sum(v["score"] >= 0.45 for v in res.values()), "| top5", [(k, res[k]["score"]) for k in ranked[:5]])

# ------------------------------------------------------------------ 3. select + captions
def stage_select(k=40, drop=""):
    """keep best k by score, balanced 40/35/25 close/half/full; drop = comma list of ids rejected by eye"""
    res = json.load(open(f"{W}/cand/scores.json")); bad = set(x.strip() for x in drop.split(",") if x.strip())
    k = int(k); want = {"close": round(k * .40), "half": round(k * .35), "full": k - round(k * .40) - round(k * .35)}
    keep = []
    for crop, n in want.items():
        pool = sorted([i for i, v in res.items() if v.get("crop") == crop and i not in bad and v["score"] > 0.3], key=lambda i: -res[i]["score"])
        keep += pool[:n]
    for f in glob.glob(f"{W}/dataset_v2/*"): os.remove(f)
    for i in keep:
        v = res[i]; shutil.copy(f"{W}/cand/{i}.png", f"{W}/dataset_v2/{i}.png")
        cap = f"{TRIGGER}, {v['shot']}, wearing {v['outfit']}, {v['place']}, {v['light']}, candid phone photo"
        open(f"{W}/dataset_v2/{i}.txt", "w").write(cap)
    print("dataset_v2:", len(keep), {c: sum(res[i]['crop'] == c for i in keep) for c in want})
    sheet([f"{W}/dataset_v2/{i}.png" for i in keep], f"{W}/sheets/dataset_v2.jpg", cols=8, w=160, labels=keep)

# ------------------------------------------------------------------ 4. photos with v2
def stage_photo(scene, n=4, wv2=0.9, wreal=REAL_W):
    for i in range(int(n)):
        pr = f"{TRIGGER}, {AGE} {BODY}, {SIGN}, {scene}. {PHONE}"
        out = post(wf_photo(pr, "infl/posts_v2/p", [(LORA_V2, float(wv2)), (REAL, float(wreal))]))
        d = f"{W}/posts_v2/{len(os.listdir(W + '/posts_v2')):04d}.png"; shutil.copy(out[0], d); print("saved", d)

# ------------------------------------------------------------------ 5. video: Wan 2.2 image-to-video (4-step lightx2v)
def wf_clip(start_img, motion, prefix, w=720, h=1280, frames=81, seed=None, mira_wan=True, wan_w=1.0):
    seed = seed or random.randint(1, 10**12)
    neg = "blurry, distorted face, deformed hands, extra fingers, flicker, low quality, static image, text, watermark"
    wf = {"1": {"class_type": "UNETLoader", "inputs": {"unet_name": "wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors", "weight_dtype": "default"}},
          "2": {"class_type": "UNETLoader", "inputs": {"unet_name": "wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors", "weight_dtype": "default"}},
          "3": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["1", 0], "lora_name": "wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors", "strength_model": 1.0}},
          "4": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["2", 0], "lora_name": "wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors", "strength_model": 1.0}},
          "7": {"class_type": "CLIPLoader", "inputs": {"clip_name": "umt5_xxl_fp8_e4m3fn_scaled.safetensors", "type": "wan"}},
          "8": {"class_type": "VAELoader", "inputs": {"vae_name": "wan_2.1_vae.safetensors"}},
          "9": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["7", 0], "text": f"{TRIGGER}, {motion}, natural handheld phone video, realistic"}},
          "10": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["7", 0], "text": neg}},
          "11": {"class_type": "LoadImage", "inputs": {"image": start_img}},
          "12": {"class_type": "WanImageToVideo", "inputs": {"positive": ["9", 0], "negative": ["10", 0], "vae": ["8", 0], "width": w, "height": h,
                                                               "length": frames, "batch_size": 1, "start_image": ["11", 0]}},
          "15": {"class_type": "VAEDecode", "inputs": {"samples": ["14", 0], "vae": ["8", 0]}},
          "16": {"class_type": "SaveImage", "inputs": {"images": ["15", 0], "filename_prefix": prefix}}}
    hi, lo = ["3", 0], ["4", 0]
    if mira_wan and os.path.exists(f"{CU}/models/loras/mira_wan_high.safetensors"):
        wf["3b"] = {"class_type": "LoraLoaderModelOnly", "inputs": {"model": hi, "lora_name": "mira_wan_high.safetensors", "strength_model": wan_w}}; hi = ["3b", 0]
        wf["4b"] = {"class_type": "LoraLoaderModelOnly", "inputs": {"model": lo, "lora_name": "mira_wan_low.safetensors", "strength_model": wan_w}}; lo = ["4b", 0]
    wf["5"] = {"class_type": "ModelSamplingSD3", "inputs": {"model": hi, "shift": 5.0}}
    wf["6"] = {"class_type": "ModelSamplingSD3", "inputs": {"model": lo, "shift": 5.0}}
    common = {"noise_seed": seed, "steps": 4, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple",
              "positive": ["12", 0], "negative": ["12", 1]}
    wf["13"] = {"class_type": "KSamplerAdvanced", "inputs": {**common, "model": ["5", 0], "add_noise": "enable", "latent_image": ["12", 2],
                                                             "start_at_step": 0, "end_at_step": 2, "return_with_leftover_noise": "enable"}}
    wf["14"] = {"class_type": "KSamplerAdvanced", "inputs": {**common, "model": ["6", 0], "add_noise": "disable", "latent_image": ["13", 0],
                                                             "start_at_step": 2, "end_at_step": 10000, "return_with_leftover_noise": "disable"}}
    return wf

def stage_clip(img, motion, out=None, w=720, h=1280):
    name = os.path.basename(img); shutil.copy(img, f"{INP}/{name}")
    tag = (out or os.path.splitext(name)[0])
    frames = post(wf_clip(name, motion, f"infl/clips/{tag}/f", int(w), int(h)))
    frames = sorted(frames); d = f"{W}/clips/{tag}"; os.makedirs(d, exist_ok=True)
    for j, f in enumerate(frames): shutil.copy(f, f"{d}/{j:04d}.png")
    mp4 = f"{W}/clips/{tag}.mp4"   # 16 fps from Wan -> smooth 30 fps with motion interpolation
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "16", "-i", f"{d}/%04d.png",
                    "-vf", "minterpolate=fps=30:mi_mode=mci:mc_mode=aobmc:vsbmc=1,format=yuv420p",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", mp4], check=True)
    print("clip", mp4); return mp4

# ------------------------------------------------------------------ 6. reels = several clips joined (9:16)
REELS = {
    "coffee_walk": [("candid full-body phone photo walking out of a coffee shop holding an iced latte, wearing a beige trench coat and jeans, city sidewalk, overcast daylight",
                     "she walks toward the camera sipping her coffee and smiles, camera follows handheld"),
                    ("front-camera selfie in a coffee shop window seat, wearing a beige trench coat, warm light",
                     "she laughs, tilts her head and waves at the camera"),
                    ("candid half-body photo from behind on a city sidewalk, she looks back over her shoulder, beige trench coat",
                     "she turns around, smiles and keeps walking, hair moving in the wind")],
}

def stage_reel(name, music=None):
    clips = []
    for i, (photo_scene, motion) in enumerate(REELS[name]):
        pr = f"{TRIGGER}, {AGE} {BODY}, {SIGN}, {photo_scene}. {PHONE}"
        img = post(wf_photo(pr, f"infl/reels/{name}_{i}", [(LORA_V2, 0.9), (REAL, REAL_W)], w=720, h=1280))[0]
        clips.append(stage_clip(img, motion, f"{name}_{i}"))
    lst = f"{W}/reels/{name}.txt"; open(lst, "w").write("".join(f"file '{c}'\n" for c in clips))
    out = f"{W}/reels/{name}.mp4"; cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst]
    if music:   # music kept very low (owner preference)
        cmd += ["-i", music, "-filter_complex", "[1:a]volume=0.12[a]", "-map", "0:v", "-map", "[a]", "-shortest", "-c:a", "aac"]
    subprocess.run(cmd + ["-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", out], check=True)
    print("REEL", out)

if __name__ == "__main__":
    st, a = sys.argv[1], sys.argv[2:]
    {"candidates": stage_candidates, "score": stage_score, "select": stage_select, "photo": stage_photo,
     "clip": stage_clip, "reel": stage_reel}[st](*a)
