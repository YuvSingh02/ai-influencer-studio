"""Mira v3: emotion-controllable, more realistic character + face-detail pass + continuous reels + reference-post batches.

Run on the GPU box (ComfyUI running), in /workspace/influencer next to inf.py and mira2.py:
  /venv/main/bin/python mira3.py candidates      # ~12x5 "agency digitals" + ~160 life shots (50% full body, varied emotions)
  /venv/main/bin/python mira3.py score           # face score vs her refs -> sheets/v3_score_*.jpg
  /venv/main/bin/python mira3.py select "rejects" # 12 digitals + 36 life -> dataset_v3/ (captions name shot, angle, EMOTION, outfit, place, light)
  (train train_photo_v3.yaml with AI-Toolkit)
  /venv/main/bin/python mira3.py post refs_batch1.json post1   # make one reference-post carousel (face-detail pass on every Mira shot)
  /venv/main/bin/python mira3.py reel refs_batch1.json reel5   # one continuous reel (clips chained from the last frame)
  /venv/main/bin/python mira3.py product dress  client/dress.jpg   "mirror selfie in her bedroom, warm lamp light"
  /venv/main/bin/python mira3.py product product client/spf.jpg    "front-camera selfie on a sunny beach" reel
"""
import os, sys, json, glob, random, shutil, subprocess
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mira2 import (post, sheet, CU, INP, W, TRIGGER, AGE, SIGN, REAL, LORA_V2, wf_photo, wf_clip, _face_tools, embed)
from inf import wf_edit   # Qwen-Image-Edit 2509 (multi-image edit)

LORA_V3 = os.environ.get("LORA_V3", "mira_v3.safetensors")
BODY = "with a toned slim-waisted figure, fit and healthy"
for d in ["cand_v3", "dataset_v3", "posts_v3", "reels_v3"]:
    os.makedirs(f"{W}/{d}", exist_ok=True)

# How a real phone photo looks (Instagram 2026: candid, lived-in, light edits)
PHONE = ("candid iPhone photo, 24mm wide main camera, handheld, natural imperfect framing, everything in focus with a sharp detailed background, "
         "no bokeh, real light with real shadows, slight noise, realistic skin texture with pores and fine flyaway hairs, no retouching, "
         "real everyday background, fully clothed, no text, no watermark")
DIGITAL = ("plain model agency digital photo, minimal natural makeup, hair down, plain light grey wall, soft even window light, "
           "realistic skin texture with pores, sharp focus, no retouching, fully clothed, no text, no watermark")

EMOTIONS = {   # name -> how the face looks (written so the model can render it)
    "laughing": "laughing out loud with her eyes crinkled and mouth open",
    "soft smile": "a soft closed-mouth smile",
    "big smile": "a big genuine smile showing her teeth",
    "neutral": "a relaxed neutral expression",
    "serious": "a serious, confident expression with a direct gaze",
    "playful": "a playful smirk with one eyebrow slightly raised",
    "surprised": "a surprised happy expression with raised eyebrows and parted lips",
    "dreamy": "a dreamy faraway look, gazing into the distance",
    "talking": "mid-sentence, talking with her mouth slightly open",
    "eyes closed": "eyes closed, face relaxed, enjoying the moment",
    "shy": "a shy smile, looking down",
}

# ------------------------------------------------------------------ dataset v3
DIGITAL_SHOTS = [  # (shot, crop) - the identity core, plain and repeatable
    ("close-up portrait, facing the camera straight on", "close"), ("close-up portrait, left side profile", "close"),
    ("close-up portrait, right side profile", "close"), ("close-up portrait, three-quarter view to her left", "close"),
    ("close-up portrait, three-quarter view to her right", "close"), ("head-and-shoulders portrait facing the camera", "close"),
    ("waist-up photo facing the camera", "half"), ("waist-up photo, three-quarter view", "half"),
    ("full-body photo standing facing the camera, arms relaxed", "full"), ("full-body photo, side view", "full"),
    ("full-body photo from behind, head turned back toward the camera", "full"), ("full-body photo, three-quarter view, one hand on hip", "full")]
DIGITAL_EMO = ["neutral", "neutral", "neutral", "soft smile", "neutral", "big smile", "neutral", "soft smile", "neutral", "neutral", "soft smile", "neutral"]

LIFE_SHOTS = [  # (shot, crop) - 4 close : 12 half : 20 full proportions after selection
    ("front-camera selfie, arm extended, phone held slightly above eye level", "close"),
    ("close-up candid photo taken by a friend", "close"),
    ("candid half-body photo taken by a friend across a table", "half"),
    ("half-body mirror selfie, phone at chest height, her face fully visible", "half"),
    ("half-body photo from behind, she looks back over her shoulder", "half"),
    ("half-body flash photo at night", "half"),
    ("full-body photo taken by a friend, she walks toward the camera", "full"),
    ("full-body photo from a low angle, she stands tall", "full"),
    ("full-body photo from slightly above, she sits on steps", "full"),
    ("full-body mirror selfie, her face visible next to the phone", "full"),
    ("full-body candid photo, she leans against a wall", "full"),
    ("full-body photo mid-motion, hair and clothes moving", "full")]
OUTFITS = ["a white tank top and a red floral maxi skirt", "a black bikini and an open linen shirt", "a pastel floral satin slip dress",
           "an oversized burgundy sweatshirt and jeans", "a beige trench coat over a white tee", "a black ribbed bodysuit and wide-leg jeans",
           "a yellow sundress", "a grey gym set with leggings", "a denim jacket and a white mini skirt", "a cream knit cardigan over a camisole",
           "a green linen shirt and white shorts", "a black satin slip dress", "a striped Breton top and jeans", "a light blue oxford shirt and shorts",
           "a red knit sweater and a plaid skirt", "a white linen co-ord set"]
PLACES = ["in a sunny Mediterranean old-town alley", "on a pebble beach with turquoise water", "on a green garden lawn", "on a beach at sunset",
          "in her bathroom", "in her bedroom", "in a busy coffee shop", "on a city sidewalk", "at a farmers market", "in a car passenger seat",
          "in an airport terminal", "in a museum hall", "on stone steps in a city", "in a hotel room", "in a gym", "on a rooftop terrace"]
LIGHTS = ["harsh midday sun with hard shadows", "soft overcast daylight", "golden hour sun", "phone flash at night",
          "warm indoor lamp light", "mixed window and lamp light", "blue hour with direct phone flash"]

def p_life(shot, emo, outfit, place, light):
    return f"{TRIGGER}, {AGE} {BODY}, {SIGN}, {shot}, {EMOTIONS[emo]}, wearing {outfit}, {place}, {light}. {PHONE}"

def stage_candidates(n_life=160, digital_takes=5, seed=33):
    rnd = random.Random(seed); mp = f"{W}/cand_v3/meta.json"; meta = json.load(open(mp)) if os.path.exists(mp) else {}
    jobs = []
    for i, (shot, crop) in enumerate(DIGITAL_SHOTS):
        for t in range(int(digital_takes)):
            jobs.append((f"d{i:02d}{t}", dict(kind="digital", shot=shot, crop=crop, emo=DIGITAL_EMO[i], outfit="a plain white t-shirt and blue jeans",
                                               place="against a plain light grey wall", light="soft window light")))
    emos = list(EMOTIONS)
    for i in range(int(n_life)):
        shot, crop = LIFE_SHOTS[i % len(LIFE_SHOTS)]
        jobs.append((f"l{i:03d}", dict(kind="life", shot=shot, crop=crop, emo=emos[(i * 7) % len(emos)],
                                       outfit=rnd.choice(OUTFITS), place=rnd.choice(PLACES), light=rnd.choice(LIGHTS))))
    for k, m in jobs:
        dst = f"{W}/cand_v3/{k}.png"
        if os.path.exists(dst): continue
        if m["kind"] == "digital":
            pr = f"{TRIGGER}, {AGE} {BODY}, {SIGN}, {m['shot']}, {EMOTIONS[m['emo']]}, wearing {m['outfit']}. {DIGITAL}"
            loras = [(LORA_V2, 0.95)]
        else:
            pr = p_life(m["shot"], m["emo"], m["outfit"], m["place"], m["light"]); loras = [(LORA_V2, 0.9), (REAL, 0.5)]
        out = post(wf_photo(pr, f"infl/cand_v3/{k}", loras, seed=rnd.randint(1, 10**9)))
        shutil.copy(out[0], dst); meta[k] = m; json.dump(meta, open(mp, "w"), indent=1); print("cand", k, m["crop"], m["emo"], flush=True)

def stage_score():
    cv2, det, rec = _face_tools()
    refs = [e for e, _ in (embed(p, cv2, det, rec) for p in sorted(glob.glob(f"{W}/refs/*.png"))) if e is not None]
    meta = json.load(open(f"{W}/cand_v3/meta.json")); res = {}
    for k, m in meta.items():
        e, size = embed(f"{W}/cand_v3/{k}.png", cv2, det, rec)
        s = 0.0 if e is None else sum(rec.match(e, r, cv2.FaceRecognizerSF_FR_COSINE) for r in refs) / len(refs)
        res[k] = dict(score=round(float(s), 3), face_px=size, **m)
    json.dump(res, open(f"{W}/cand_v3/scores.json", "w"), indent=1)
    for kind in ("digital", "life"):
        ks = sorted([k for k in res if res[k]["kind"] == kind], key=lambda k: -res[k]["score"])
        for g in range(0, min(len(ks), 96), 24):
            part = ks[g:g + 24]
            sheet([f"{W}/cand_v3/{k}.png" for k in part], f"{W}/sheets/v3_{kind}_{g//24+1}.jpg", cols=6, w=220,
                  labels=[f"{k} {res[k]['score']:.2f} {res[k]['emo'][:7]}" for k in part])
    print("scored", len(res))

def stage_select(drop=""):
    """12 digitals (best take of each) + 36 life shots (4 close / 12 half / 20 full, emotions spread)."""
    res = json.load(open(f"{W}/cand_v3/scores.json")); bad = set(x.strip() for x in drop.split(",") if x.strip())
    keep = []
    for i in range(len(DIGITAL_SHOTS)):
        takes = sorted([k for k in res if k.startswith(f"d{i:02d}") and k not in bad], key=lambda k: -res[k]["score"])
        if takes: keep.append(takes[0])
    for crop, n in (("close", 4), ("half", 12), ("full", 20)):
        pool = sorted([k for k, v in res.items() if v["kind"] == "life" and v["crop"] == crop and k not in bad and v["score"] > 0.3],
                      key=lambda k: -res[k]["score"])
        used_emo = {}
        for k in pool:   # spread emotions: at most 4 of the same emotion per crop
            if len([x for x in keep if x.startswith("l") and res[x]["crop"] == crop]) >= n: break
            if used_emo.get(res[k]["emo"], 0) >= 4: continue
            keep.append(k); used_emo[res[k]["emo"]] = used_emo.get(res[k]["emo"], 0) + 1
    for f in glob.glob(f"{W}/dataset_v3/*"): os.remove(f)
    for k in keep:
        v = res[k]; shutil.copy(f"{W}/cand_v3/{k}.png", f"{W}/dataset_v3/{k}.png")
        cap = f"{TRIGGER}, {v['shot']}, {v['emo']} expression, wearing {v['outfit']}, {v['place']}, {v['light']}"
        cap += ", agency digital photo" if v["kind"] == "digital" else ", candid phone photo"
        open(f"{W}/dataset_v3/{k}.txt", "w").write(cap)
    mix = {c: sum(res[k]["crop"] == c for k in keep) for c in ("close", "half", "full")}
    print("dataset_v3:", len(keep), mix, "emotions:", sorted({res[k]["emo"] for k in keep}))
    sheet([f"{W}/dataset_v3/{k}.png" for k in keep], f"{W}/sheets/dataset_v3.jpg", cols=8, w=160, labels=[f"{k} {res[k]['emo'][:6]}" for k in keep])

# ------------------------------------------------------------------ face-detail pass (fixes small faces in full-body shots)
def wf_refine(img_name, prompt, prefix, loras, denoise=0.35, seed=None):
    wf = wf_photo(prompt, prefix, loras, seed=seed or random.randint(1, 10**9))
    wf["20"] = {"class_type": "LoadImage", "inputs": {"image": img_name}}
    wf["21"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["20", 0], "vae": ["3", 0]}}
    wf["9"]["inputs"]["latent_image"] = ["21", 0]; wf["9"]["inputs"]["denoise"] = denoise
    del wf["8"]
    return wf

def face_detail(path, prompt, loras, out_path=None):
    """Crop the face with margin, redraw it at 1024 px with the LoRA (low denoise), blend it back with a soft mask."""
    from PIL import Image, ImageFilter
    import numpy as np
    cv2, det, _ = _face_tools()
    img = cv2.imread(path); h, w = img.shape[:2]; det.setInputSize((w, h)); _, faces = det.detect(img)
    if faces is None or len(faces) == 0: return path
    x, y, fw, fh = [int(v) for v in max(faces, key=lambda r: r[2] * r[3])[:4]]
    if fw > 0.35 * w: return path                 # face already big: nothing to fix
    m = int(max(fw, fh) * 0.9); x0, y0 = max(0, x - m), max(0, y - m); x1, y1 = min(w, x + fw + m), min(h, y + fh + m)
    src = Image.open(path).convert("RGB"); crop = src.crop((x0, y0, x1, y1))
    big = crop.resize((1024, int(1024 * crop.height / crop.width) // 16 * 16), Image.LANCZOS)
    name = "fd_" + os.path.basename(path); big.save(f"{INP}/{name}")
    fp = f"{prompt}, detailed face, sharp eyes, realistic skin texture"
    out = post(wf_refine(name, fp, "infl/fd/f", loras, denoise=0.35))[0]
    new = Image.open(out).convert("RGB").resize(crop.size, Image.LANCZOS)
    mask = Image.new("L", crop.size, 0); mm = int(min(crop.size) * 0.18)
    mask.paste(255, (mm, mm, crop.size[0] - mm, crop.size[1] - mm)); mask = mask.filter(ImageFilter.GaussianBlur(mm * 0.6))
    src.paste(new, (x0, y0), mask); out_path = out_path or path; src.save(out_path); return out_path

# ------------------------------------------------------------------ reference-post carousels
def to_insta(src, dst):
    from PIL import Image
    Image.open(src).convert("RGB").resize((1080, 1350), Image.LANCZOS).save(dst, quality=94)

def stage_post(refs_json, post_id, w_lora=0.9, w_real=0.5):
    spec = next(p for p in json.load(open(refs_json))["posts"] if p["id"] == post_id)
    d = f"{W}/posts_v3/{post_id}"; os.makedirs(d, exist_ok=True); files = []
    loras = [(LORA_V3 if os.path.exists(f"{CU}/models/loras/{LORA_V3}") else LORA_V2, float(w_lora)), (REAL, float(w_real))]
    for i, s in enumerate(spec["shots"]):
        dst = f"{d}/{i+1:02d}.jpg"
        if s["type"] == "stock":   # real photo slide (Pixabay/Commons) is placed by hand or by stock tool; placeholder generated scene
            pr = f"{s['query']}, real travel photo taken on a phone, natural light, no people in focus, no text, no watermark"
            out = post(wf_photo(pr, f"infl/posts_v3/{post_id}_{i}", [], w=1024, h=1280))[0]; to_insta(out, dst); files.append(dst); continue
        emo = s.get("emo") or ("laughing" if "laugh" in s["pose"] else "soft smile" if "smil" in s["pose"] else "neutral")
        pr = f"{TRIGGER}, {AGE} {BODY}, {SIGN}, {s['pose']}, {EMOTIONS.get(emo, emo)}, wearing {spec['outfit']}, {spec['style']}. {PHONE}"
        out = post(wf_photo(pr, f"infl/posts_v3/{post_id}_{i}", loras, w=1024, h=1280))[0]
        tmp = f"{d}/raw_{i+1:02d}.png"; shutil.copy(out, tmp); face_detail(tmp, pr, loras); to_insta(tmp, dst); files.append(dst)
        print(post_id, i + 1, "done", flush=True)
    sheet(files, f"{W}/sheets/{post_id}.jpg", cols=4, w=260, labels=[f"{i+1:02d}" for i in range(len(files))])

# ------------------------------------------------------------------ continuous reel (each clip starts from the previous clip's last frame)
def stage_reel(refs_json, reel_id, w=720, h=1280):
    spec = next(p for p in json.load(open(refs_json))["posts"] if p["id"] == reel_id)
    d = f"{W}/reels_v3/{reel_id}"; shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
    loras = [(LORA_V3 if os.path.exists(f"{CU}/models/loras/{LORA_V3}") else LORA_V2, 0.9), (REAL, 0.4)]
    first = (f"{TRIGGER}, {AGE} {BODY}, {SIGN}, waist-up video frame from a phone propped on the bathroom sink, she faces the camera, "
             f"{EMOTIONS['soft smile']}, wearing {spec['outfit']}, {spec['style']}. {PHONE}")
    start = post(wf_photo(first, f"infl/reels_v3/{reel_id}_start", loras, w=w, h=h))[0]
    face_detail(start, first, loras); cur = f"{reel_id}_s0.png"; shutil.copy(start, f"{INP}/{cur}")
    n = 0
    for bi, beat in enumerate(spec["beats"]):
        motion = (f"{beat}, static camera on a tripod, one continuous shot, natural expressive face, smooth realistic hand movement")
        frames = sorted(post(wf_clip(cur, motion, f"infl/reels_v3/{reel_id}_b{bi}/f", w, h)))
        for j, f in enumerate(frames[1:] if bi else frames):   # skip the duplicated join frame
            shutil.copy(f, f"{d}/{n:05d}.png"); n += 1
        cur = f"{reel_id}_s{bi+1}.png"; shutil.copy(frames[-1], f"{INP}/{cur}")
        print("beat", bi + 1, "of", len(spec["beats"]), flush=True)
    mp4 = f"{W}/reels_v3/{reel_id}.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "16", "-i", f"{d}/%05d.png",
                    "-vf", "minterpolate=fps=30:mi_mode=mci:mc_mode=aobmc:vsbmc=1,format=yuv420p",
                    "-c:v", "libx264", "-preset", "medium", "-crf", "17", mp4], check=True)
    print("REEL", mp4, f"{n/16:.1f}s")

# ------------------------------------------------------------------ client products on Mira (dress try-on / product in hand / product reel)
EDIT_PROMPTS = {
    "dress": ("The woman in picture 1 is now wearing the exact garment from picture 2: same color, fabric, pattern, cut and details. "
              "Keep her face, hair, body, pose, expression and the background exactly as in picture 1. Photorealistic."),
    "product": ("The woman in picture 1 now holds the exact product from picture 2 in her right hand near her face, showing it to the camera. "
                "Keep the product's shape, colors, cap and label exactly as in picture 2, correct size in her hand. "
                "Keep her face, hair, pose and the background exactly as in picture 1. Photorealistic."),
}

def stage_product(kind, product_img, scene, mode="photo", emo="soft smile", motion=""):
    """kind: dress | product.  product_img: client photo (plain background works best).  scene: where/what, e.g.
    'mirror selfie in her bedroom, warm lamp light'.  mode: photo | reel.  Output: posts_v3/product_*/"""
    assert kind in EDIT_PROMPTS
    tag = f"{kind}_{os.path.splitext(os.path.basename(product_img))[0]}"; d = f"{W}/posts_v3/product_{tag}"; os.makedirs(d, exist_ok=True)
    loras = [(LORA_V3 if os.path.exists(f"{CU}/models/loras/{LORA_V3}") else LORA_V2, 0.9), (REAL, 0.4)]
    outfit = "a plain fitted white t-shirt and jeans" if kind == "dress" else "a simple cream knit top"
    w, h = (720, 1280) if mode == "reel" else (1024, 1280)
    base_p = f"{TRIGGER}, {AGE} {BODY}, {SIGN}, {scene}, {EMOTIONS.get(emo, emo)}, wearing {outfit}. {PHONE}"
    files = []
    for t in range(3):   # 3 takes -> pick the best
        base = post(wf_photo(base_p, f"infl/prod/{tag}_base{t}", loras, w=w, h=h))[0]
        shutil.copy(base, f"{INP}/{tag}_base{t}.png"); shutil.copy(product_img, f"{INP}/{tag}_item.png")
        ed = post(wf_edit(EDIT_PROMPTS[kind], [f"{tag}_base{t}.png", f"{tag}_item.png"], f"infl/prod/{tag}_edit{t}", w, h))[0]
        out = f"{d}/take{t+1}.png"; shutil.copy(ed, out); face_detail(out, base_p, loras); files.append(out)
    sheet(files + [product_img], f"{W}/sheets/product_{tag}.jpg", cols=4, w=300, labels=["take1", "take2", "take3", "client item"])
    print("PRODUCT takes ->", d, "| check the label/text; paste the real label with label_patch() if needed")
    if mode == "reel":
        best = files[0]; cur = f"{tag}_r0.png"; shutil.copy(best, f"{INP}/{cur}")
        beats = [motion or ("she shows the product to the camera with a smile, holding it steady" if kind == "product" else
                            "she turns slowly to show the outfit, smiling, fabric moving naturally"),
                 "she smiles at the camera and gives a small nod, product and hands steady" if kind == "product" else
                 "she walks a step toward the camera and laughs, outfit details visible"]
        rd = f"{d}/reel"; shutil.rmtree(rd, ignore_errors=True); os.makedirs(rd); n = 0
        for bi, beat in enumerate(beats):
            frames = sorted(post(wf_clip(cur, beat + ", static phone camera, one continuous shot, realistic", f"infl/prod/{tag}_rb{bi}/f", w, h)))
            for f in (frames[1:] if bi else frames): shutil.copy(f, f"{rd}/{n:05d}.png"); n += 1
            cur = f"{tag}_r{bi+1}.png"; shutil.copy(frames[-1], f"{INP}/{cur}")
        mp4 = f"{d}/{tag}_reel.mp4"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "16", "-i", f"{rd}/%05d.png",
                        "-vf", "minterpolate=fps=30:mi_mode=mci:mc_mode=aobmc:vsbmc=1,format=yuv420p",
                        "-c:v", "libx264", "-preset", "medium", "-crf", "17", mp4], check=True)
        print("PRODUCT REEL", mp4)

def label_patch(photo, product_img, box, out=None):
    """Paste the client's real product photo (exact label) onto a box x0,y0,x1,y1 in the photo, with soft edges.
    Use when the generated label text is garbled. box comes from looking at the take sheet."""
    from PIL import Image, ImageFilter
    x0, y0, x1, y1 = [int(v) for v in str(box).split(",")]
    im = Image.open(photo).convert("RGB"); item = Image.open(product_img).convert("RGBA").resize((x1 - x0, y1 - y0), Image.LANCZOS)
    a = item.split()[3].filter(ImageFilter.GaussianBlur(2)); im.paste(item.convert("RGB"), (x0, y0), a)
    im.save(out or photo); print("label patched", out or photo)

if __name__ == "__main__":
    st, a = sys.argv[1], sys.argv[2:]
    {"candidates": stage_candidates, "score": stage_score, "select": stage_select, "post": stage_post, "reel": stage_reel,
     "product": stage_product, "label": label_patch}[st](*a)
