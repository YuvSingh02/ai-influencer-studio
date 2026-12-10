"""Mira v4: brand shoots = v3 character LoRA + Qwen-Image-Edit 2509 (dress try-on, product in hand, product reels).
v4 can also do everything v3 does (it imports v3). Client photos/outputs stay private: never commit them to GitHub.

Run on the GPU box in /workspace/influencer (next to inf.py, mira2.py, mira3.py); setup with v3/setup_v3.sh:
  /venv/main/bin/python mira4.py product dress   client/dress.jpg "mirror selfie in her bedroom, warm lamp light"
  /venv/main/bin/python mira4.py product product client/spf.jpg   "front-camera selfie on a sunny beach" reel
  /venv/main/bin/python mira4.py label posts_v3/product_x/take1.png client/spf.jpg 410,620,560,900
  # exact garment try-on (FASHN VTON v1.5 + refine + face detail), best for clothing/swimwear:
  /venv/main/bin/python mira4.py wear one-pieces client/swim.jpg "on a beach boardwalk, bright afternoon sun" "a burgundy ribbed one-piece swimsuit"
"""
import os, sys, shutil, subprocess
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mira3 import *          # v3 character, emotions, face_detail, PHONE, BODY ...
from inf import wf_edit as _wf_edit_2509      # Qwen-Image-Edit 2509 (multi-image edit)

def wf_edit(prompt, images, prefix, w=1024, h=1280, seed=None):
    """Use Qwen-Image-Edit 2511 (better face consistency) + its 4-step Lightning LoRA when installed; else 2509."""
    wf = _wf_edit_2509(prompt, images, prefix, w, h, seed)
    if os.path.exists(f"{CU}/models/diffusion_models/qwen_image_edit_2511_bf16.safetensors"):
        wf["1"]["inputs"]["unet_name"] = "qwen_image_edit_2511_bf16.safetensors"
        wf["2"]["inputs"]["lora_name"] = "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors"
        wf["9"]["inputs"]["steps"] = 4
    return wf

def free_vram():
    """Ask ComfyUI to unload its models so another GPU process (FASHN) has room."""
    import urllib.request, json as _j
    try:
        urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:18188/free", data=_j.dumps({"unload_models": True, "free_memory": True}).encode(),
                                                      headers={"Content-Type": "application/json"}), timeout=30)
    except Exception as e:
        print("free_vram:", e)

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

# ------------------------------------------------------------------ garment try-on with FASHN VTON v1.5 (exact garment, commercial-safe)
WEAR_BASE = {   # what Mira wears in the base shot: same garment type, plain, so the try-on has the right shape to replace
    "tops": "a plain fitted white tank top and blue jeans",
    "bottoms": "a plain fitted white t-shirt and plain black trousers",
    "one-pieces": "a plain fitted black one-piece swimsuit",
    "dress": "a plain fitted black knee-length slip dress",
}
FASHN_PY = "/workspace/fashn_venv/bin/python"
WEAR_SHOTS = [   # one per take, so a shoot has variety like a real catalog / Instagram set (FASHN needs the garment area visible)
    "full-length photo taken by a friend from 4 meters away, her whole body visible from head to feet",
    "full-length photo taken by a friend, she walks toward the camera mid-step, her whole body visible from head to feet",
    "photo from the knees up taken by a friend, she stands relaxed with one hand in her hair, body turned slightly to the side",
    "full-length photo taken by a friend, she leans against a wall with her weight on one leg, her whole body visible",
    "photo from the knees up taken by a friend, she looks to the side and laughs, hands relaxed",
]

def stage_wear(category, garment_img, scene, desc, takes=3, emo="soft smile", ptype="model", shot="vary", first=0):
    """Put a client's exact garment on Mira.
    category: tops | bottoms | one-pieces | dress (dress = one-pieces with a dress base shot)
    garment_img: client product photo (on-model or flat-lay; set ptype).  scene: 'on a beach boardwalk, bright afternoon sun'
    desc: short garment description for the refine pass, e.g. 'a burgundy ribbed one-piece swimsuit'.
    Steps: base Mira photo -> FASHN try-on (576x864, exact garment) -> upscale + low-denoise refine with Mira LoRA -> face_detail.
    Output: posts_v4/wear_<name>/takeN.png + a review sheet."""
    cat = "one-pieces" if category == "dress" else category
    tag = os.path.splitext(os.path.basename(garment_img))[0]; d = f"{W}/posts_v4/wear_{tag}"; os.makedirs(d, exist_ok=True)
    lora = LORA_V3 if os.path.exists(f"{CU}/models/loras/{LORA_V3}") else LORA_V2
    ref_p = f"{TRIGGER}, {AGE} {BODY}, {SIGN}, {EMOTIONS.get(emo, emo)}, wearing {desc}, {scene}. {PHONE}"
    from PIL import Image
    files = []
    for t in range(int(first), int(first) + int(takes)):
        sh = WEAR_SHOTS[t % len(WEAR_SHOTS)] if shot == "vary" else shot
        base_p = f"{TRIGGER}, {AGE} {BODY}, {SIGN}, {sh}, {EMOTIONS.get(emo, emo)}, wearing {WEAR_BASE[category]}, {scene}. {PHONE}"
        base = post(wf_photo(base_p, f"infl/wear/{tag}_base{t}", [(lora, 0.55), (REAL, 0.35)], w=896, h=1344, seed=4200 + t))[0]
        face_detail(base, base_p, [(lora, 1.0)])
        raw = f"{d}/raw{t+1}.png"; free_vram()
        subprocess.run([FASHN_PY, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vton_run.py"),
                        base, garment_img, cat, ptype, raw, str(7 + t)], check=True,
                       env={**os.environ, "HF_HOME": "/workspace/hf_cache", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
        im = Image.open(raw).convert("RGB"); s = 1536 / im.height
        name = f"wear_{tag}_{t}.png"; im.resize((int(im.width * s) // 16 * 16, 1536), Image.LANCZOS).save(f"{INP}/{name}")
        ref = post(wf_refine(name, ref_p, f"infl/wear/{tag}_ref{t}", [(lora, 0.5), (REAL, 0.35)], denoise=0.3, seed=5 + t))[0]
        out = f"{d}/take{t+1}.png"; shutil.copy(ref, out); face_detail(out, ref_p, [(lora, 1.0)]); files.append(out)
    sheet(files + [garment_img], f"{W}/sheets/wear_{tag}.jpg", cols=len(files) + 1, w=300,
          labels=[f"take{i+1}" for i in range(len(files))] + ["client item"])
    print("WEAR takes ->", d)
    return files

def label_patch(photo, product_img, box, out=None):
    """Paste the client's real product photo (exact label) onto a box x0,y0,x1,y1 in the photo, with soft edges.
    Use when the generated label text is garbled. box comes from looking at the take sheet."""
    from PIL import Image, ImageFilter
    x0, y0, x1, y1 = [int(v) for v in str(box).split(",")]
    im = Image.open(photo).convert("RGB"); item = Image.open(product_img).convert("RGBA").resize((x1 - x0, y1 - y0), Image.LANCZOS)
    a = item.split()[3].filter(ImageFilter.GaussianBlur(2)); im.paste(item.convert("RGB"), (x0, y0), a)
    im.save(out or photo); print("label patched", out or photo)

def label_auto(photo, product_img, out=None, pad=1.0):
    """Exact-label fix for a product held in hand (bottle, tube, jar), no manual box:
    1) cut the real product out of its plain/white background, 2) find the generated product in the photo by the
    product's own colour, 3) paste the real product over it at the same height, 4) put her fingers back on top
    (skin mask), 5) match brightness and add a soft edge. Use on product takes whose label text is garbled."""
    import cv2, numpy as np
    img = cv2.imread(photo); prod = cv2.imread(product_img, cv2.IMREAD_UNCHANGED)
    if prod.shape[2] == 4: a = prod[:, :, 3]; prod = prod[:, :, :3]
    else: a = (cv2.cvtColor(prod, cv2.COLOR_BGR2GRAY) < 235).astype(np.uint8) * 255   # not-white = product
    a = cv2.morphologyEx(a, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, lab, st_, _ = cv2.connectedComponentsWithStats((a > 0).astype(np.uint8))
    k = 1 + int(np.argmax(st_[1:, cv2.CC_STAT_AREA])); x, y, w, h = st_[k, :4]
    prod, a = prod[y:y + h, x:x + w], ((lab[y:y + h, x:x + w] == k) * 255).astype(np.uint8)
    # product colour -> where is the generated product in the photo
    hsv_p = cv2.cvtColor(prod, cv2.COLOR_BGR2HSV)[a > 0]
    hsv_p = hsv_p[hsv_p[:, 1] > 80] if (hsv_p[:, 1] > 80).sum() > 100 else hsv_p     # the coloured part (not white cap/label)
    hue = int(np.median(hsv_p[:, 0])); sat = int(np.median(hsv_p[:, 1])); val = int(np.median(hsv_p[:, 2]))
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    dh = np.minimum(abs(hsv[:, :, 0].astype(int) - hue), 180 - abs(hsv[:, :, 0].astype(int) - hue))
    # strict: skin and hair share warm hues, so demand the product's high saturation and similar brightness
    m = ((dh < 7) & (hsv[:, :, 1] > max(110, sat * 0.75)) & (abs(hsv[:, :, 2].astype(int) - val) < 70)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    n, lab2, st2, _ = cv2.connectedComponentsWithStats(m)
    if n < 2: print("label_auto: product not found"); return photo
    ok = [i for i in range(1, n) if st2[i, cv2.CC_STAT_AREA] < 0.12 * m.size and st2[i, 3] > st2[i, 2] * 0.8]   # small, upright
    if not ok: print("label_auto: product not found"); return photo
    k2 = max(ok, key=lambda i: st2[i, cv2.CC_STAT_AREA]); bx, by, bw, bh = st2[k2, :4]
    # the coloured body is usually below a cap/pump: scale so the coloured part of the real product matches bh
    hp = cv2.cvtColor(prod, cv2.COLOR_BGR2HSV); dhp = np.minimum(abs(hp[:, :, 0].astype(int) - hue), 180 - abs(hp[:, :, 0].astype(int) - hue))
    rows = np.where(((dhp < 7) & (hp[:, :, 1] > max(110, sat * 0.75)) & (a > 0)).any(1))[0]
    body_h = (rows[-1] - rows[0] + 1) if len(rows) else h; s = bh / body_h * float(pad)
    P = cv2.resize(prod, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA); A = cv2.resize(a, (P.shape[1], P.shape[0]))
    top = int(by - (rows[0] if len(rows) else 0) * s); left = int(bx + bw / 2 - P.shape[1] / 2)
    H, W_ = img.shape[:2]; x0, y0 = max(0, left), max(0, top); x1, y1 = min(W_, left + P.shape[1]), min(H, top + P.shape[0])
    P, A = P[y0 - top:y1 - top, x0 - left:x1 - left], A[y0 - top:y1 - top, x0 - left:x1 - left]
    roi = img[y0:y1, x0:x1]
    # brightness match to the generated product (keeps the scene lighting)
    gen = roi[m[y0:y1, x0:x1] > 0]
    if len(gen) > 50:
        g = np.clip(gen.mean() / max(1.0, P[A > 0].mean()), 0.6, 1.4); P = np.clip(P.astype(np.float32) * g, 0, 255).astype(np.uint8)
    # fingers in front: skin pixels of the photo stay on top
    ycc = cv2.cvtColor(roi, cv2.COLOR_BGR2YCrCb)
    skin = ((ycc[:, :, 1] > 135) & (ycc[:, :, 1] < 180) & (ycc[:, :, 2] > 85) & (ycc[:, :, 2] < 135)).astype(np.uint8)
    comp = (lab2 == k2).astype(np.uint8); cs, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(comp); cv2.drawContours(filled, cs, -1, 1, -1)          # fill holes (glass highlights)
    skin = skin & (1 - filled[y0:y1, x0:x1])     # amber/brown glass also passes the skin test: product pixels are not fingers
    skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    alpha = (A.astype(np.float32) / 255) * (1 - skin.astype(np.float32))
    alpha = cv2.GaussianBlur(alpha, (5, 5), 0)[:, :, None]
    img[y0:y1, x0:x1] = (P * alpha + roi * (1 - alpha)).astype(np.uint8)
    cv2.imwrite(out or photo, img); print("label_auto", out or photo, "box", (bx, by, bw, bh)); return out or photo

if __name__ == "__main__":
    st, a = sys.argv[1], sys.argv[2:]
    {"product": stage_product, "wear": stage_wear, "label": label_patch, "label_auto": label_auto}[st](*a)
