"""STATUS: SHELVED (Dec 10, 2026). Owner decision: keep backgrounds AI-generated for now; real-location composites
looked pasted in (light/pose/scale). Code kept for later research. Test results: docs/AUDIT_face_identity.md.

Real locations: every Mira photo is placed into a REAL photo of the place (no AI-generated, blurred backgrounds).

1. fetch: download real location photos with a free licence (CC0 / public domain only, via the Openverse API,
   mostly Wikimedia Commons) into scenes/<category>/ with their source and licence in scenes/credits.json.
2. place: the edit model (Qwen-Image-Edit 2511) puts Mira (from a gated photo of her) into the real photo, matching
   light and size; then the Mira face pass; then the quality gate (face vs approved Mira, background sharpness).

  python scenes.py fetch cafe 6                       # 6 real cafe photos -> scenes/cafe/
  python scenes.py fetch all 4                        # 4 per category in CATEGORIES
  python scenes.py place scenes/cafe/01.jpg mira.png "sitting at a table with a coffee, laughing"
Gate on top of qc.py: background sharpness of the result must be >= SHARP_MIN x the real photo's (same region).
"""
import os, sys, json, glob, shutil, urllib.request, urllib.parse
W = os.environ.get("MIRA_W", "/workspace/influencer"); SC = W + "/scenes"
SHARP_MIN = 0.6
CATEGORIES = {   # category -> Openverse search (CC0 / public domain only)
    "bedroom": "bedroom interior", "living_room": "living room interior", "bathroom": "bathroom interior",
    "cafe": "cafe interior", "restaurant": "restaurant interior", "bar": "bar interior night", "club": "nightclub dance floor lights",
    "gym": "gym interior", "office": "modern office interior", "street": "city street sidewalk", "old_town": "old town alley",
    "beach": "beach shore", "mountain": "mountain trail view", "hills": "green hills landscape", "grass": "grass field park",
    "garden": "flower garden", "rooftop": "rooftop terrace city view", "train_station": "train station platform",
}

def fetch(cat, n=4):
    cats = CATEGORIES if cat == "all" else {cat: CATEGORIES.get(cat, cat.replace("_", " "))}
    cred_p = SC + "/credits.json"; os.makedirs(SC, exist_ok=True)
    cred = json.load(open(cred_p)) if os.path.exists(cred_p) else {}
    for c, q in cats.items():
        d = f"{SC}/{c}"; os.makedirs(d, exist_ok=True); have = len(glob.glob(d + "/*.jpg"))
        url = "https://api.openverse.org/v1/images/?" + urllib.parse.urlencode(dict(q=q, license="cc0,pdm", category="photograph", aspect_ratio="tall", page_size=20, size="large"))
        res = []
        for _ in range(3):   # Openverse sometimes answers 504: retry
            try:
                res = json.load(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "mira-studio/1.0"}), timeout=40))["results"]; break
            except Exception as e:
                print("openverse retry", c, e); import time; time.sleep(5)
        k = have
        for r in res:
            if k >= have + int(n): break
            if min(r.get("width") or 0, r.get("height") or 0) < 1000: continue
            dst = f"{d}/{k + 1:02d}.jpg"
            try:
                urllib.request.urlretrieve(r["url"], dst)
                from PIL import Image
                im = Image.open(dst).convert("RGB"); im.save(dst, quality=95)
            except Exception as e:
                print("skip", r["url"][:80], e); continue
            cred[os.path.relpath(dst, SC)] = dict(source=r.get("foreign_landing_url") or r["url"], creator=r.get("creator"), license=r["license"], title=r.get("title"))
            k += 1
        print(c, k - have, "new")
    json.dump(cred, open(cred_p, "w"), indent=1)

def sharpness(img_bgr, box=None):
    """Variance of the Laplacian (higher = sharper) on the region outside `box` (the person)."""
    import cv2, numpy as np
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32); lap = cv2.Laplacian(g, cv2.CV_32F)
    m = np.ones(g.shape, bool)
    if box is not None: x0, y0, x1, y1 = box; m[y0:y1, x0:x1] = False
    return float(lap[m].var())

PLACE = ("Put the woman from picture 2 into the place in picture 1: {action}. She is the same woman as in picture 2: same face, "
         "same hair, same body shape and same clothes. Keep picture 1 exactly: same background, objects, perspective, focus and "
         "sharpness, nothing blurred. Correct size for the camera distance, feet on the floor, light and shadows on her match the "
         "scene. Candid iPhone photo, everything in focus.")

def place(scene, mira_img, action="standing naturally, looking at the camera with a soft smile", out=None, tries=4):
    """Returns (path, report). The scene photo is never changed; the result is gated (face + background sharpness)."""
    sys.argv = sys.argv[:1]
    import cv2, mira3 as m, qc
    from mira4 import wf_edit
    from mira2 import post
    from PIL import Image
    im = Image.open(scene).convert("RGB"); s = (1024 * 1344 / (im.width * im.height)) ** 0.5
    w, h = int(im.width * s) // 16 * 16, int(im.height * s) // 16 * 16
    tag = os.path.splitext(os.path.basename(scene))[0] + "_" + os.path.basename(os.path.dirname(scene))
    shutil.copy(scene, f"{m.INP}/sc_{tag}.jpg"); shutil.copy(mira_img, f"{m.INP}/mi_{tag}.png")
    ref = cv2.resize(cv2.imread(scene), (w, h))
    face_loras = [("mira_v2.safetensors", 1.0)]
    pr = f"{m.TRIGGER}, {m.AGE}, {m.SIGN}, {action}. {m.PHONE}"

    def attempt(k):
        o = post(wf_edit(PLACE.format(action=action), [f"sc_{tag}.jpg", f"mi_{tag}.png"], f"infl/scene/{tag}_{k}", w, h, seed=900 + k))[0]
        m.face_detail(o, pr, face_loras); return o

    def check_all(k):
        o = attempt(k); r = qc.check(o)
        img = cv2.imread(o); d = qc._T["det"]; d.setInputSize((img.shape[1], img.shape[0])); _, f = d.detect(img)
        box = None
        if f is not None and len(f):
            x, y, fw, fh = [int(v) for v in max(f, key=lambda z: z[2] * z[3])[:4]]
            box = (max(0, x - 2 * fw), max(0, y - fh), min(img.shape[1], x + 3 * fw), img.shape[0])   # face + body below it
        sr = sharpness(img, box) / max(1e-6, sharpness(ref, box))
        r["bg_sharp"] = round(sr, 2)
        if r["ok"] and sr < SHARP_MIN: r["ok"] = False; r["reason"] = "background blurred (%.2f of real)" % sr
        qc.log(o, r, dict(tag="scene_" + tag, attempt=k + 1))
        print("  SCENE %s try %d: %s id %s sharp %.2f" % (tag, k + 1, r["reason"], r["id"], sr), flush=True)
        return o, r

    best = None
    for k in range(int(tries)):
        o, r = check_all(k)
        if best is None or (r["ok"], r["id"] or 0) > (best[1]["ok"], best[1]["id"] or 0): best = (o, r)
        if r["ok"]: break
    if out: shutil.copy(best[0], out)
    return (out or best[0]), best[1]

# ------------------------------------------------------------------ composite method (default): background pixels stay 100 % real
# place() above asks the edit model to keep the photo, but it repaints it (tested Dec 10: invented a new street).
# compose(): generate Mira (gated) -> cut her out (BiRefNet, MIT, built into ComfyUI) -> colour-match -> paste into the
# untouched real photo -> harmonise only her + a thin edge with a low-denoise pass -> paste back inside her mask.
def wf_cutout(img_name, prefix):
    return {"1": {"class_type": "LoadImage", "inputs": {"image": img_name}},
            "2": {"class_type": "LoadBackgroundRemovalModel", "inputs": {"bg_removal_name": "birefnet.safetensors"}},
            "3": {"class_type": "RemoveBackground", "inputs": {"bg_removal_model": ["2", 0], "image": ["1", 0]}},
            "4": {"class_type": "MaskToImage", "inputs": {"mask": ["3", 0]}},
            "5": {"class_type": "SaveImage", "inputs": {"images": ["4", 0], "filename_prefix": prefix}}}

FRAMING = {   # person height as a share of the photo height, and where her feet / bottom edge sit
    "full": dict(h=0.80, bottom=0.97),    # whole body, feet near the bottom like a friend's photo from 3-4 m
    "knees": dict(h=0.92, bottom=1.02),   # knees-up (tested Dec 10: 1.25 made her fill the whole frame, too close)
    "half": dict(h=1.15, bottom=1.20),    # waist-up
}

def _match_colour(person, scene_region, mask, strength=0.6):
    import cv2, numpy as np
    p = cv2.cvtColor(person, cv2.COLOR_BGR2LAB).astype(np.float32); s = cv2.cvtColor(scene_region, cv2.COLOR_BGR2LAB).astype(np.float32)
    m = mask > 127
    for c in range(3):
        pm, ps = p[..., c][m].mean(), p[..., c][m].std() + 1e-6; sm, ss = s[..., c].mean(), s[..., c].std() + 1e-6
        t = (p[..., c] - pm) * (1 + strength * (ss / ps - 1)) + pm + strength * (sm - pm)
        p[..., c] = np.where(m, t, p[..., c])
    return cv2.cvtColor(np.clip(p, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)

RELIGHT = ("Relight the woman so she looks photographed in this exact place: light direction, colour and softness of the "
           "scene on her skin, hair and clothes, natural soft shadows on her and a contact shadow on the ground, edges blended so "
           "it is one real iPhone photo. Do not change her face, hair, body, clothes or pose. Do not change the background.")

def describe_light(img):
    """Plain words for the photo's light, used in Mira's prompt so she is lit like the scene."""
    import cv2, numpy as np
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32); L, B = lab[..., 0].mean(), lab[..., 2].mean() - 128
    h, w = img.shape[:2]; left, right = lab[:, : w // 3, 0].mean(), lab[:, 2 * w // 3:, 0].mean()
    tone = "warm golden" if B > 12 else ("warm" if B > 5 else ("cool bluish" if B < -5 else "neutral"))
    level = "bright" if L > 150 else ("dim evening" if L < 90 else "soft")
    side = "from the left" if left - right > 12 else ("from the right" if right - left > 12 else "from the front")
    return f"{level} {tone} light {side}"

def compose(scene, action, outfit, framing="full", x_pos=0.5, emo="soft smile", tries=4, out=None):
    """Mira in a REAL photo. Background pixels are never regenerated. Returns (path, report)."""
    sys.argv = sys.argv[:1]
    import cv2, numpy as np, mira3 as m, qc
    from mira2 import post
    cfg = json.load(open(W + "/v31_settings.json")) if os.path.exists(W + "/v31_settings.json") else {}
    body = [tuple(x) for x in cfg.get("body", [["mira_v2.safetensors", 1.0], [m.REAL, 0.4]])]
    face = [tuple(x) for x in cfg.get("face", [["mira_v2.safetensors", 1.0]])]
    sc = cv2.imread(scene); H, Wd = sc.shape[:2]; s = 1600 / max(H, Wd); sc = cv2.resize(sc, (int(Wd * s), int(H * s))); H, Wd = sc.shape[:2]
    light = describe_light(sc)     # light like the real photo (warm/cool, bright/dim, from which side)
    shot = {"full": "full-length photo, her whole body visible from head to toe including both shoes, small in the frame with space above her head",
            "knees": "photo from the knees up", "half": "waist-up photo"}[framing]
    pr = f"{m.TRIGGER}, {m.AGE} {m.BODY}, {m.SIGN}, {shot}, {action}, {m.EMOTIONS.get(emo, emo)}, wearing {outfit}, standing in front of a plain light grey wall, {light}. {m.PHONE}"
    tag = os.path.splitext(os.path.basename(scene))[0] + "_" + os.path.basename(os.path.dirname(scene)); F = FRAMING[framing]

    def attempt(k):
        src = post(m.wf_photo(pr, f"infl/comp/{tag}_src{k}", body, w=768, h=1536, seed=5100 + k))[0]
        m.face_detail(src, pr, face)
        shutil.copy(src, f"{m.INP}/cut_{tag}_{k}.png")
        mask_p = post(wf_cutout(f"cut_{tag}_{k}.png", f"infl/comp/{tag}_mask{k}"))[0]
        p = cv2.imread(src); mk = cv2.cvtColor(cv2.imread(mask_p), cv2.COLOR_BGR2GRAY)
        ys, xs = np.where(mk > 127); y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
        Fk = FRAMING["knees"] if (framing == "full" and y1 >= mk.shape[0] - 4) else F   # feet cut off -> frame from the knees, never float
        p, mk = p[y0:y1 + 1, x0:x1 + 1], mk[y0:y1 + 1, x0:x1 + 1]
        sc_h = int(H * Fk["h"]); sc_w = int(p.shape[1] * sc_h / p.shape[0])
        p = cv2.resize(p, (sc_w, sc_h), interpolation=cv2.INTER_AREA); mk = cv2.resize(mk, (sc_w, sc_h))
        top = int(H * Fk["bottom"]) - sc_h; left = int(Wd * x_pos - sc_w / 2)
        comp = sc.copy(); full_m = np.zeros((H, Wd), np.uint8)
        # paste inside the frame only
        ty0, tx0 = max(0, top), max(0, left); ty1, tx1 = min(H, top + sc_h), min(Wd, left + sc_w)
        pp, mm = p[ty0 - top:ty1 - top, tx0 - left:tx1 - left], mk[ty0 - top:ty1 - top, tx0 - left:tx1 - left]
        pp = _match_colour(pp, comp[ty0:ty1, tx0:tx1], mm)
        a = cv2.GaussianBlur(mm, (5, 5), 0).astype(np.float32)[..., None] / 255
        comp[ty0:ty1, tx0:tx1] = (pp * a + comp[ty0:ty1, tx0:tx1] * (1 - a)).astype(np.uint8); full_m[ty0:ty1, tx0:tx1] = mm
        # soft contact shadow under the feet (full-length only)
        if Fk is FRAMING["full"]:
            sh = np.zeros((H, Wd), np.float32); cx = int(Wd * x_pos); fy = min(H - 1, top + sc_h - 2)
            cv2.ellipse(sh, (cx, fy), (int(sc_w * 0.45), max(4, int(sc_h * 0.02))), 0, 0, 360, 0.35, -1)
            sh = cv2.GaussianBlur(sh, (0, 0), sc_w * 0.06) * (1 - full_m / 255.0)
            comp = (comp * (1 - sh[..., None])).astype(np.uint8)
        # relight: the edit model makes her light, shadows and edges match the place; then every pixel outside her
        # (plus a ring for her shadow) is put back from the real photo, so the background stays 100 % real and sharp
        cp = f"{m.W}/comp/{tag}_{k}.png"; os.makedirs(os.path.dirname(cp), exist_ok=True); cv2.imwrite(cp, comp)
        from mira4 import wf_edit
        hw, hh = (Wd // 16) * 16, (H // 16) * 16; cv2.imwrite(f"{m.INP}/rl_{tag}_{k}.png", cv2.resize(comp, (hw, hh)))
        rl = cv2.resize(cv2.imread(post(wf_edit(RELIGHT, [f"rl_{tag}_{k}.png"], f"infl/comp/{tag}_rl{k}", hw, hh, seed=88 + k))[0]), (Wd, H))
        ring = cv2.dilate(full_m, np.ones((25, 25), np.uint8)); low = np.zeros_like(ring); low[min(H - 1, top + int(sc_h * 0.85)):, :] = 1
        keep = np.maximum(full_m, ring * low)                       # her + the floor right under her (shadow)
        dm = cv2.GaussianBlur(keep, (21, 21), 0).astype(np.float32)[..., None] / 255
        final = (rl * dm + sc * (1 - dm)).astype(np.uint8); cv2.imwrite(cp, final)
        m.face_detail(cp, pr, face)
        return cp

    p, r = qc.gate(attempt, tries=tries, min_id=qc.ID_CONTENT, tag="comp_" + tag)
    if out: shutil.copy(p, out)
    return (out or p), r

if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "fetch": fetch(a[1], int(a[2]) if len(a) > 2 else 4)
    elif a[0] == "place": print(place(a[1], a[2], *(a[3:4] or [])))
    elif a[0] == "compose": print(compose(a[1], a[2], a[3], *(a[4:5] or [])))
