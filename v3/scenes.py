"""Real locations: every Mira photo is placed into a REAL photo of the place (no AI-generated, blurred backgrounds).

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
        url = "https://api.openverse.org/v1/images/?" + urllib.parse.urlencode(dict(q=q, license="cc0,pdm", page_size=20, size="large"))
        res = json.load(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "mira-studio/1.0"}), timeout=30))["results"]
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

if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "fetch": fetch(a[1], int(a[2]) if len(a) > 2 else 4)
    elif a[0] == "place": print(place(a[1], a[2], *(a[3:4] or [])))
