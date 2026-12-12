"""Goal 1 benchmark: the same 20 shots for every variant, one change at a time, everything measured.

Metrics per variant (written to bench/<variant>/metrics.json and bench/summary.json):
  face      identity gate (qc.py, vs the 40 approved Mira photos): mean score and pass rate (>= 0.45)
  variety   1 - mean pairwise cosine similarity of DINOv2 image embeddings over the 20 shots (higher = less samey)
  pose      (pose variants only) PCK@0.2: share of body keypoints within 0.2 x torso length of the target skeleton
  sharp     background sharpness: Laplacian variance outside her body (BiRefNet), median over the shots
Expressions, hands and body are judged by eye on bench/<variant>/sheet.jpg (no reliable free tool for these).

  python bench.py poses 40              # build the pose library from free-licence photos (skeletons only)
  python bench.py run A_base            # one variant (see VARIANTS)
  python bench.py summary               # table of all variants run so far
"""
import sys, os, json, glob, random, shutil
_args = sys.argv[1:]; sys.argv = sys.argv[:1]
import numpy as np
import mira3 as m, qc
from mira2 import post, sheet

W = m.W; B = W + "/bench"; PL = W + "/poselib"
V2, REAL, SDA = "mira_v2.safetensors", m.REAL, "zit_sda_v1.safetensors"

# 20 fixed shots: emotion x framing x place x outfit (same for every variant, same seeds)
SHOTS = [
    ("close-up candid photo taken by a friend", "laughing", "a cream knit sweater", "in a busy coffee shop", "warm indoor lamp light", "close"),
    ("front-camera selfie, arm extended", "shy", "a white t-shirt", "in her bedroom", "soft window light", "close"),
    ("full-length photo taken by a friend, her whole body visible from head to feet", "playful", "a denim jacket over a white crew-neck t-shirt and black jeans", "on a city sidewalk", "overcast daylight", "full"),
    ("half-body photo taken by a friend", "surprised", "a striped long-sleeve top", "at a train station", "fluorescent light", "half"),
    ("full-length photo taken by a friend, she walks toward the camera, her whole body visible", "dreamy", "a floral midi tea dress", "in a park in autumn", "golden hour sun", "full"),
    ("close-up candid photo taken by a friend", "serious", "a black turtleneck", "in a bookstore", "warm indoor light", "close"),
    ("half-body mirror selfie, her face visible next to the phone", "soft smile", "a grey hoodie", "in her bedroom", "lamp light", "half"),
    ("full-length photo taken by a friend, her whole body visible", "big smile", "a buttoned beige trench coat over a cream sweater and jeans", "on a beach boardwalk", "bright afternoon sun", "full"),
    ("half-body photo, she sits at a cafe table", "talking", "a white button-up shirt", "on a cafe terrace", "soft overcast daylight", "half"),
    ("close-up photo, she looks over her shoulder at the camera", "playful", "a black leather jacket over a grey crew-neck t-shirt", "on a street at night", "neon street lights", "close"),
    ("full-length photo, she sits on stone steps", "soft smile", "a yellow summer dress", "in an old town", "golden hour sun", "full"),
    ("half-body photo, hand in her hair", "laughing", "a pink cardigan", "in a flower market", "bright daylight", "half"),
    ("full-length photo, she leans against a wall, her whole body visible", "serious", "a navy wool coat over a black turtleneck and a scarf", "on a city street in winter", "cold overcast light", "full"),
    ("close-up candid photo, chin resting on her hand", "dreamy", "a green ribbed top", "in a restaurant", "candle light", "close"),
    ("half-body photo, she walks past the camera", "big smile", "a red knit sweater", "in a supermarket aisle", "flat fluorescent light", "half"),
    ("full-length photo taken from a low angle, her whole body visible", "shy", "a white linen shirt and beige trousers", "on a rooftop terrace", "blue hour", "full"),
    ("half-body photo, she sits on a sofa", "laughing", "an oversized grey sweatshirt", "in a living room", "warm lamp light", "half"),
    ("close-up flash photo at night", "surprised", "a silver satin top with wide straps", "at a bar", "direct phone flash", "close"),
    ("full-length photo, she stretches on a yoga mat", "eyes closed", "a matching grey gym set", "in a gym", "bright even light", "full"),
    ("half-body photo, she holds a bouquet of flowers", "big smile", "a pastel blue sundress", "in a garden", "soft afternoon sun", "half"),
]
SIZE = {"close": (1024, 1280), "half": (1024, 1280), "full": (896, 1344)}
VARIANTS = {   # body LoRAs; face pass is always v2 at 1.0, denoise 0.5 (the identity recipe)
    "A_base":   dict(loras=[(V2, 1.0), (REAL, 0.4)]),
    "B_sda05":  dict(loras=[(V2, 1.0), (REAL, 0.4), (SDA, 0.5)]),
    "B_sda08":  dict(loras=[(V2, 1.0), (REAL, 0.4), (SDA, 0.8)]),
    "C_pose":   dict(loras=[(V2, 1.0), (REAL, 0.4)], pose=0.8),
    "C_posesda": dict(loras=[(V2, 1.0), (REAL, 0.4), (SDA, 0.5)], pose=0.8),
    "C_pose10": dict(loras=[(V2, 1.0), (REAL, 0.4)], pose=1.0),
}

# ------------------------------------------------------------------ pose library (skeletons only, never the person)
POSE_QUERIES = ["woman standing full body street", "woman walking city", "woman sitting steps", "woman leaning wall",
                "woman sitting cafe", "woman hand in hair portrait", "woman looking over shoulder", "woman sitting floor",
                "woman yoga pose", "woman laughing outdoors full body", "woman posing fashion", "woman dancing"]

def _rtm():
    from rtmlib import Wholebody
    return Wholebody(mode="balanced", backend="onnxruntime", device="cuda", to_openpose=False)

# ControlNet pose models expect the OpenPose drawing (18 body points, standard limb colours). Dec 11 test: the
# mmpose/COCO drawing was ignored by the ControlNet (pose match 0.07). COCO-17 -> OpenPose-18 (neck = mid-shoulders).
_C2O = [0, None, 6, 8, 10, 5, 7, 9, 12, 14, 16, 11, 13, 15, 2, 1, 4, 3]
_LIMBS = [(1, 2), (1, 5), (2, 3), (3, 4), (5, 6), (6, 7), (1, 8), (8, 9), (9, 10), (1, 11), (11, 12), (12, 13), (1, 0), (0, 14), (14, 16), (0, 15), (15, 17)]
_COLS = [(255, 0, 0), (255, 85, 0), (255, 170, 0), (255, 255, 0), (170, 255, 0), (85, 255, 0), (0, 255, 0), (0, 255, 85), (0, 255, 170),
         (0, 255, 255), (0, 170, 255), (0, 85, 255), (0, 0, 255), (85, 0, 255), (170, 0, 255), (255, 0, 255), (255, 0, 170), (255, 0, 85)]

def skeleton_img(kp, sc, w, h, thr=0.4):
    import cv2, math
    k, c = kp[0][:17], sc[0][:17]
    op = np.zeros((18, 2)); ok = np.zeros(18, bool)
    for o, ci in enumerate(_C2O):
        if ci is None:
            if c[5] > thr and c[6] > thr: op[o] = (k[5] + k[6]) / 2; ok[o] = True
        elif c[ci] > thr: op[o] = k[ci]; ok[o] = True
    canvas = np.zeros((h, w, 3), np.uint8); sw = max(2, int(min(w, h) / 160))
    for n, (a, b) in enumerate(_LIMBS):
        if not (ok[a] and ok[b]): continue
        (x1, y1), (x2, y2) = op[a], op[b]; mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        L = math.hypot(x1 - x2, y1 - y2); ang = math.degrees(math.atan2(y1 - y2, x1 - x2))
        poly = cv2.ellipse2Poly((int(mx), int(my)), (int(L / 2), sw * 2), int(ang), 0, 360, 1)
        cv2.fillConvexPoly(canvas, poly, [int(v * 0.6) for v in _COLS[n][::-1]])
    for o in range(18):
        if ok[o]: cv2.circle(canvas, (int(op[o][0]), int(op[o][1])), sw * 2, _COLS[o][::-1], -1)
    return canvas

def poses(n=40):
    """Download free-licence (CC0 / public domain) photos of people, keep single-person shots with a clear body,
    save the skeleton (keypoints + a drawn skeleton image). The photo itself is deleted after extraction."""
    import urllib.request, urllib.parse, cv2
    os.makedirs(PL, exist_ok=True); rtm = _rtm(); lib = []; k = 0
    for q in POSE_QUERIES:
        url = "https://api.openverse.org/v1/images/?" + urllib.parse.urlencode(dict(q=q, license="cc0,pdm", category="photograph", aspect_ratio="tall", page_size=20))
        try: res = json.load(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "mira-studio/1.0"}), timeout=40))["results"]
        except Exception as e: print("skip", q, e); continue
        for r in res:
            if len(lib) >= int(n): break
            tmp = "/tmp/pose_src.jpg"
            try: urllib.request.urlretrieve(r["url"], tmp)
            except Exception: continue
            img = cv2.imread(tmp)
            if img is None: continue
            kp, sc = rtm(img)
            if len(kp) != 1: continue                     # exactly one person
            body = sc[0][:17]
            if (body > 0.5).sum() < 13: continue          # clear body
            h, w = img.shape[:2]; k += 1
            np.savez(f"{PL}/p{k:03d}.npz", kp=kp[0], sc=sc[0], w=w, h=h)
            cv2.imwrite(f"{PL}/p{k:03d}.png", skeleton_img(kp, sc, w, h))
            lib.append(dict(id=f"p{k:03d}", query=q, source=r.get("foreign_landing_url"), license=r["license"]))
            os.remove(tmp)
        print(q, len(lib))
    json.dump(lib, open(PL + "/library.json", "w"), indent=1); print("POSES", len(lib))

def pose_for(i, w, h):
    """Skeleton i of the library, resized/letterboxed to (w, h). Returns (image path for ComfyUI, keypoints in that frame)."""
    import cv2
    lib = json.load(open(PL + "/library.json")); pid = lib[i % len(lib)]["id"]
    d = np.load(f"{PL}/{pid}.npz"); kp, sc, sw, sh = d["kp"].copy(), d["sc"], int(d["w"]), int(d["h"])
    s = min(w / sw, h / sh); ox, oy = (w - sw * s) / 2, (h - sh * s) / 2
    kp = kp * s + [ox, oy]
    name = f"pose_{pid}_{w}x{h}.png"; cv2.imwrite(f"{m.INP}/{name}", skeleton_img(kp[None], sc[None], w, h))
    return name, kp, sc, pid

def wf_pose(wf, pose_name, strength):
    """Add Z-Image ControlNet Union 2.1 (pose) to a wf_photo workflow."""
    wf["P1"] = {"class_type": "ModelPatchLoader", "inputs": {"name": "Z-Image-Turbo-Fun-Controlnet-Union-2.1-2602-8steps.safetensors"}}
    wf["P2"] = {"class_type": "LoadImage", "inputs": {"image": pose_name}}
    wf["P3"] = {"class_type": "ZImageFunControlnet", "inputs": {"model": wf["5"]["inputs"]["model"], "model_patch": ["P1", 0], "vae": ["3", 0],
                                                               "strength": strength, "image": ["P2", 0]}}
    wf["5"]["inputs"]["model"] = ["P3", 0]
    return wf

# ------------------------------------------------------------------ metrics
_D = {}
def dino(paths):
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModel
    if not _D:
        _D["p"] = AutoImageProcessor.from_pretrained("facebook/dinov2-small"); _D["m"] = AutoModel.from_pretrained("facebook/dinov2-small").eval()
    with torch.no_grad():
        x = _D["p"](images=[Image.open(p).convert("RGB") for p in paths], return_tensors="pt")
        e = _D["m"](**x).last_hidden_state[:, 0]
    return torch.nn.functional.normalize(e, dim=-1).numpy()

def variety(paths):
    e = dino(paths); s = e @ e.T; n = len(paths)
    return round(float(1 - (s.sum() - n) / (n * (n - 1))), 4)

def bg_sharpness(path, tag):
    import cv2
    from mira4 import person_mask
    img = cv2.imread(path); g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    mk = cv2.dilate((person_mask(path, tag) > 127).astype(np.uint8), np.ones((25, 25), np.uint8))
    lap = cv2.Laplacian(g, cv2.CV_32F)
    return float(lap[mk == 0].var()) if (mk == 0).sum() > 1000 else None

def pck(path, target_kp, target_sc, thr=0.2):
    import cv2
    kp, sc = _rtm()(cv2.imread(path))
    if len(kp) == 0: return 0.0
    i = int(np.argmax([s[:17].mean() for s in sc])); kp, sc = kp[i][:17], sc[i][:17]; t = target_kp[:17]; ts = target_sc[:17]
    torso = np.linalg.norm(((t[5] + t[6]) / 2) - ((t[11] + t[12]) / 2)) + 1e-6
    ok = [(np.linalg.norm(kp[j] - t[j]) < thr * torso) for j in range(17) if ts[j] > 0.5]
    return round(float(np.mean(ok)), 3) if ok else 0.0

# ------------------------------------------------------------------ run one variant
CLOTHED = ", fully clothed, the top fully covers her chest"   # Dec 11 baseline: open jackets with nothing under them

def exposure(path, tag):
    """Share of skin inside the torso (shoulders to hips) - flags missing tops / open jackets. Uses her own face skin colour."""
    import cv2
    from mira4 import _garment_mask
    img = cv2.imread(path); gm, full = _garment_mask(img, path, "exp_" + tag)
    ys = np.where(full.any(1))[0]
    if len(ys) < 50: return None
    t0, h = ys.min(), ys.max() - ys.min(); a, b = t0 + int(0.22 * h), t0 + int(0.45 * h)
    body, cloth = full[a:b] > 0, gm[a:b] > 0
    return round(float(1 - cloth[body].mean()), 3) if body.sum() > 500 else None

def run(name):
    cfg = VARIANTS[name]; d = f"{B}/{name}"; os.makedirs(d, exist_ok=True)
    orig = m.wf_refine
    m.wf_refine = lambda n_, fp, prefix, loras, denoise=0.35, seed=None: orig(n_, fp, prefix, loras, denoise=0.5, seed=seed)
    rows, files, labels = [], [], []
    for i, (sh, emo, o, pl, li, fr) in enumerate(SHOTS):
        w, h = SIZE[fr]; pr = m.p_life(sh, emo, o + CLOTHED, pl, li)
        wf = m.wf_photo(pr, f"infl/bench/{name}_{i:02d}", cfg["loras"], w=w, h=h, seed=9000 + i)
        tk = None
        if cfg.get("pose"):
            pn, tk, ts, pid = pose_for(i, w, h); wf = wf_pose(wf, pn, cfg["pose"])
        dst = f"{d}/{i:02d}.png"
        for t in range(3):   # safety gate: an image with exposed nudity is never kept (regenerate with a new seed)
            if t: wf["9"]["inputs"]["seed"] += 1000
            out = post(wf)[0]; shutil.copy(out, dst)
            sf = qc.safety(dst)
            if sf["ok"]: break
            print("  SAFETY reject", name, i, sf["reason"], flush=True); os.remove(dst)
        if not sf["ok"]: continue
        m.face_detail(dst, pr, [(V2, 1.0)])
        r = qc.check(dst); row = dict(i=i, emo=emo, framing=fr, id=r["id"], face_ok=r["ok"], reason=r["reason"])
        row["sharp"] = bg_sharpness(dst, f"{name}_{i}"); row["torso_skin"] = exposure(dst, f"{name}_{i}")
        if tk is not None: row["pose_pck"] = pck(dst, tk, ts); row["pose_id"] = pid
        rows.append(row); files.append(dst); labels.append("%02d %s %.2f" % (i, emo[:7], r["id"] or 0))
        print("  %s %02d id %s sharp %s pck %s" % (name, i, r["id"], row["sharp"] and round(row["sharp"]), row.get("pose_pck")), flush=True)
    m.wf_refine = orig
    ids = [r["id"] or 0 for r in rows]; sh_ = [r["sharp"] for r in rows if r["sharp"]]
    met = dict(variant=name, face_mean=round(float(np.mean(ids)), 3), face_pass=round(float(np.mean([r["face_ok"] for r in rows])), 2),
               variety=variety(files), exposed=int(sum(1 for r in rows if (r.get("torso_skin") or 0) > 0.45)), sharp_median=round(float(np.median(sh_)), 1) if sh_ else None,
               pose_pck=round(float(np.mean([r["pose_pck"] for r in rows if "pose_pck" in r])), 3) if cfg.get("pose") else None, rows=rows)
    json.dump(met, open(f"{d}/metrics.json", "w"), indent=1)
    sheet(files, f"{d}/sheet.jpg", cols=5, w=240, labels=labels)
    print("RESULT", {k: v for k, v in met.items() if k != "rows"})

def summary():
    out = []
    for f in sorted(glob.glob(B + "/*/metrics.json")):
        x = json.load(open(f)); out.append({k: v for k, v in x.items() if k != "rows"})
    json.dump(out, open(B + "/summary.json", "w"), indent=1)
    for x in out: print(x)

if __name__ == "__main__":
    {"poses": poses, "run": run, "summary": summary}[_args[0]](*_args[1:])
