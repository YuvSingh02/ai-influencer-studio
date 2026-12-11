"""Identity quality gate: every generated photo is compared with Mira's base photos before it is accepted.

Base photos: base/*.png = the 40 approved v2 training photos (the Mira the owner signed off; same phone-photo
style as new content). Copy them once:  mkdir -p base && cp hf_base/v2/dataset_v2/*.png base/
Calibration (Dec 10, 2026): each approved photo vs the other 39 scores mean 0.546, 5th percentile 0.489, min 0.467.
Check (all must pass):
  1. a face is found and is at least MIN_FACE px wide (scenery-only slides skip the gate)
  2. identity = mean SFace cosine vs the base photos >= threshold
       ID_DATASET = 0.47  training photos: at least as close as the worst approved photo
       ID_CONTENT = 0.45  posts / brand shoots
     (OpenCV's generic same-person threshold for SFace is 0.363; ours is stricter.)
  id_g1 = similarity to the original design face (refs/design_G1.png), reported only.
If a photo fails, the caller regenerates it with a new seed (gate()), up to `tries` times, and keeps the best.
Every decision is appended to qc_log.jsonl so the run can be audited later.

  from qc import check, gate
  r = check("photo.png")                      # {'ok', 'id', 'id_g1', 'face_px', 'reason'}
  path, r = gate(lambda k: make_photo(seed=100 + k), tries=4, min_id=0.38)
"""
import glob, json, os, time
import numpy as np

W = os.environ.get("MIRA_W", "/workspace/influencer")
ONNX = "/workspace/ComfyUI/models/onnx/"
ID_DATASET, ID_CONTENT, MIN_FACE = 0.47, 0.45, 60
_T = {}

def _tools():
    if not _T:
        import cv2
        _T["cv2"] = cv2
        _T["det"] = cv2.FaceDetectorYN.create(ONNX + "face_detection_yunet_2023mar.onnx", "", (320, 320), 0.7)
        _T["rec"] = cv2.FaceRecognizerSF.create(ONNX + "face_recognition_sface_2021dec.onnx", "")
        base = sorted(glob.glob(W + "/base/*.png")); assert base, "put the approved Mira photos in base/ (see top of qc.py)"
        _T["refs"] = [e for e in (_embed(p)[0] for p in base) if e is not None]
        g1 = sorted(glob.glob(W + "/refs/*G1*.png"))
        _T["g1"] = _embed(g1[0])[0] if g1 else None
    return _T

def _embed(path):
    t = _T; cv2, det, rec = t["cv2"], t["det"], t["rec"]
    img = cv2.imread(path); h, w = img.shape[:2]; det.setInputSize((w, h)); _, faces = det.detect(img)
    if faces is None or len(faces) == 0: return None, 0
    f = max(faces, key=lambda r: r[2] * r[3]); return rec.feature(rec.alignCrop(img, f)), int(f[2])

def check(path, min_id=ID_CONTENT):
    t = _tools(); cv2, rec = t["cv2"], t["rec"]
    e, px = _embed(path)
    if e is None: return dict(ok=False, id=None, id_g1=None, face_px=0, reason="no face")
    sim = lambda a, b: float(rec.match(a, b, cv2.FaceRecognizerSF_FR_COSINE))
    s = float(np.mean([sim(e, r) for r in t["refs"]])); g = sim(e, t["g1"]) if t["g1"] is not None else None
    reason = "small face" if px < MIN_FACE else ("not Mira (%.2f < %.2f)" % (s, min_id) if s < min_id else "pass")
    return dict(ok=reason == "pass", id=round(s, 3), id_g1=None if g is None else round(g, 3), face_px=px, reason=reason)

def log(path, r, extra=None):
    with open(W + "/qc_log.jsonl", "a") as f:
        f.write(json.dumps(dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), file=path, **r, **(extra or {}))) + "\n")

def gate(make, tries=4, min_id=ID_CONTENT, tag=""):
    """make(k) -> path of a new photo (k = attempt number, use it to change the seed). Returns (best_path, report)."""
    best = None
    for k in range(int(tries)):
        p = make(k); r = check(p, min_id); log(p, r, dict(tag=tag, attempt=k + 1, min_id=min_id))
        if best is None or (r["id"] or -1) > (best[1]["id"] or -1): best = (p, r)
        print("  QC %s try %d: %s (id %s)" % (tag, k + 1, r["reason"], r["id"]), flush=True)
        if r["ok"]: return p, r
    print("  QC %s: no take passed, best id %s -> REVIEW" % (tag, best[1]["id"]), flush=True)
    return best[0], dict(best[1], ok=False, reason="failed after %d tries: %s" % (tries, best[1]["reason"]))

# ------------------------------------------------------------------ safety gate (clothed, non-explicit content only)
# NudeNet detector (MIT). Any exposed breast / genitalia / buttocks / anus above SAFE_THR -> reject and regenerate.
SAFE_THR = 0.35
UNSAFE = {"FEMALE_BREAST_EXPOSED", "FEMALE_GENITALIA_EXPOSED", "MALE_GENITALIA_EXPOSED", "BUTTOCKS_EXPOSED", "ANUS_EXPOSED"}

_N = {}   # own cache: sharing _T made check() skip loading the face models

def safety(path):
    if "nude" not in _N:
        from nudenet import NudeDetector
        _N["nude"] = NudeDetector()
    hits = [d for d in _N["nude"].detect(path) if d["class"] in UNSAFE and d["score"] >= SAFE_THR]
    r = dict(ok=not hits, reason="safe" if not hits else "unsafe: " + ", ".join("%s %.2f" % (d["class"], d["score"]) for d in hits))
    log(path, dict(r, id=None), dict(tag="safety"))
    return r

if __name__ == "__main__":   # python qc.py img1.png img2.png ...  -> scores
    import sys
    for p in sys.argv[1:]: print(p, check(p))
