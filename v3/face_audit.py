"""Face identity audit: how close is every output to Mira's original face?

Score = SFace cosine similarity (OpenCV, Apache-2.0) between the biggest face in each image and Mira's
reference faces in refs/ (v1 design G + v1 dataset photos), averaged.
  >= 0.363  same person (OpenCV's published threshold)      >= 0.50  strong match
Also reports within-set consistency (mean pairwise score) and similarity to the v3 training set.

Run on the GPU box in /workspace/influencer (no ComfyUI needed):
  /venv/main/bin/python face_audit.py
Writes face_audit.json, face_audit.csv and sheets/face_audit_worst.jpg (10 lowest-scoring outputs).
Edit SETS to add folders. Scenery slides and back views have no face and are counted as no_face.
"""
import glob, os, json, subprocess, itertools
import numpy as np

W = "/workspace/influencer"
ONNX = "/workspace/ComfyUI/models/onnx/"

def face_tools():
    import cv2
    det = cv2.FaceDetectorYN.create(ONNX + "face_detection_yunet_2023mar.onnx", "", (320, 320), 0.7)
    rec = cv2.FaceRecognizerSF.create(ONNX + "face_recognition_sface_2021dec.onnx", "")
    return cv2, det, rec

def embed(path, cv2, det, rec):
    img = cv2.imread(path); h, w = img.shape[:2]; det.setInputSize((w, h)); _, faces = det.detect(img)
    if faces is None or len(faces) == 0: return None, 0
    f = max(faces, key=lambda r: r[2] * r[3]); return rec.feature(rec.alignCrop(img, f)), int(f[2])

def sheet(files, out, cols=5, w=220, labels=None):
    from PIL import Image, ImageDraw
    if not files: return
    ims = [Image.open(f).convert("RGB") for f in files]; ims = [i.resize((w, int(w * i.height / i.width))) for i in ims]
    h = max(i.height for i in ims); rows = (len(ims) + cols - 1) // cols
    c = Image.new("RGB", (cols * w, rows * h), (15, 15, 20)); d = ImageDraw.Draw(c)
    for k, im in enumerate(ims):
        x, y = (k % cols) * w, (k // cols) * h; c.paste(im, (x, y))
        if labels: d.rectangle((x, y, x + 60, y + 18), fill=(0, 0, 0)); d.text((x + 4, y + 3), labels[k], fill=(255, 220, 0))
    c.save(out, quality=90)

SETS = {
    "v1 training set": W + "/hf_base/dataset/*.png",             # from HF (root dataset/)
    "v2 training set": W + "/hf_base/v2/dataset_v2/*.png",       # from HF (v2/dataset_v2/)
    "v3 training set (dataset_v3b)": W + "/dataset_v3b/*.png",
    "carousel post1": W + "/posts_v3/post1/[0-9][0-9].jpg", "carousel post2": W + "/posts_v3/post2/[0-9][0-9].jpg",
    "carousel post3": W + "/posts_v3/post3/[0-9][0-9].jpg", "carousel post4": W + "/posts_v3/post4/[0-9][0-9].jpg",
    "catalog try-on (FASHN)": W + "/posts_v4/wear_*/take*.png", "catalog serum (edit model)": W + "/posts_v3/product_*/label*.png",
    "reel frames": "/tmp/rf/*.jpg",
}

if __name__ == "__main__":
    cv2, det, rec = face_tools()
    cos = lambda a, b: float(rec.match(a, b, cv2.FaceRecognizerSF_FR_COSINE))
    refs = [e for e, _ in (embed(p, cv2, det, rec) for p in sorted(glob.glob(W + "/refs/*.png"))) if e is not None]
    assert refs, "put Mira's reference faces in refs/"
    v3 = [e for e, _ in (embed(p, cv2, det, rec) for p in sorted(glob.glob(W + "/dataset_v3b/*.png"))) if e is not None]
    os.makedirs("/tmp/rf", exist_ok=True)
    for mp4 in glob.glob(W + "/reels_v3/*.mp4"):   # one frame every 2 s
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", mp4, "-vf", "fps=0.5",
                        "/tmp/rf/%s_%%02d.jpg" % os.path.splitext(os.path.basename(mp4))[0]])
    rows, report, worst = [], {}, []
    for name, pat in SETS.items():
        sc, embs, nof, s3 = [], [], 0, []
        for p in sorted(glob.glob(pat)):
            e, size = embed(p, cv2, det, rec)
            if e is None: nof += 1; continue
            s = float(np.mean([cos(e, r) for r in refs])); sc.append(s); embs.append(e)
            if v3: s3.append(float(np.mean([cos(e, r) for r in v3])))
            rows.append((name, p, round(s, 3), size))
            if "training" not in name: worst.append((s, p))
        if not sc: continue
        pair = [cos(a, b) for a, b in itertools.combinations(embs, 2)]
        report[name] = dict(n=len(sc), no_face=nof, mean=round(float(np.mean(sc)), 3), min=round(min(sc), 3), max=round(max(sc), 3),
                            same_person_pct=round(100 * float(np.mean([s >= 0.363 for s in sc]))),
                            strong_pct=round(100 * float(np.mean([s >= 0.5 for s in sc]))),
                            within_set=round(float(np.mean(pair)), 3) if pair else None,
                            vs_v3_set=round(float(np.mean(s3)), 3) if s3 else None)
    json.dump(report, open(W + "/face_audit.json", "w"), indent=1)
    open(W + "/face_audit.csv", "w").write("set,file,score,face_px\n" + "".join("%s,%s,%s,%s\n" % r for r in rows))
    worst = sorted(worst)[:10]
    sheet([p for _, p in worst], W + "/sheets/face_audit_worst.jpg", labels=["%.2f" % s for s, _ in worst])
    for k, v in report.items():
        print(k.ljust(32), "n=%-3d vs Mira=%.2f  min=%.2f  same-person=%3d%%  within-set=%s  vs v3 set=%s"
              % (v["n"], v["mean"], v["min"], v["same_person_pct"], v["within_set"], v["vs_v3_set"]))
