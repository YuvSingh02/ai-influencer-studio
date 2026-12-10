"""v3.1 dataset with identity locked by the quality gate (qc.py).

dataset_v31/ = v2's 40 training photos (all pass as Mira, the identity anchor)
             + new photos for what v3 adds (11 emotions, full-length, everyday outfits), each regenerated until it
               passes qc (>= 0.40 vs Mira's base photos), max TRIES attempts; failures are dropped, not kept.
Then: look at sheets/v31_new_*.jpg, reject bad ones (hands, body, outfit) with `reject`, and train train_photo_v31.yaml.

  python build_v31.py make 48                 # 48 new gated photos -> v31_new/ + review sheets
  python build_v31.py reject "n03,n17"        # drop by id
  python build_v31.py assemble                # dataset_v31/ = v2 anchor + kept new photos, with captions
Settings (BODY_LORAS / FACE_LORAS / FACE_DENOISE) come from the qc_exp.py test (best identity pass rate).
"""
import sys, os, json, random, shutil, glob
sys.argv, _args = sys.argv[:1], sys.argv[1:]
import mira3 as m, qc
from mira2 import post, sheet

W = m.W; NEW = W + "/v31_new"; OUT = W + "/dataset_v31"
ANCHOR = W + "/hf_base/v2/dataset_v2"          # v2 training photos + captions from Hugging Face
CFG = json.load(open(W + "/v31_settings.json")) if os.path.exists(W + "/v31_settings.json") else {}
BODY_LORAS = [tuple(x) for x in CFG.get("body", [["mira_v2.safetensors", 1.0], [m.REAL, 0.4]])]
FACE_LORAS = [tuple(x) for x in CFG.get("face", [["mira_v2.safetensors", 1.0]])]
FACE_DENOISE = CFG.get("denoise", 0.5); TRIES = CFG.get("tries", 4)

_orig = m.wf_refine
m.wf_refine = lambda name, fp, prefix, loras, denoise=0.35, seed=None: _orig(name, fp, prefix, loras, denoise=FACE_DENOISE, seed=seed)

SHOTS = [("close-up candid photo taken by a friend", "close-up", 1024, 1280),
         ("front-camera selfie, arm extended", "close-up", 1024, 1280),
         ("half-body photo taken by a friend", "half-body", 1024, 1280),
         ("half-body mirror selfie, her face visible next to the phone", "half-body", 1024, 1280),
         ("full-length photo taken by a friend from 4 meters away, her whole body visible from head to feet", "full-length", 896, 1344),
         ("full-length photo taken by a friend, she walks toward the camera, her whole body visible from head to feet", "full-length", 896, 1344)]
OUTFITS = ["a chunky oatmeal knit sweater and straight blue jeans", "a grey hooded sweatshirt and black leggings", "a long camel wool coat over a black turtleneck",
           "a navy and white striped long-sleeve top and white jeans", "an oversized denim jacket over a white t-shirt and black jeans",
           "a floral midi tea dress with short sleeves and a high round neckline", "a black wool blazer over a white t-shirt and black trousers",
           "a beige trench coat over a cream knit sweater", "a loose white linen shirt and beige linen trousers", "a green ribbed turtleneck sweater and a brown corduroy skirt",
           "a pastel pink hoodie and grey joggers", "a white button-up shirt tucked into high-waisted jeans"]
PLACES = [("in a busy coffee shop", "warm indoor lamp light"), ("on a city sidewalk", "soft overcast daylight"), ("in a park in autumn", "golden hour sun"),
          ("in her bedroom", "mixed window and lamp light"), ("at a train station", "cool fluorescent light"), ("in a bookstore", "warm indoor light"),
          ("on a beach boardwalk", "bright afternoon sun"), ("in a supermarket aisle", "flat fluorescent light")]

def make(n=48, seed=31):
    rnd = random.Random(seed); os.makedirs(NEW, exist_ok=True); meta = {}
    emos = list(m.EMOTIONS)
    for i in range(int(n)):
        sh, crop, w, h = SHOTS[i % len(SHOTS)]; emo = emos[i % len(emos)]; o = OUTFITS[rnd.randrange(len(OUTFITS))]; pl, li = PLACES[rnd.randrange(len(PLACES))]
        pr = m.p_life(sh, emo, o, pl, li); nid = "n%02d" % i

        def attempt(k):
            out = post(m.wf_photo(pr, "infl/v31/%s_%d" % (nid, k), BODY_LORAS, w=w, h=h, seed=3100 + 37 * i + k))[0]
            m.face_detail(out, pr, FACE_LORAS); return out

        p, r = qc.gate(attempt, tries=TRIES, min_id=qc.ID_DATASET, tag=nid)
        if r["ok"]:
            shutil.copy(p, f"{NEW}/{nid}.png")
            meta[nid] = dict(id=r["id"], caption=f"zmira, {crop} {sh.split(',')[0]}, {emo} expression, wearing {o}, {pl}, {li}, candid phone photo")
        json.dump(meta, open(NEW + "/meta.json", "w"), indent=1)
    ids = sorted(meta); print("PASSED", len(ids), "of", n)
    for j in range(0, len(ids), 24):
        part = ids[j:j + 24]
        sheet([f"{NEW}/{k}.png" for k in part], W + "/sheets/v31_new_%d.jpg" % (j // 24 + 1), cols=6, w=200, labels=["%s %.2f" % (k, meta[k]["id"]) for k in part])

def reject(ids):
    meta = json.load(open(NEW + "/meta.json"))
    for k in [x.strip() for x in ids.split(",") if x.strip()]:
        meta.pop(k, None); os.path.exists(f"{NEW}/{k}.png") and os.rename(f"{NEW}/{k}.png", f"{NEW}/rejected_{k}.png")
    json.dump(meta, open(NEW + "/meta.json", "w"), indent=1); print("kept", len(meta))

def assemble():
    shutil.rmtree(OUT, ignore_errors=True); os.makedirs(OUT)
    a = 0
    for p in sorted(glob.glob(ANCHOR + "/*.png")):
        b = os.path.splitext(os.path.basename(p))[0]; shutil.copy(p, f"{OUT}/v2_{b}.png")
        t = os.path.splitext(p)[0] + ".txt"
        if os.path.exists(t): shutil.copy(t, f"{OUT}/v2_{b}.txt")
        else: open(f"{OUT}/v2_{b}.txt", "w").write("zmira, candid phone photo")
        a += 1
    meta = json.load(open(NEW + "/meta.json"))
    for k, v in meta.items(): shutil.copy(f"{NEW}/{k}.png", f"{OUT}/{k}.png"); open(f"{OUT}/{k}.txt", "w").write(v["caption"])
    print("dataset_v31:", a, "anchor +", len(meta), "new =", a + len(meta))

if __name__ == "__main__":
    {"make": make, "reject": reject, "assemble": assemble}[_args[0]](*_args[1:])
