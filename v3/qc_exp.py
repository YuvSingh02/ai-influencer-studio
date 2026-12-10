"""Which generation settings keep Mira's identity? 8 prompts x 4 settings, scored by qc.check (vs the approved base photos).
Result Dec 10, 2026 (re-scored vs the 40 approved v2 photos): B 0.472 (best) > A 0.432 > D 0.425 > C 0.420."""
import sys, json, shutil, os, numpy as np; sys.argv=['x']
import mira3 as m, qc
from mira2 import post, sheet
orig = m.wf_refine; D = {"d": 0.35}
m.wf_refine = lambda name, fp, prefix, loras, denoise=0.35, seed=None: orig(name, fp, prefix, loras, denoise=D["d"], seed=seed)
V2, V3, R = "mira_v2.safetensors", "mira_v3.safetensors", m.REAL
P = [("close-up candid photo taken by a friend","laughing","a cream knit sweater","in a busy coffee shop","warm indoor lamp light",1024,1280),
     ("front-camera selfie, arm extended","shy","a white t-shirt","in her bedroom","soft window light",1024,1280),
     ("full-length photo taken by a friend from 4 meters away, her whole body visible from head to feet","playful","a denim jacket and black jeans","on a city sidewalk","overcast daylight",896,1344),
     ("half-body photo taken by a friend","surprised","a striped long-sleeve top","at a train station","fluorescent light",1024,1280),
     ("full-length photo taken by a friend, she walks toward the camera, her whole body visible from head to feet","dreamy","a floral midi tea dress","in a park in autumn","golden hour sun",896,1344),
     ("close-up candid photo taken by a friend","serious","a black turtleneck","in a bookstore","warm indoor light",1024,1280),
     ("half-body mirror selfie, her face visible next to the phone","soft smile","a grey hoodie","in her bedroom","lamp light",1024,1280),
     ("full-length photo taken by a friend, her whole body visible from head to feet","big smile","a beige trench coat and jeans","on a beach boardwalk","bright afternoon sun",896,1344)]
S = {"A v2 0.9 +face v2 d.35": ([(V2,0.9),(R,0.5)], [(V2,1.0)], 0.35),
     "B v2 1.0 +face v2 d.50": ([(V2,1.0),(R,0.4)], [(V2,1.0)], 0.5),
     "C v3 .65 +face v2 d.50": ([(V3,0.65),(R,0.4)], [(V2,1.0)], 0.5),
     "D v2 0.85 +face v3 (old v3 recipe)": ([(V2,0.85),(R,0.4)], [(V3,1.0)], 0.35)}
if __name__ == "__main__":
    res = {k: [] for k in S}; vis = []; lab = []
    for i, (sh, emo, o, pl, li, w, h) in enumerate(P):
        pr = m.p_life(sh, emo, o, pl, li)
        for k, (lb, fl, d) in S.items():
            out = post(m.wf_photo(pr, "infl/qcexp/%d_%s" % (i, k[0]), lb, w=w, h=h, seed=700 + i))[0]
            D["d"] = d; m.face_detail(out, pr, fl); r = qc.check(out, qc.ID_DATASET); res[k].append(r["id"] or 0)
            vis.append(out); lab.append("%s %.2f" % (k[0], r["id"] or 0)); print(i, k, r, flush=True)
    summ = {k: dict(mean=round(float(np.mean(v)), 3), pass47=int(sum(x >= 0.47 for x in v)), n=len(v)) for k, v in res.items()}
    print("SUMMARY"); [print(k, v) for k, v in summ.items()]
    json.dump(dict(summary=summ, raw=res), open(m.W + "/qc_exp.json", "w"), indent=1)
    sheet(vis, m.W + "/sheets/qc_exp.jpg", cols=4, w=230, labels=lab)
