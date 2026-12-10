"""Score a v3.1 checkpoint with the identity gate: the 8 fixed qc_exp prompts -> mean identity vs the approved base, pass rate.
usage: python ckpt_gate.py <step> [lora_strength]     (writes ckpt_gate.jsonl and sheets/ck31_s<step>.jpg)
Stop rule: mean >= 0.47 with >= 6/8 photos >= 0.47, and the sheet looks right (body, outfits, emotions)."""
import sys, json, shutil, numpy as np
step = int(sys.argv[1]); st = float(sys.argv[2]) if len(sys.argv) > 2 else 0.85; sys.argv = ['x']
import mira3 as m, qc
from mira2 import post, sheet
from qc_exp import P
src = "/workspace/influencer/train_v31/mira_v31/mira_v31_%09d.safetensors" % step
L = "mira_v31_s%d.safetensors" % step; shutil.copy(src, "/workspace/ComfyUI/models/loras/" + L)
ids, vis, lab = [], [], []
for i, (sh, emo, o, pl, li, w, h) in enumerate(P):
    pr = m.p_life(sh, emo, o, pl, li)
    out = post(m.wf_photo(pr, "infl/ck31/s%d_%d" % (step, i), [(L, st), (m.REAL, 0.4)], w=w, h=h, seed=700 + i))[0]
    m.face_detail(out, pr, [(L, 1.0)]); r = qc.check(out, qc.ID_CONTENT); ids.append(r["id"] or 0); vis.append(out); lab.append("%s %.2f" % (emo[:6], r["id"] or 0))
res = dict(step=step, strength=st, mean=round(float(np.mean(ids)), 3), pass45=int(sum(x >= 0.45 for x in ids)), pass47=int(sum(x >= 0.47 for x in ids)), ids=[round(x, 3) for x in ids])
print("CKPT", res); open("/workspace/influencer/ckpt_gate.jsonl", "a").write(json.dumps(res) + "\n")
sheet(vis, "/workspace/influencer/sheets/ck31_s%d.jpg" % step, cols=4, w=230, labels=lab)
