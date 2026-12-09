"""Mira v4: brand shoots = v3 character LoRA + Qwen-Image-Edit 2509 (dress try-on, product in hand, product reels).
v4 can also do everything v3 does (it imports v3). Client photos/outputs stay private: never commit them to GitHub.

Run on the GPU box in /workspace/influencer (next to inf.py, mira2.py, mira3.py); setup with v3/setup_v3.sh:
  /venv/main/bin/python mira4.py product dress   client/dress.jpg "mirror selfie in her bedroom, warm lamp light"
  /venv/main/bin/python mira4.py product product client/spf.jpg   "front-camera selfie on a sunny beach" reel
  /venv/main/bin/python mira4.py label posts_v3/product_x/take1.png client/spf.jpg 410,620,560,900
"""
import os, sys, shutil, subprocess
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mira3 import *          # v3 character, emotions, face_detail, PHONE, BODY ...
from inf import wf_edit      # Qwen-Image-Edit 2509 (multi-image edit)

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
    {"product": stage_product, "label": label_patch}[st](*a)
