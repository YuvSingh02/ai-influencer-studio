"""AI influencer pipeline: design -> dataset -> captions -> (train with ai-toolkit) -> test -> upload.
Runs on a ComfyUI GPU box (Vast.ai template). Usage: python inf.py <stage> [args]"""
import os, sys, json, time, glob, random, shutil, urllib.request, urllib.error

W = os.environ.get("INFW", "/workspace/influencer")
CU = "/workspace/ComfyUI"; INP = CU + "/input"; OUT = CU + "/output/infl"
for d in ["design", "dataset", "raw", "tests", "sheets"]:
    os.makedirs(f"{W}/{d}", exist_ok=True)

def _api():
    for port in (18188, 8188):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/system_stats", timeout=3); return f"http://127.0.0.1:{port}"
        except Exception: pass
    raise SystemExit("ComfyUI not running")
API = _api()

def post(wf):
    req = urllib.request.Request(API + "/prompt", data=json.dumps({"prompt": wf, "client_id": "inf"}).encode(),
                                 headers={"Content-Type": "application/json"})
    try: pid = json.loads(urllib.request.urlopen(req).read())["prompt_id"]
    except urllib.error.HTTPError as e: raise RuntimeError(e.read().decode()[:1500])
    t = time.time()
    while True:
        time.sleep(1.5)
        h = json.loads(urllib.request.urlopen(API + "/history/" + pid).read())
        if pid in h:
            st = h[pid].get("status", {})
            if st.get("status_str") == "error": raise RuntimeError(json.dumps(st)[:1500])
            print(f"   {time.time()-t:.0f}s", flush=True)
            outs = []
            for node in h[pid]["outputs"].values():
                for im in node.get("images", []):
                    outs.append(os.path.join(CU, "output", im.get("subfolder", ""), im["filename"]))
            return outs

# ------------------------------------------------------------------ workflows
def wf_zimage(prompt, prefix, w=1024, h=1280, seed=None, lora=None, lora_w=1.0, steps=8):
    seed = seed or random.randint(1, 10**12)
    wf = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "z_image_turbo_bf16.safetensors", "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen_3_4b.safetensors", "type": "lumina2"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "ae.safetensors"}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": prompt}},
        "7": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["6", 0]}},
        "8": {"class_type": "EmptySD3LatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}},
        "10": {"class_type": "VAEDecode", "inputs": {"samples": ["9", 0], "vae": ["3", 0]}},
        "11": {"class_type": "SaveImage", "inputs": {"images": ["10", 0], "filename_prefix": prefix}},
    }
    m = ["1", 0]
    if lora:
        wf["4"] = {"class_type": "LoraLoaderModelOnly", "inputs": {"model": m, "lora_name": lora, "strength_model": lora_w}}; m = ["4", 0]
    wf["5"] = {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": m, "shift": 3.0}}
    wf["9"] = {"class_type": "KSampler", "inputs": {"model": ["5", 0], "seed": seed, "steps": steps, "cfg": 1.0, "sampler_name": "res_multistep",
                                                    "scheduler": "simple", "positive": ["6", 0], "negative": ["7", 0], "latent_image": ["8", 0], "denoise": 1.0}}
    return wf

def wf_edit(prompt, images, prefix, w=1024, h=1280, seed=None):
    seed = seed or random.randint(1, 10**12)
    wf = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "qwen_image_edit_2509_fp8_e4m3fn.safetensors", "weight_dtype": "default"}},
        "2": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["1", 0], "lora_name": "Qwen-Image-Edit-2509-Lightning-8steps-V1.0-bf16.safetensors", "strength_model": 1.0}},
        "3": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["2", 0], "shift": 3.0}},
        "4": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen_2.5_vl_7b_fp8_scaled.safetensors", "type": "qwen_image"}},
        "5": {"class_type": "VAELoader", "inputs": {"vae_name": "qwen_image_vae.safetensors"}},
        "8": {"class_type": "EmptySD3LatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}},
    }
    pos = {"clip": ["4", 0], "prompt": prompt, "vae": ["5", 0]}
    for i, img in enumerate(images[:3]):
        n = str(20 + i)
        wf[n] = {"class_type": "LoadImage", "inputs": {"image": img}}
        wf["s" + n] = {"class_type": "ImageScaleToTotalPixels", "inputs": {"image": [n, 0], "upscale_method": "lanczos", "megapixels": 1.0, "resolution_steps": 8}}
        pos[f"image{i+1}"] = ["s" + n, 0]
    wf["6"] = {"class_type": "TextEncodeQwenImageEditPlus", "inputs": pos}
    wf["7"] = {"class_type": "TextEncodeQwenImageEditPlus", "inputs": {"clip": ["4", 0], "prompt": "", "vae": ["5", 0]}}
    wf["9"] = {"class_type": "KSampler", "inputs": {"model": ["3", 0], "seed": seed, "steps": 8, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple",
                                                    "positive": ["6", 0], "negative": ["7", 0], "latent_image": ["8", 0], "denoise": 1.0}}
    wf["10"] = {"class_type": "VAEDecode", "inputs": {"samples": ["9", 0], "vae": ["5", 0]}}
    wf["11"] = {"class_type": "SaveImage", "inputs": {"images": ["10", 0], "filename_prefix": prefix}}
    return wf

# ------------------------------------------------------------------ contact sheet
def sheet(files, out, cols=4, w=360, labels=None):
    from PIL import Image, ImageDraw, ImageFont
    ims = [Image.open(f).convert("RGB") for f in files]
    hs = [int(w * im.height / im.width) for im in ims]; h = max(hs)
    rows = (len(ims) + cols - 1) // cols
    S = Image.new("RGB", (cols * w + (cols + 1) * 8, rows * h + (rows + 1) * 8), (15, 18, 28))
    d = ImageDraw.Draw(S)
    try: f = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)
    except Exception: f = ImageFont.load_default()
    for i, im in enumerate(ims):
        x = 8 + (i % cols) * (w + 8); y = 8 + (i // cols) * (h + 8)
        S.paste(im.resize((w, hs[i]), Image.LANCZOS), (x, y))
        lab = labels[i] if labels else str(i + 1)
        d.rectangle([x, y, x + 12 + 13 * len(lab), y + 30], fill=(0, 0, 0))
        d.text((x + 6, y + 3), lab, font=f, fill=(255, 220, 0))
    S.save(out, quality=88); print("sheet:", out)

# ------------------------------------------------------------------ 1. design 3 characters
PHOTO = ("photorealistic candid photo, shot on a full-frame camera with a 50mm lens, natural soft daylight, realistic skin texture with pores, "
         "subtle natural makeup, sharp focus on the eyes, shallow depth of field, fully clothed, tasteful fashion photo, no text, no watermark")
BODY = "a healthy naturally curvy figure, normal healthy weight, not skinny"
CHARS = {
    "G": "a 23-year-old half-Korean half-French woman with light warm skin, sharp almond-shaped dark eyes, high cheekbones, a scatter of dense freckles across her nose and cheeks, "
         "a tiny gold nose ring, glossy jet-black hair with blunt straight bangs, a striking unique editorial face, " + BODY,
    "H": "a 23-year-old Spanish-Moroccan woman with golden-tan skin, striking light amber-honey eyes, thick dark straight brows, a strong defined jawline, a small scar through her left eyebrow, "
         "long copper-red curly hair, a bold unforgettable face, " + BODY,
    "I": "a 23-year-old Afro-Brazilian woman with light brown skin, vivid green eyes, freckles across her nose, a small gap between her front teeth, "
         "natural coily hair styled in a high puff, a radiant unique face, " + BODY,
    "J": "a 23-year-old Irish woman with very pale porcelain skin covered in dense ginger freckles, large grey-green eyes, a delicate upturned nose, a thin silver septum ring, "
         "bright copper-orange long straight hair, an ethereal unusual face, " + BODY,
}
DESIGN_SHOTS = [
    "head-and-shoulders editorial portrait looking straight into the camera with a slight smile, wearing a black turtleneck sweater, soft studio light, plain light grey backdrop",
    "full-body street-style fashion photo standing in a Paris street, wearing a cropped leather jacket, wide-leg trousers and sneakers",
    "waist-up candid photo laughing on a sunny rooftop terrace, wearing a buttoned oversized white shirt and blue jeans, golden hour",
]

def stage_design():
    files, labels = [], []
    for k, desc in CHARS.items():
        for j, shot in enumerate(DESIGN_SHOTS):
            print("design", k, j, flush=True)
            out = post(wf_zimage(f"{shot}. The woman is {desc}. {PHOTO}", f"infl/design/{k}{j}", w=896, h=1344, seed=1000 + j * 7 + ord(k)))
            dst = f"{W}/design/{k}{j}.png"; shutil.copy(out[0], dst); files.append(dst); labels.append(f"{k}{j+1}")
    sheet(files, f"{W}/sheets/design.jpg", cols=3, w=420, labels=labels)

# ------------------------------------------------------------------ 2. dataset from the chosen face
FRAMES = [("close-up portrait", 10), ("head-and-shoulders photo", 10), ("waist-up photo", 12), ("full-body photo", 10)]
ANGLES = ["facing the camera", "three-quarter view turned to her left", "three-quarter view turned to her right", "side profile view",
          "seen from a slightly high angle", "seen from a slightly low angle", "looking over her shoulder at the camera"]
EXPR = ["warm smile", "laughing", "neutral relaxed expression", "soft closed-mouth smile", "confident serious expression", "playful smirk", "surprised happy expression"]
OUTFITS = ["white linen shirt", "black turtleneck", "denim jacket over a white tee", "beige trench coat", "red summer dress", "oversized grey hoodie",
           "black blazer and gold hoop earrings", "striped Breton top", "sage green sweater", "white tank top and jeans", "floral sundress", "navy wool coat and scarf",
           "cream knit cardigan", "leather jacket", "silk blouse", "sporty zip-up jacket"]
PLACES = ["a sunny Los Angeles street with palm trees", "a Parisian cafe terrace", "a minimalist white studio", "a beach at golden hour", "a cozy bookstore",
          "a rooftop terrace at sunset", "a park with autumn trees", "a modern apartment living room", "a Santorini-style white alley", "an airport lounge",
          "a busy New York sidewalk", "a flower market", "a mountain viewpoint", "a hotel room with large windows", "a rainy city street at night with neon lights",
          "a Italian piazza"]
LIGHT = ["natural daylight", "golden hour sunlight", "soft overcast light", "warm indoor light", "soft studio lighting", "dramatic window light"]

def dataset_plan(n=48, seed=7):
    rnd = random.Random(seed); plan = []
    frames = [f for f, c in FRAMES for _ in range(c)][:n]
    while len(frames) < n: frames.append(rnd.choice(FRAMES)[0])
    for i in range(n):
        plan.append(dict(frame=frames[i], angle=ANGLES[i % len(ANGLES)], expr=EXPR[(i * 3) % len(EXPR)],
                         outfit=OUTFITS[(i * 5) % len(OUTFITS)], place=PLACES[(i * 7) % len(PLACES)], light=LIGHT[(i * 11) % len(LIGHT)]))
    return plan

SIGN = {"G": ", including the many small freckles across her nose and cheeks, the tiny gold ring in her left nostril and her blunt straight bangs"}

def stage_dataset(ref, n=48, only=None):
    """ref = design image name, e.g. B1 (file design/B0.png)"""
    k, j = ref[0], int(ref[1:]) - 1
    src = f"{W}/design/{k}{j}.png"; shutil.copy(src, f"{INP}/infl_ref.png")
    json.dump({"ref": ref, "desc": CHARS[k]}, open(f"{W}/character.json", "w"), indent=1)
    plan = dataset_plan(n); json.dump(plan, open(f"{W}/plan.json", "w"), indent=1)
    for i, p in enumerate(plan):
        if only and i not in only: continue
        dst = f"{W}/raw/{i:03d}.png"
        if os.path.exists(dst) and not only: continue
        print("dataset", i, flush=True)
        prompt = (f"A new {p['frame']} of the exact same woman from picture 1, {p['angle']}, with a {p['expr']}, wearing a {p['outfit']}, "
                  f"in {p['place']}, {p['light']}. Keep her face, facial features, eye color, skin tone, hair and body shape exactly identical to picture 1{SIGN.get(k, '')}. "
                  f"Photorealistic candid photo, realistic skin texture, natural proportions, sharp focus.")
        wh = (1024, 1024) if "close-up" in p["frame"] else (896, 1152)
        out = post(wf_edit(prompt, ["infl_ref.png"], f"infl/raw/{i:03d}", *wh))
        shutil.copy(out[0], dst)
    files = sorted(glob.glob(f"{W}/raw/*.png"))
    for s in range(0, len(files), 16):
        sheet(files[s:s + 16], f"{W}/sheets/raw_{s//16+1}.jpg", cols=4, w=300, labels=[os.path.basename(f)[:3] for f in files[s:s + 16]])

def stage_select(trigger, keep):
    """keep = comma list of raw indices to use for training; writes dataset/ images + captions"""
    plan = json.load(open(f"{W}/plan.json")); ids = [int(x) for x in keep.split(",") if x.strip()]
    for f in glob.glob(f"{W}/dataset/*"): os.remove(f)
    for i in ids:
        p = plan[i]; shutil.copy(f"{W}/raw/{i:03d}.png", f"{W}/dataset/{i:03d}.png")
        cap = f"{trigger}, {p['frame']}, {p['angle']}, {p['expr']}, wearing a {p['outfit']}, in {p['place']}, {p['light']}"
        open(f"{W}/dataset/{i:03d}.txt", "w").write(cap)
    # include the reference design image too
    k = json.load(open(f"{W}/character.json"))["ref"]
    shutil.copy(f"{W}/design/{k[0]}{int(k[1:])-1}.png", f"{W}/dataset/ref.png")
    open(f"{W}/dataset/ref.txt", "w").write(f"{trigger}, head-and-shoulders portrait facing the camera")
    print("dataset images:", len(glob.glob(f"{W}/dataset/*.png")))

# ------------------------------------------------------------------ 4. test checkpoints
TEST_PROMPTS = [
    "head-and-shoulders portrait smiling at the camera, wearing a white linen shirt, Los Angeles street, natural daylight",
    "full-body photo walking in Paris wearing a beige trench coat, golden hour",
    "waist-up photo at a beach cafe wearing a floral sundress, laughing, sunset light",
    "close-up portrait with a serious expression, black turtleneck, studio lighting",
]

def stage_test(trigger, loras):
    """loras = comma list of lora filenames inside ComfyUI/models/loras"""
    files, labels = [], []
    for L in loras.split(","):
        for t, pr in enumerate(TEST_PROMPTS):
            out = post(wf_zimage(f"{trigger}, a woman, {pr}. {PHOTO}", f"infl/tests/{os.path.splitext(L)[0]}_{t}", seed=4242 + t, lora=L))
            files.append(out[0]); labels.append(f"{L.split('_')[-1][:9]}#{t+1}")
    sheet(files, f"{W}/sheets/test.jpg", cols=len(TEST_PROMPTS), w=300, labels=labels)

# ------------------------------------------------------------------ 5. upload to Hugging Face (uses HF_TOKEN env)
def stage_upload(repo, lora_path):
    from huggingface_hub import HfApi
    api = HfApi(); api.create_repo(repo, private=True, exist_ok=True)
    api.upload_file(path_or_fileobj=lora_path, path_in_repo=os.path.basename(lora_path), repo_id=repo)
    api.upload_folder(folder_path=f"{W}/dataset", path_in_repo="dataset", repo_id=repo)
    for f in ["character.json", "plan.json", "train.yaml"]:
        if os.path.exists(f"{W}/{f}"): api.upload_file(path_or_fileobj=f"{W}/{f}", path_in_repo=f, repo_id=repo)
    api.upload_folder(folder_path=f"{W}/design", path_in_repo="design", repo_id=repo)
    print("uploaded to https://huggingface.co/" + repo)

# ------------------------------------------------------------------ 6. make posts with the trained LoRA
TRIGGER = "zmira"
BEST = {"lora": "mira.safetensors", "weight": 0.8}   # mira.safetensors = checkpoint step 2750 (best in tests)

def stage_gen(prompt, n=4, weight=None, w=896, h=1344):
    """python inf.py gen "<scene description>" [n] [lora weight]"""
    os.makedirs(f"{W}/posts", exist_ok=True)
    lw = float(weight) if weight else BEST["weight"]
    full = f"{TRIGGER}, a woman, {prompt}. {PHOTO}"
    for i in range(int(n)):
        out = post(wf_zimage(full, "infl/posts/p", w=w, h=h, lora=BEST["lora"], lora_w=lw))
        dst = f"{W}/posts/{time.strftime('%m%d_%H%M%S')}_{i}.png"; shutil.copy(out[0], dst); print("saved", dst)

if __name__ == "__main__":
    st = sys.argv[1]; a = sys.argv[2:]
    if st == "design": stage_design()
    elif st == "dataset": stage_dataset(a[0], only=[int(x) for x in a[1].split(",")] if len(a) > 1 else None)
    elif st == "select": stage_select(a[0], a[1])
    elif st == "test": stage_test(a[0], a[1])
    elif st == "upload": stage_upload(a[0], a[1])
    elif st == "gen": stage_gen(*a)
