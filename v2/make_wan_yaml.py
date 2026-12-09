"""Builds train_video_v2.yaml (Mira's Wan 2.2 14B video LoRA) from AI-Toolkit's own official Wan 2.2 example,
so it always matches the installed trainer version. Same 40-photo dataset as the photo LoRA.
Run:  /workspace/aitk_venv/bin/python make_wan_yaml.py  ->  /workspace/influencer/train_video_v2.yaml"""
import yaml, glob, sys

ex = sorted(glob.glob("/workspace/ai-toolkit/config/examples/train_lora_wan22_14b*.yaml"))
if not ex:
    sys.exit("No Wan 2.2 14B example in ai-toolkit/config/examples - check the trainer version")
cfg = yaml.safe_load(open(ex[0])); p = cfg["config"]["process"][0]
cfg["config"]["name"] = "mira_wan_v2"
p["training_folder"] = "/workspace/influencer/train_video_v2"
p["trigger_word"] = "zmira"
p["network"].update({"linear": 32, "linear_alpha": 32})
p["save"].update({"save_every": 250, "max_step_saves_to_keep": 12})
ds = p["datasets"][0]
ds.update({"folder_path": "/workspace/influencer/dataset_v2", "caption_ext": "txt", "resolution": [512, 768], "flip_x": False})
ds.pop("num_frames", None)                       # images only: identity, not motion (motion comes from Wan itself)
p["train"].update({"steps": 2500, "lr": 1e-4})
p["train"]["cache_text_embeddings"] = False     # avoided an OOM in v1
p["sample"].update({"sample_every": 500, "prompts": [
    "zmira, front-camera selfie in a coffee shop, she smiles and waves, candid phone video",
    "zmira, she walks toward the camera on a city sidewalk wearing a white t-shirt and jeans, candid phone video"]})
yaml.safe_dump(cfg, open("/workspace/influencer/train_video_v2.yaml", "w"), sort_keys=False)
print("from", ex[0], "->", "/workspace/influencer/train_video_v2.yaml")
