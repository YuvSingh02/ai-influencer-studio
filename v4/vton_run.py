"""Run FASHN VTON v1.5 (Apache-2.0) once. Called by mira4.py `wear` inside its own venv:
  /workspace/fashn_venv/bin/python vton_run.py <person.png> <garment.jpg> <tops|bottoms|one-pieces> <model|flat-lay> <out.png> [seed]
Setup (once): see v4/setup_v4.sh
"""
import sys
from PIL import Image
from fashn_vton import TryOnPipeline

person, garment, cat, ptype, out = sys.argv[1:6]
seed = int(sys.argv[6]) if len(sys.argv) > 6 else 7
pipe = TryOnPipeline(weights_dir="/workspace/fashn/weights")
r = pipe(person_image=Image.open(person).convert("RGB"), garment_image=Image.open(garment).convert("RGB"),
         category=cat, garment_photo_type=ptype, num_samples=1, num_timesteps=50, seed=seed)
r.images[0].save(out)
print("VTON", out)
