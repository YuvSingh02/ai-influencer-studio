"""Week 1 Instagram content for Mira: 5 carousel posts, 6 slides each, one folder per post.
Run on the GPU box:  /venv/main/bin/python week1.py      -> /workspace/influencer/week1/<post folder>/
Each folder: 01.jpg ... 06.jpg (1080x1350, Instagram 4:5) + caption.txt (caption, hashtags, when to post)."""
from inf import *
from PIL import Image

OUTDIR = f"{W}/week1"
MIRA = f"{TRIGGER}, a woman in her mid-20s with elegant mature makeup and defined eyeliner, "
SCENE = ("photorealistic photo, shot on a full-frame camera, natural light, rich detail, "
         "no people, no text, no watermark")
ART = "no text, no watermark"
PHONE = ("casual iPhone photo, Instagram photo-dump style, natural imperfect framing, realistic skin texture, "
         "her face clearly visible and in sharp focus, fully clothed, no text, no watermark")
BANGS = "with her signature blunt straight bangs and freckles, "

# slide types: ("mira", prompt) = her, camera photo | ("phone", prompt) = her, casual phone photo/selfie | ("scene", prompt) = detail/place, no person | ("art", prompt) = AI artwork
POSTS = [
 dict(folder="1_Intro_Hi_Im_Mira", when="Wed Dec 9, 2026 - 12:00 PM ET",
  caption="hi, I'm Mira 🖤 half Seoul, half Paris, fully figuring it out. I'm an AI creator — made with code, "
          "but the coffee addiction is real. Here for fashion, travel and the little moments in between. Say hi 👋",
  tags="#AIcreator #AIinfluencer #virtualinfluencer #digitalart #fashion #travel #newhere #introduction",
  slides=[
   ("phone", "front-camera selfie with her arm extended, smiling and making a peace sign, on a sunny Paris street, wearing a black silk blouse"),
   ("mira", "candid waist-up photo laughing and looking away from the camera on a Paris balcony with the Eiffel Tower behind her, wearing an oversized cream blazer over a white silk camisole, golden hour"),
   ("scene", "flat lay on a marble table: a cappuccino, a small film camera, gold hoop earrings, a passport and sunglasses, top-down view, morning light"),
   ("phone", "photo from behind as she walks across a Seoul crosswalk at dusk, looking back over her shoulder at the camera with a smile, wearing a long black trench coat, city lights"),
   ("art", "surreal digital artwork of a giant glowing crescent moon resting on Paris rooftops at night, pastel pink and deep blue sky, dreamy, cinematic"),
   ("phone", "mirror selfie in an elevator mirror, holding the phone at chest height so her face is fully visible, wearing a fitted black dress, flash photo"),
  ]),
 dict(folder="2_Paris_Cafe_Morning", when="Thu Dec 10, 2026 - 7:00 PM ET",
  caption="slow mornings > everything ☕ my favorite café in Le Marais does the best croissants and the worst wifi. perfect combo.",
  tags="#paris #parisianstyle #cafe #morningroutine #frenchgirlstyle #AIcreator #fashion #ootd",
  slides=[
   ("phone", "front-camera selfie at a Paris cafe table holding a cappuccino next to her face, wearing a camel wool coat over a white silk blouse, morning light"),
   ("scene", "close-up of a golden croissant and a cappuccino with latte art on a small round bistro table, Paris street blurred behind, morning light"),
   ("mira", "candid photo taken from across the cafe table, she is laughing with her eyes half closed, wearing a cream knit cardigan over a white camisole, warm window light"),
   ("scene", "a charming Paris street in Le Marais in the morning, flower shop and cafe facades, soft sunlight, wet cobblestones"),
   ("phone", "photo from behind as she walks down a Paris street holding a coffee cup, turning her head back to smile at the camera, wearing a beige trench coat and blue jeans"),
   ("art", "impressionist oil painting style artwork of a Paris cafe at sunrise with warm golden light, soft brush strokes"),
  ]),
 dict(folder="3_Glam_Night_Out", when="Tue Dec 15, 2026 - 7:00 PM ET",
  caption="got dressed up for absolutely no reason. best reason. ✨",
  tags="#nightout #glam #eveningdress #nyc #citylights #AIcreator #fashioninspo #ootn",
  slides=[
   ("phone", "flash photo at night on a New York rooftop bar, candid laughing, wearing a black satin slip dress and gold jewelry, party snapshot"),
   ("mira", "photo from behind in an elegant hotel lobby, she looks back over her shoulder at the camera, wearing a fitted red satin evening gown, warm chandelier light"),
   ("scene", "close-up of two champagne glasses clinking on a rooftop bar ledge, New York skyline at night blurred behind"),
   ("phone", "close-up front-camera selfie in the back seat of a taxi at night, city lights through the window, bold red lipstick, wearing a black velvet dress"),
   ("scene", "black strappy high heels and a small gold clutch on a velvet chair, moody warm light"),
   ("art", "neon cyberpunk digital artwork of a city skyline reflected in rain puddles, magenta and electric blue, cinematic"),
  ]),
 dict(folder="4_Tulum_Beach_Getaway", when="Wed Dec 16, 2026 - 12:00 PM ET",
  caption="escaped the cold for a few days 🌴 sending sunshine to everyone who is currently scraping ice off their car.",
  tags="#tulum #beachlife #wintergetaway #travelgram #swimwear #AIcreator #vacationmode #mexico",
  slides=[
   ("phone", "front-camera selfie on a Tulum beach, squinting in the sun with a big smile, wind in her hair, wearing a black one-shoulder swimsuit, turquoise sea behind"),
   ("mira", "candid waist-up photo laughing under a palm tree, holding a straw hat in her hand, wearing a terracotta bikini top with a matching sarong, golden hour"),
   ("scene", "aerial view of turquoise Caribbean water and a white sand beach with palm trees in Tulum, bright sunny day"),
   ("phone", "photo from behind as she sits on the edge of an infinity pool facing the jungle, turning her head to smile at the camera, wearing a white one-piece swimsuit, late afternoon"),
   ("scene", "a fresh coconut with a straw, a woven straw bag and sunglasses on a sun lounger, beach behind, sunny"),
   ("art", "dreamy surreal artwork of a giant pink sunset sun melting into a turquoise ocean, palm silhouettes, vaporwave colors"),
  ]),
 dict(folder="5_Cozy_Day_In_My_Life", when="Thu Dec 17, 2026 - 12:00 PM ET",
  caption="a very normal day in a not-so-normal life 🤍 matcha, a new playlist and absolutely zero plans.",
  tags="#dayinmylife #cozy #wintervibes #homestyle #matcha #AIcreator #lifestyle #slowliving",
  slides=[
   ("phone", "front-camera selfie lying on a sofa under a cream knit blanket with a sleepy smile, wearing a soft grey oversized sweater, morning window light"),
   ("scene", "an iced matcha latte in a glass on a wooden windowsill with snow falling outside, soft light"),
   ("phone", "candid photo catching snowflakes on her tongue in a snowy city park, wearing a long white puffer coat, cream knit beanie and scarf"),
   ("scene", "a cozy bedroom corner with fairy lights, a stack of books and a record player, warm evening light"),
   ("mira", "close-up portrait in soft window light with one hand in her hair, natural minimal makeup, wearing a cream crew-neck knit sweater, gentle smile"),
   ("art", "cozy watercolor illustration of a snowy city street at night with glowing windows, warm and soft"),
  ]),
]


def to_insta(src, dst):
    im = Image.open(src).convert("RGB").resize((1080, 1350), Image.LANCZOS)
    im.save(dst, quality=94)


def main(only=None, mira_only=False):
    for pi, p in enumerate(POSTS):
        if only and pi + 1 not in only:
            continue
        d = f"{OUTDIR}/{p['folder']}"; os.makedirs(d, exist_ok=True)
        files = []
        for si, (kind, pr) in enumerate(p["slides"]):
            seed = 9000 + pi * 100 + si
            if mira_only and kind not in ("mira", "phone"):
                files.append(f"{d}/{si+1:02d}.jpg"); continue
            if kind in ("mira", "phone"):
                style = PHONE if kind == "phone" else PHOTO
                wf = wf_zimage(f"{MIRA}{BANGS}{pr}. {style}", f"infl/week1/p{pi+1}_{si+1}", w=1024, h=1280, seed=seed + 500,
                               lora=BEST["lora"], lora_w=0.9)
            elif kind == "scene":
                wf = wf_zimage(f"{pr}. {SCENE}", f"infl/week1/p{pi+1}_{si+1}", w=1024, h=1280, seed=seed)
            else:
                wf = wf_zimage(f"{pr}. {ART}", f"infl/week1/p{pi+1}_{si+1}", w=1024, h=1280, seed=seed)
            print("post", pi + 1, "slide", si + 1, kind, flush=True)
            out = post(wf)
            dst = f"{d}/{si+1:02d}.jpg"; to_insta(out[0], dst); files.append(dst)
        open(f"{d}/caption.txt", "w").write(
            f"POST: {p['folder']}\nWHEN TO POST: {p['when']}\nSLIDES: {len(files)} (post them in order 01 -> {len(files):02d})\n\n"
            f"CAPTION:\n{p['caption']}\n\n{p['tags']}\n\n"
            "REMEMBER: turn on Instagram's 'AI info' label when posting.\n")
        sheet(files, f"{W}/sheets/week1_post{pi+1}.jpg", cols=3, w=300, labels=[f"{i+1:02d}" for i in range(len(files))])


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if x != "--mira-only"]
    main([int(x) for x in a[0].split(",")] if a else None, mira_only="--mira-only" in sys.argv)
