"""Pitch catalog PDF: Mira (AI virtual model) wearing/holding real products from small brands. PRIVATE spec samples.
usage: python build_catalog.py picks.json out.pdf
picks.json: {"cover": img, "brands": [{"brand", "product", "item", "shots": [..]}], "packages": [[name, price, desc]], "contact": str}
Never commit picks, brand photos or outputs to GitHub (client/brand material stays private)."""
import json, sys
from PIL import Image, ImageDraw, ImageFont
picks = json.load(open(sys.argv[1])); OUT = sys.argv[2]
PW, PH = 1240, 1754; M = 70
F = lambda s, b=False: ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans%s.ttf" % ("-Bold" if b else ""), s)

def fit(im, w, h):
    im = im.convert("RGB"); r = max(w / im.width, h / im.height)
    im = im.resize((int(im.width * r), int(im.height * r)), Image.LANCZOS)
    x, y = (im.width - w) // 2, (im.height - h) // 5
    return im.crop((x, y, x + w, y + h))

def wrap(d, text, xy, font, width, fill=(40, 40, 40), gap=8):
    x, y = xy; line = ""
    for w in text.split():
        t = (line + " " + w).strip()
        if d.textlength(t, font=font) > width: d.text((x, y), line, font=font, fill=fill); y += font.size + gap; line = w
        else: line = t
    if line: d.text((x, y), line, font=font, fill=fill); y += font.size + gap
    return y

pages = []
# cover
c = Image.new("RGB", (PW, PH), (250, 247, 243)); d = ImageDraw.Draw(c)
c.paste(fit(Image.open(picks["cover"]), PW - 2 * M, 980), (M, M))
y = M + 1010
d.text((M, y), "Mira", font=F(84, True), fill=(20, 20, 20)); y += 105
y = wrap(d, "A consistent AI model for small fashion, swimwear and skincare brands. Your real product, on the same face every time: "
            "phone-photo realism for Instagram, clean shots for your store, and short reels.", (M, y), F(30), PW - 2 * M) + 20
for line in ["Your exact garment: colour, print, cut and label kept", "Same face in every shoot, any location, any season",
             "Photos in 48 hours, no studio, no model bookings", "Every image is labelled as AI-generated"]:
    d.text((M, y), "•  " + line, font=F(28), fill=(40, 40, 40)); y += 44
pages.append(c)
# one page per product
for b in picks["brands"]:
    p = Image.new("RGB", (PW, PH), (255, 255, 255)); d = ImageDraw.Draw(p)
    d.text((M, M), b["brand"], font=F(54, True), fill=(20, 20, 20)); d.text((M, M + 70), b["product"], font=F(30), fill=(90, 90, 90))
    top = M + 130; shots = b["shots"][:4]; big_w, big_h = 700, 1050
    p.paste(fit(Image.open(shots[0]), big_w, big_h), (M, top))
    sx = M + big_w + 30; sw = PW - M - sx; sh = (big_h - 30) // 2
    p.paste(fit(Image.open(b["item"]), sw, sh), (sx, top))
    d.text((sx + 10, top + 10), "your product", font=F(22, True), fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
    if len(shots) > 1: p.paste(fit(Image.open(shots[1]), sw, sh), (sx, top + sh + 30))
    y2 = top + big_h + 30; n = len(shots[2:])
    if n:
        w3 = (PW - 2 * M - 30 * (n - 1)) // n
        for i, s in enumerate(shots[2:]): p.paste(fit(Image.open(s), w3, 380), (M + i * (w3 + 30), y2))
        y2 += 410
    wrap(d, "Spec sample made from the brand's public product photo to show what Mira can do. Not affiliated with or endorsed by "
            + b["brand"] + ". AI-generated.", (M, y2), F(22), PW - 2 * M, fill=(120, 120, 120))
    pages.append(p)
# packages
o = Image.new("RGB", (PW, PH), (250, 247, 243)); d = ImageDraw.Draw(o); y = M
d.text((M, y), "Packages", font=F(60, True), fill=(20, 20, 20)); y += 110
for name, price, desc in picks["packages"]:
    d.rounded_rectangle((M, y, PW - M, y + 230), 24, fill=(255, 255, 255), outline=(220, 215, 208), width=2)
    d.text((M + 40, y + 35), name, font=F(40, True), fill=(20, 20, 20))
    d.text((PW - M - 40 - d.textlength(price, font=F(40, True)), y + 35), price, font=F(40, True), fill=(20, 20, 20))
    wrap(d, desc, (M + 40, y + 100), F(26), PW - 2 * M - 80); y += 270
y += 20
y = wrap(d, "How it works: send product photos (white background or on-model) and the mood you want. You get a review sheet within "
            "48 hours, pick your favourites, and receive full-resolution files plus one round of changes.", (M, y), F(26), PW - 2 * M) + 30
wrap(d, "Contact: " + picks["contact"], (M, y), F(28, True), PW - 2 * M)
pages.append(o)
pages[0].save(OUT, save_all=True, append_images=pages[1:], resolution=150)
print("catalog", OUT, len(pages), "pages")
