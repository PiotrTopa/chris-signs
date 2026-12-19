"""Downscale one AV2 camera to lanecam size: prep.py <log> <camera> <out_dir> [width=800]"""
import sys, os
from PIL import Image
log, cam, out = sys.argv[1:4]; W = int(sys.argv[4]) if len(sys.argv) > 4 else 800
src = f"{log}/sensors/cameras/{cam}"; os.makedirs(out, exist_ok=True)
for n in sorted(os.listdir(src)):
    im = Image.open(f"{src}/{n}"); h = round(im.height * W / im.width)
    im.resize((W, h), Image.BILINEAR).save(f"{out}/{n}", quality=80)
print(len(os.listdir(out)), "frames", W, h)
