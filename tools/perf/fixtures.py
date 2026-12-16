"""Local performance inputs. No reference labels are inferred from predictions."""
from pathlib import Path
from PIL import Image, ImageFilter, ImageOps
import sys

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
line = Image.open("tests/fixtures/line.ppm").convert("RGB")
w,h = line.size
line.crop((0,0,2*h,h)).save(out/"short.ppm")
line.save(out/"normal.ppm")
long = Image.new("RGB", (w*3,h))
for x in range(3):
    long.paste(line,(x*w,0))
long.save(out/"long.ppm")
for r in range(1,21):
    for k in range(-1,2):
        line.resize((r*h+k,h)).save(out/f"grid-{r:02}-{k+1}.ppm")
page = Image.open(sys.argv[2]).convert("RGB")
pages = [page, Image.new("RGB",(512,512),"white"), page.rotate(90,expand=True),
         page.rotate(180),page.filter(ImageFilter.GaussianBlur(1)),
         ImageOps.grayscale(page).convert("RGB")]
for side in (320,960,1800):
    pages.append(page.resize((side,side)))
for angle in (-7,-2,3,12):
    pages.append(page.rotate(angle,expand=True,fillcolor="white"))
for n in (1,3,6,10,16,24,32):
    doc = Image.new("RGB",(800, max(600,n*57+40)),"white")
    for j in range(n):
        doc.paste(line,(20+(j*79)%470,20+57*j))
    pages.append(doc)
for j,img in enumerate(pages):
    img.save(out/f"page-{j:02}.ppm")
