"""Make demo test files: the same text as (1) AI handwriting (One-DM) saved as a picture in a PDF,
(2) typed in a handwriting font in a PDF, (3) single AI lines as PNG. python scripts/make_demo_files.py
Every page carries a pale "AI-generated sample" label, too light for the detector to read as ink."""
import time
from pathlib import Path
import cv2, numpy as np, pymupdf
from hwsd.generator import OneDMBackend
OUT=Path("outputs/demo_files"); OUT.mkdir(parents=True,exist_ok=True)
STYLE="data/real/ahmad/WhatsApp Image 2026-11-28 at 8.29.08 PM (4)_line01.png"
LINES=["Notes from the park on Sunday","The lake was calm and very cold","I saw two ducks near the bridge","A small dog ran after a red ball",
"We walked slowly around the hill","The wind moved all the dry leaves","Someone was playing an old guitar","Later we had warm tea and bread",
"The sky turned orange before night","I want to come back next week"]
g=OneDMBackend(); g.soften_style=True; st=cv2.imread(STYLE,0); assert st is not None
t=time.time(); ims=[]
for i,x in enumerate(LINES):
    im=g.generate_line(st,x,seed=100+i*20).image; ims.append(im); cv2.imwrite(str(OUT/f"ai_line_{i+1:02d}.png"),im); print(i+1,im.shape,round(time.time()-t),flush=True)
W,H=1700,2200; pg=np.full((H,W),255,np.uint8); y=190
for im in ims:
    h=92; w=round(im.shape[1]*h/im.shape[0]); 
    if w>W-300: h=round(h*(W-300)/w); w=W-300
    pg[y:y+h,150:150+w]=cv2.resize(im,(w,h),interpolation=cv2.INTER_CUBIC); y+=180
cv2.putText(pg,"AI-generated sample (One-DM), made to test a detector",(150,H-60),cv2.FONT_HERSHEY_SIMPLEX,0.9,205,2,cv2.LINE_AA)
cv2.imwrite(str(OUT/"ai_page.png"),pg)
d=pymupdf.open(); p=d.new_page(width=612,height=792); p.insert_image(p.rect,filename=str(OUT/"ai_page.png")); d.set_metadata({"title":"AI-generated handwriting sample (One-DM)"}); d.save(OUT/"1 AI handwriting.pdf",deflate=True)
d=pymupdf.open(); p=d.new_page(width=612,height=792); p.insert_font(fontname="F1",fontfile="third_party/fonts/IndieFlower-Regular.ttf")
for i,x in enumerate(LINES): p.insert_text((54,92+i*64),x,fontname="F1",fontsize=26,color=(.08,.14,.5))
p.insert_text((54,770),"AI-generated sample (handwriting font), made to test a detector",fontsize=9,color=(.8,.8,.8)); d.save(OUT/"2 Handwriting font.pdf",deflate=True)
print("DONE",flush=True)