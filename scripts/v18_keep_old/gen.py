"""Pages of the bench. Every kind writes the same text (the London Letter), so that words say nothing."""
import sys,zlib,random,os; R=str(__import__("pathlib").Path(__file__).resolve().parents[2]); sys.path[:0]=[R+"/scripts",R+"/src"]
import cv2,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import v18_letters_make as M
B=Path(os.environ["KEEP_OLD"]); LONG=1600; TEXT=M.TEXTS[0]; FONTS=sorted(str(p) for p in (B/"fonts").glob("*/package/files/*-latin-400-normal.woff2"))
sd=lambda *a: zlib.crc32("|".join(map(str,a)).encode()); rng=lambda *a: np.random.default_rng(sd(*a))
def fit(g,n=LONG): k=n/max(g.shape); return cv2.resize(g,None,fx=k,fy=k,interpolation=cv2.INTER_AREA) if k<1 else g
def human(w): return fit(cv2.imread(str(B/f"csafe/{w}.png"),0))
def sheet(w):
    """An empty scan: the paper of a real page, ink painted over. So paper and scanner are the same on both sides."""
    g=human(w); base=cv2.medianBlur(g,41); ink=cv2.dilate((base.astype(int)-g>15).astype(np.uint8),np.ones((9,9),np.uint8))>0; r=rng("grain",w); n=(g.astype(np.float32)-base)[~ink]; o=g.astype(np.float32); o[ink]=base[ink]+r.choice(n,int(ink.sum())); return o
def put(ink,w):
    """ink (0..1, any size) on the empty sheet of person w."""
    s=sheet(w); H,W=s.shape; ink=ink[:H,:W]; a=np.zeros((H,W),np.float32); a[:ink.shape[0],:ink.shape[1]]=ink; return np.clip(s*(1-a),0,255).astype(np.uint8)
def words_page(draw,r,size):
    """Words set one by one with small jumps, turns and gaps, as scripts that imitate a hand do. draw(word) -> ink 0..1 with the base line in the middle."""
    W=1236; page=np.zeros((1600,W),np.float32); x0=int(r.integers(60,130)); x,y=x0,int(r.integers(90,160)); lead=size*r.uniform(1.5,2.0)
    for t in TEXT.split():
        im=draw(t); im=cv2.warpAffine(im,cv2.getRotationMatrix2D((im.shape[1]/2,im.shape[0]/2),r.normal(0,1.2),1),im.shape[::-1]); h,w=im.shape
        if x+w>W-50: x=x0+int(r.normal(0,8)); y+=int(lead)
        yy=int(y-h/2+r.normal(0,1.5)); 
        if yy+h>=1600: break
        xx=max(int(x),0); s=page[max(yy,0):yy+h,xx:xx+w]; np.maximum(s,im[:s.shape[0],:s.shape[1]],out=s); x+=w-16+size*r.uniform(.15,.4)
    return page
def font(f,seed,warp=0.,tex=0.):
    r=rng("font",f,seed,warp); size=int(r.integers(34,58)); ft=ImageFont.truetype(FONTS[f],size); ink=r.uniform(.3,.85)
    def draw(t):
        l,a,b,c=ft.getbbox(t); w=b-l+16; im=Image.new("L",(w,size*3),0); ImageDraw.Draw(im).text((8-l,size),t,255,font=ft); m=np.asarray(im).astype(np.float32)/255
        if warp:          # a font that changes every time: smooth random bending and uneven ink
            h,w=m.shape; d=[cv2.resize(r.normal(0,1,(4,max(3,w//22))).astype(np.float32),(w,h),interpolation=cv2.INTER_CUBIC)*warp*size for _ in (0,1)]; yy,xx=np.mgrid[:h,:w].astype(np.float32); m=cv2.remap(m,xx+d[0],yy+d[1],cv2.INTER_LINEAR); p=cv2.resize(r.uniform(1-tex,1,(5,max(3,w//10))).astype(np.float32),(w,h),interpolation=cv2.INTER_CUBIC); m=np.clip(m*p,0,1)
        return m
    return cv2.GaussianBlur(words_page(draw,r,size),(0,0),r.uniform(.5,.9))*ink
def mono(f,seed):
    """A font written with one even pen: only the middle of its strokes is kept."""
    import skimage.morphology as sk
    r=rng("mono",f,seed); size=int(r.integers(36,58)); ft=ImageFont.truetype(FONTS[f],size*3); th=int(r.integers(5,10))
    def draw(t):
        l,a,b,c=ft.getbbox(t); w=b-l+48; im=Image.new("L",(w,size*9),0); ImageDraw.Draw(im).text((24-l,size*3),t,255,font=ft); m=sk.skeletonize(np.asarray(im)>110).astype(np.uint8); m=cv2.dilate(m,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(th,th))).astype(np.float32); return cv2.resize(m,None,fx=1/3,fy=1/3,interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(words_page(draw,r,size),(0,0),r.uniform(.5,.9))*r.uniform(.3,.85)
def ink_of(g): b=cv2.medianBlur(g,41).astype(np.float32); return np.clip((b-g)/np.maximum(b,1),0,1)
def redraw(w,seed=0):
    """A person's page traced by a program: the middle of every stroke, drawn again with one even pen."""
    import skimage.morphology as sk
    r=rng("redraw",w,seed); a=ink_of(human(w)); m=cv2.medianBlur((a>.22).astype(np.uint8),3); s=sk.skeletonize(m>0).astype(np.uint8); th=int(r.integers(2,4)); s=cv2.dilate(s,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(th+1,th+1))).astype(np.float32); return cv2.GaussianBlur(s,(0,0),r.uniform(.7,1.1))*r.uniform(.3,.85)
def smooth(w,seed=0):
    """A person's page drawn anew with flowing, even ink, as picture models do: edges straightened by a level set, one tone."""
    r=rng("smooth",w,seed); a=cv2.resize(ink_of(human(w)),None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC); q=float(np.percentile(a[a>.2],50)) if (a>.2).any() else .4; x=cv2.GaussianBlur(a,(0,0),r.uniform(2.,3.)); x=1/(1+np.exp(-(x-.42*q)/(.06*q))); return cv2.resize(x.astype(np.float32),None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA)*r.uniform(.3,.85)
def pasted(w,seed=0):
    """One person's own letters, cut out and put together again."""
    import v18_letters_truth as T, v18_letters as L
    f=f"data/csafe/{w}_s01_pLND_r01.png"; r=T.csafe(w,want=True)
    if r is None: return None
    g=cv2.imread(f,0); ang=L.estimate_skew_deg(L.binarize(L.even_ink(g))); h,ww=g.shape
    if abs(ang)>=.3: g=cv2.warpAffine(g,cv2.getRotationMatrix2D((ww/2,h/2),ang,1),(ww,h),borderValue=255)
    p=M.scan_pasted_page(g,r[1],r[2],TEXT,seed=seed); return None if p is None else ink_of(cv2.resize(p,None,fx=LONG/max(g.shape),fy=LONG/max(g.shape),interpolation=cv2.INTER_AREA))
def form(g,how,*who):
    if how=="chat":
        import v18_conditions_review as c; return c.recapture(g,random.Random(sd(*who,how)))
    if how=="photo":
        from v18_photo import photo; return photo(g,rng(*who,how))
    return g

def page(kind,a,seed=0,sheet_of=None):
    """One page before the camera. a: the person, or the number of the font (then sheet_of says whose paper)."""
    if kind=="human": return human(a)
    i=dict(font=lambda:font(a,seed),fontwarp=lambda:font(a,seed,.035,.5),mono=lambda:mono(a,seed),redraw=lambda:redraw(a,seed),smooth=lambda:smooth(a,seed),pasted=lambda:pasted(a,seed))[kind](); return None if i is None else put(i,sheet_of or a)
def lines(g,most=8,who=""):
    """Up to 8 lines as the reader sees them: 64 rows, at most 640 wide, uint8."""
    from hwsd.detector.lines import normalize_text_height; from hwsd.preprocess.pipeline import page_lines
    L=[normalize_text_height(l) for l in page_lines(g,rescue=True)]; L=[l for l in L if l.shape[1]>=128]; n=len(L); k=sorted(rng("lines",who).permutation(n)[:most]) if n else []; out=[]
    for i in k: l=L[i]; x=int(rng("cut",who,i).integers(0,max(l.shape[1]-639,1))); l=l[:,x:x+640]; out.append(np.pad(l,((0,0),(0,640-l.shape[1])),constant_values=255) if l.shape[1]<640 else l)
    return n,np.array(out,np.uint8) if out else np.zeros((0,64,640),np.uint8)
