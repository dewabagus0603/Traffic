import glob,os,re,json,sys
from PIL import Image,ImageDraw
E=r'D:\06_Project\03_Pribadi\202611_CVSIG\_work\ext'
R=E+r'\indotraffic_raw'
OUT=r'C:\Users\Bagus\AppData\Local\hermes\cache\scratch'
def split_of(n):
    for sp in('train','valid','test'):
        if os.path.exists(f'{R}\\{sp}\\labels\\{n}.txt'): return sp
def build(classes, name):
    """items: unique base frames having any bus (class 0); all instances of classes in `classes`"""
    seen=set();items=[]
    for sp in('train','valid','test'):
        for f in sorted(glob.glob(f'{R}\\{sp}\\labels\\*.txt')):
            n=os.path.basename(f)[:-4]; b=re.sub(r'\.rf\.[0-9a-f]+$','',n)
            if b in seen: continue
            L=[l.split() for l in open(f) if l.strip()]
            if any(p[0]=='0' for p in L):
                seen.add(b)
                for k,p in enumerate(L):
                    if p[0] in classes: items.append(dict(n=n,sp=sp,k=k,c=p[0],box=[float(x) for x in p[1:5]]))
    json.dump(items,open(f'{E}\\{name}_items.json','w')); print(len(items))
def montage(name,start,cnt=42,cols=7):
    items=json.load(open(f'{E}\\{name}_items.json'))
    W,H=205,155; rows=(cnt+cols-1)//cols
    M=Image.new('RGB',(W*cols,H*rows))
    for j,it in enumerate(items[start:start+cnt]):
        cx,cy,w,h=it['box']
        im=Image.open(f"{R}\\{it['sp']}\\images\\{it['n']}.jpg").convert('RGB'); iw,ih=im.size
        pad=0.05
        c=im.crop((max(0,int((cx-w/2-pad*w)*iw)),max(0,int((cy-h/2-pad*h)*ih)),int((cx+w/2+pad*w)*iw),int((cy+h/2+pad*h)*ih)))
        c.thumbnail((W-2,H-2)); t=Image.new('RGB',(W,H)); t.paste(c,(1,1)); d=ImageDraw.Draw(t)
        d.rectangle((0,0,44,16),fill=(0,0,0)); d.text((3,2),str(start+j),fill=(255,255,0))
        d.text((3,H-12),f'{w*iw:.0f}px c{it["c"]}',fill=(0,255,0))
        M.paste(t,((j%cols)*W,(j//cols)*H))
    p=f'{OUT}\\{name}_{start}.jpg'; M.save(p,quality=85); print(p)
if __name__=='__main__':
    if sys.argv[1]=='build': build(set(sys.argv[3].split(',')),sys.argv[2])
    else: montage(sys.argv[2],int(sys.argv[3]))
