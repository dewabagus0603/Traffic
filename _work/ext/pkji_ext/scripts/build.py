"""Build pkji_ext from IndoTraffic using manual per-instance review verdicts (index = item index in bus_items.json)."""
import json,os,shutil,collections
E=r'D:\06_Project\03_Pribadi\202611_CVSIG\_work\ext'
R=E+r'\indotraffic_raw'
O=E+r'\pkji_ext'
def rng(*a): return set(a)
B=set([12,18,19,20,22,24,26,27,29,30,31,34,35,36,37,38,41,
42,43,44,45,47,48,49,51,52,53,61,62,64,66,70,71,73,
86,89,90,93,95,98,101,102,103,110,111,115,118,121,125,
128,130,131,132,137,138,140,142,150,151,156,164,167,
168,169,172,174,178,182,183,188,189,191,200,201,203,209,
210,225,233,234,237,240,242,243,244,248,250,
253,257,260,264,267,268,269,270,271,275,279,287,288,289,290,291,292,
294,298,301,304,306,312,313,317,318,319,321,322,325,326,327,329,331,332,334,
342,350,354,356,363,366,367,376,377,
378,379,380,382,385,390,394,399,401,403,404,410,413,414,418,
423,428,432,433,434,435,437,442,447,452,460,
462,463,464,465,466,471,474,475,477,488,489,495,496,499,503,
505,508,525,527,529,530,535,536,537,541,544,
546,547,558,561,564,569,570,573,586,
593,598,602,604,607,609,611,613])
K=set([23,59,293,295,299,300,308,310,311,375,429,470,472,486,526,595])
T=set([124,583,584])
MP=set([494])
items=json.load(open(E+r'\bus_items.json'))
from PIL import Image
frames=collections.OrderedDict()
for i,it in enumerate(items): frames.setdefault(it['n'],[]).append((i,it))
SRC2PKJI={'3':0,'1':1}   # SM, MP (source 'Mobil Penumpang')
for d in('images','labels'): os.makedirs(f'{O}\\{d}',exist_ok=True)
nmask=[0];kept=0;dropped=0;reasons=collections.Counter()
for n,L in frames.items():
    sp=L[0][1]['sp']; unresolved=False; has=False; out={}; mask=[]
    for i,it in L:
        w=it['box'][2]*Image.open(f"{R}\\{sp}\\images\\{n}.jpg").size[0]
        if i in B: out[(it['k'])]=3; has=True
        elif i in K: out[it['k']]=2; has=True
        elif i in T: out[it['k']]=4; has=True
        elif i in MP: out[it['k']]=1; has=True
        elif w>=50: unresolved=True; mask.append(it['box'])
    if not has: dropped+=1; reasons['no_kept']+=1; continue
    lines=[]
    for k,l in enumerate(open(f'{R}\\{sp}\\labels\\{n}.txt')):
        p=l.split()
        if not p: continue
        if p[0] in('0','4'):
            if k in out: lines.append(f'{out[k]} '+' '.join(p[1:5]))
        elif p[0] in SRC2PKJI: lines.append(f'{SRC2PKJI[p[0]]} '+' '.join(p[1:5]))
    nm='indotraffic_'+n.replace('.','_')
    from PIL import ImageDraw
    im=Image.open(f'{R}\\{sp}\\images\\{n}.jpg').convert('RGB'); iw,ih=im.size
    dr=ImageDraw.Draw(im)
    for cx,cy,bw,bh in mask: dr.rectangle((int((cx-bw/2)*iw),int((cy-bh/2)*ih),int((cx+bw/2)*iw),int((cy+bh/2)*ih)),fill=(114,114,114))
    im.save(f'{O}\\images\\{nm}.jpg',quality=92)
    nmask[0]+=len(mask)
    open(f'{O}\\labels\\{nm}.txt','w').write('\n'.join(lines)+'\n'); kept+=1
print('masked_boxes',nmask[0]);print('kept',kept,'dropped',dropped,reasons)
