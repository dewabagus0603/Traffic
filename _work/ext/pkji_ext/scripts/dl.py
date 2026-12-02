import json,os,sys
from concurrent.futures import ThreadPoolExecutor
import gdown
ROOT=r'D:\06_Project\03_Pribadi\202611_CVSIG\_work\ext\indotraffic_raw'
t=json.load(open(r'D:\06_Project\03_Pribadi\202611_CVSIG\_work\ext\indotraffic_tree.json'))
mode=sys.argv[1]
def want(p):
    q=p.replace('\\','/')
    if mode=='labels': return q.split('/')[0] in('train','valid','test') and '/labels/' in q or q in('data.yaml','README.dataset.txt')
    if mode=='images':
        names=set(open(sys.argv[2]).read().split())
        return '/images/' in q and q.split('/')[0] in('train','valid','test') and os.path.splitext(q.split('/')[-1])[0] in names
def get(a):
    i,p=a
    dst=os.path.join(ROOT,p)
    if os.path.exists(dst) and os.path.getsize(dst)>0: return 1
    os.makedirs(os.path.dirname(dst),exist_ok=True)
    for _ in range(3):
        try:
            if gdown.download(id=i,output=dst,quiet=True): return 1
        except Exception as e: pass
    return 0
items=[(i,p) for i,p in t if want(p)]
print(len(items),flush=True)
with ThreadPoolExecutor(16) as ex: r=list(ex.map(get,items))
print('ok',sum(r),'fail',len(r)-sum(r))
