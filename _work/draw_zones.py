import cv2,numpy as np,json,sys
COL={'TIMUR':(0,0,255),'SELATAN':(0,230,255),'BARAT':(0,200,0),'UTARA':(255,60,0),'KOTAK':(0,0,0)}
def render(bg,zones,out):
    b=cv2.imread(bg); ov=b.copy()
    for k,p in zones.items(): cv2.fillPoly(ov,[np.int32(p)],COL[k])
    v=cv2.addWeighted(ov,0.45,b,0.55,0)
    for k,p in zones.items():
        p=np.int32(p); cv2.polylines(v,[p],True,(0,0,0) if k!='KOTAK' else (255,255,255),3)
        c=p.mean(0).astype(int); cv2.putText(v,k,tuple(c),0,1.2,(255,255,255),3)
    cv2.imwrite(out,v)
if __name__=='__main__':
    z=json.load(open(sys.argv[1]))['zones']; render(sys.argv[2],z,sys.argv[3])
