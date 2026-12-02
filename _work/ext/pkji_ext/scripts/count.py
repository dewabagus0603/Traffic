import glob,collections,os
O=r'D:\06_Project\03_Pribadi\202611_CVSIG\_work\ext\pkji_ext'
names=['SM','MP','KS','BB','TB']
c=collections.Counter(); ci=collections.Counter(); n=0
for f in glob.glob(O+r'\labels\*.txt'):
    n+=1; seen=set()
    for l in open(f):
        p=l.split()
        if p: c[names[int(p[0])]]+=1; seen.add(names[int(p[0])])
    for s in seen: ci[s]+=1
imgs=len(glob.glob(O+r'\images\*.jpg'))
print('images',imgs,'labels',n)
print('instances',{k:c[k] for k in names}); print('images_with_class',{k:ci[k] for k in names})
import json; json.dump(dict(n_images=imgs,per_class_instances={k:c[k] for k in names},images_with_class={k:ci[k] for k in names}),open(O+r'\stats.json','w'),indent=1)
