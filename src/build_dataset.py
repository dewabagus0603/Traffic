# Build YOLO datasets for 4-fold time cross-validation (+ 'all' for the final model) from dense GT2.
# - labels: GT2 per-frame boxes (skip fully-occluded spans), classes 0 SM,1 MP,2 KS,3 BB,4 TB
# - static non-GT vehicles (parked bikes, yard trucks) are painted grey so they are neither positives nor negatives
# - purge: for fold k, frames where any vehicle OWNED by chunk k is visible are removed from training
# - IndoTraffic external images (training only) are added to every split
import json, os, sys, cv2, numpy as np, collections, shutil, random
R = 'D:/06_Project/03_Pribadi/202611_CVSIG/'; W = R + '_work/'
OUT = R + 'datasets/'
CLS = {'SM': 0, 'MP': 1, 'KS': 2, 'BB': 3, 'TB': 4}
VIDS = {'V1': 'PaOOhJ27NrA', 'V2': '-fiqBEPs49U'}
STEP = int(sys.argv[1]) if len(sys.argv) > 1 else 3
K = 4
random.seed(0)

def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    I = ix * iy; U = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - I
    return I / U if U > 0 else 0

info = {}
for v, vid in VIDS.items():
    G = json.load(open(W + f'gt2/final_{v}.json'))
    cap = cv2.VideoCapture(W + f'videos/{vid}.mp4'); N = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    # V2 dark pickup parks after its counted span: keep labelling it (static) as MP until the end
    for g in G:
        if v == 'V2' and g['gid'] == 'V2-01':
            last = g['boxes'][str(g['last_frame'])]
            for f in range(g['last_frame'] + 1, N): g['boxes'][str(f)] = last
    lab = collections.defaultdict(list)  # frame -> [(cls, box)]
    for g in G:
        occ = g.get('occluded') or []
        for f, b in g['boxes'].items():
            f = int(f)
            if any(a <= f <= c for a, c in occ): continue
            lab[f].append((CLS[g['cls']], b, g['gid']))
    # static candidates (grey mask)
    C = json.load(open(W + f'cand_{v}.json'))
    stat = collections.defaultdict(list)
    for t in C:
        if t['disp'] > 40 or t['n'] < 10: continue
        for b in t['boxes']:
            for f in range(b[0] - 2, b[0] + 3): stat[f].append(b[1:5])
    # chunks + ownership
    edges = np.linspace(0, N, K + 1).astype(int)
    chunk = lambda f: int(np.searchsorted(edges, f, side='right') - 1)
    owner = {}
    for g in G:
        cnt = collections.Counter(chunk(f) for f in range(g['first_frame'], g['last_frame'] + 1))
        owner[g['gid']] = cnt.most_common(1)[0][0]
    vis = collections.defaultdict(set)  # frame -> gids visible
    for f, L in lab.items():
        for c, b, gid in L: vis[f].add(gid)
    info[v] = dict(N=N, edges=edges.tolist(), owner=owner)
    # dump all sampled frames once into a pool
    pool = OUT + f'pool/{v}/'; os.makedirs(pool + 'images', exist_ok=True); os.makedirs(pool + 'labels', exist_ok=True)
    f = 0
    while True:
        ok, im = cap.read()
        if not ok: break
        if f % STEP == 0:
            L = lab.get(f, [])
            for s in stat.get(f, []):
                if all(iou(s, b) < 0.05 for _, b, _ in L):
                    x1, y1, x2, y2 = map(int, s); im[max(0, y1):y2, max(0, x1):x2] = 114
            name = f'{v}_{f:05d}'
            cv2.imwrite(pool + f'images/{name}.jpg', im, [cv2.IMWRITE_JPEG_QUALITY, 92])
            with open(pool + f'labels/{name}.txt', 'w') as fh:
                for c, (x1, y1, x2, y2), _ in L:
                    x1, x2 = max(0, x1), min(1920, x2); y1, y2 = max(0, y1), min(1080, y2)
                    if x2 - x1 < 4 or y2 - y1 < 4: continue
                    fh.write(f'{c} {(x1+x2)/3840:.6f} {(y1+y2)/2160:.6f} {(x2-x1)/1920:.6f} {(y2-y1)/1080:.6f}\n')
        f += 1
    info[v]['vis'] = {str(k): sorted(s) for k, s in vis.items()}
json.dump(info, open(OUT + 'folds_info.json', 'w'))

ext = sorted(os.listdir(W + 'ext/pkji_ext/images'))
def write_split(name, train_imgs, val_imgs):
    d = OUT + name + '/'
    shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
    open(d + 'train.txt', 'w').write('\n'.join(train_imgs)); open(d + 'val.txt', 'w').write('\n'.join(val_imgs))
    open(d + 'data.yaml', 'w').write(f"path: {d}\ntrain: {d}train.txt\nval: {d}val.txt\nnames: {{0: SM, 1: MP, 2: KS, 3: BB, 4: TB}}\n")
    print(name, 'train', len(train_imgs), 'val', len(val_imgs))
# external images: copy into pool/EXT
pe = OUT + 'pool/EXT/'; os.makedirs(pe + 'images', exist_ok=True); os.makedirs(pe + 'labels', exist_ok=True)
for e in ext:
    shutil.copy(W + 'ext/pkji_ext/images/' + e, pe + 'images/' + e)
    shutil.copy(W + 'ext/pkji_ext/labels/' + os.path.splitext(e)[0] + '.txt', pe + 'labels/' + os.path.splitext(e)[0] + '.txt')
ext_paths = [pe + 'images/' + e for e in ext]
for k in list(range(K)) + ['all']:
    tr, va = [], []
    for v in VIDS:
        I = info[v]; edges = I['edges']
        test_g = {g for g, o in I['owner'].items() if o == k}
        for f in range(0, I['N'], STEP):
            p = OUT + f'pool/{v}/images/{v}_{f:05d}.jpg'
            c = int(np.searchsorted(edges, f, side='right') - 1)
            if k == 'all':
                (va if f % (STEP * 10) == 0 else tr).append(p); continue
            if c == k: va.append(p)
            elif not (set(I['vis'].get(str(f), [])) & test_g): tr.append(p)
    write_split(f'fold{k}' if k != 'all' else 'all', tr + ext_paths, va)
for v in VIDS: print(v, 'owners', collections.Counter(info[v]['owner'].values()))
