# Summarise raw tracklets: keep moving road tracks, zone sequence, crop sheets for GT review
import sys, json, cv2, numpy as np, collections, os
vid, trk, zfile, outdir = sys.argv[1:5]
COCO = {1: 'bicycle', 2: 'car', 3: 'motorcycle', 5: 'bus', 7: 'truck'}
Z = {k: np.array(v, np.int32) for k, v in json.load(open(zfile))['zones'].items()}
def zone_of(x, y):
    for k in ['TIMUR', 'SELATAN', 'BARAT', 'UTARA', 'KOTAK']:
        if cv2.pointPolygonTest(Z[k], (float(x), float(y)), False) >= 0: return k
    return '-'
rows = json.load(open(trk))
T = collections.defaultdict(list)
for f, tid, c, cf, x1, y1, x2, y2 in rows: T[tid].append((f, c, cf, x1, y1, x2, y2))
os.makedirs(outdir, exist_ok=True)
cap = cv2.VideoCapture(vid)
summ = []
for tid, d in sorted(T.items()):
    d.sort()
    pts = np.array([((r[3] + r[5]) / 2, r[6]) for r in d])  # bottom-centre
    disp = float(np.linalg.norm(pts.max(0) - pts.min(0)))
    zs = [zone_of(*p) for p in pts]
    seq = [z for i, z in enumerate(zs) if i == 0 or z != zs[i - 1]]
    cls = collections.Counter(COCO[r[1]] for r in d).most_common()
    summ.append(dict(tid=tid, f0=d[0][0], f1=d[-1][0], n=len(d), disp=round(disp), seq=seq, cls=cls,
                     conf=round(float(np.mean([r[2] for r in d])), 2),
                     area=round(float(np.median([(r[5] - r[3]) * (r[6] - r[4]) for r in d])))))
json.dump(summ, open(os.path.join(outdir, 'tracks_summary.json'), 'w'), indent=0)
# crop sheet: for each track with displacement > 40 px, 3 crops (start/mid/end)
keep = [s for s in summ if s['disp'] > 40 and s['n'] >= 5]
need = collections.defaultdict(list)
for s in keep:
    d = T[s['tid']]
    for j, r in enumerate((d[0], d[len(d) // 2], d[-1])): need[r[0]].append((s['tid'], j, r))
crops = {}
fi = 0
while need:
    ok, fr = cap.read()
    if not ok: break
    for tid, j, r in need.pop(fi, []):
        x1, y1, x2, y2 = map(int, r[3:]); p = 15
        crops[(tid, j)] = fr[max(0, y1 - p):y2 + p, max(0, x1 - p):x2 + p].copy()
    fi += 1
tiles = []
for s in keep:
    ims = []
    for j in range(3):
        cr = crops[(s['tid'], j)]
        h = 150; cr = cv2.resize(cr, (max(1, int(cr.shape[1] * h / cr.shape[0])), h))
        cr = cv2.resize(cr, (min(cr.shape[1], 220), h)); ims.append(cv2.copyMakeBorder(cr, 0, 0, 0, 220 - cr.shape[1], 0))
    t = np.hstack(ims)
    t = cv2.copyMakeBorder(t, 34, 4, 0, 0, cv2.BORDER_CONSTANT, value=(40, 40, 40))
    cv2.putText(t, f"#{s['tid']} f{s['f0']}-{s['f1']} {s['cls'][0][0]} {'>'.join(s['seq'])}", (4, 24), 0, 0.6, (255, 255, 255), 2)
    tiles.append(t)
for k in range(0, len(tiles), 12):
    g = tiles[k:k + 12]
    while len(g) % 2: g.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(g[i:i + 2]) for i in range(0, len(g), 2)])
    cv2.imwrite(os.path.join(outdir, f'sheet_{k // 12:02d}.jpg'), sheet)
print('tracks', len(summ), 'moving', len(keep))
for s in keep: print(s['tid'], s['f0'], s['f1'], s['n'], s['disp'], s['cls'][:2], '>'.join(s['seq']), s['conf'])
