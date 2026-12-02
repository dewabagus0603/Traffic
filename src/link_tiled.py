# Link tiled detections (every 5 frames) into candidate tracklets "C###" with a greedy IoU/centre-distance tracker
import sys, json, collections, numpy as np
inp, out = sys.argv[1], sys.argv[2]
COCO = {0: 'person', 1: 'bicycle', 2: 'car', 3: 'moto', 5: 'bus', 7: 'truck'}
D = collections.defaultdict(list)
for f, c, s, x1, y1, x2, y2 in json.load(open(inp)):
    if c == 0: continue
    D[f].append([x1, y1, x2, y2, s, c])
def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    I = ix * iy; U = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - I
    return I / U if U > 0 else 0
tracks = []; active = []; nid = 0
for f in sorted(D):
    dets = sorted(D[f], key=lambda d: -d[4]); used = set(); nxt = []
    for t in active:
        last = t['boxes'][-1]; best, bj = 0, None
        w = last[3] - last[1]
        for j, d in enumerate(dets):
            if j in used: continue
            sc = iou(last[1:5], d[:4])
            cd = np.hypot((d[0] + d[2] - last[1] - last[3]) / 2, (d[3] - last[4]))
            if sc < 0.1 and cd < 0.6 * max(w, 30) * (f - last[0]) / 5: sc = 0.1
            if sc > best: best, bj = sc, j
        if bj is not None and best >= 0.1:
            used.add(bj); d = dets[bj]; t['boxes'].append([f] + [round(v, 1) for v in d[:4]] + [round(d[4], 2), int(d[5])]); nxt.append(t)
        elif f - last[0] <= 15: nxt.append(t)
    for j, d in enumerate(dets):
        if j in used or d[4] < 0.15: continue
        nid += 1; t = {'cid': f'C{nid:03d}', 'boxes': [[f] + [round(v, 1) for v in d[:4]] + [round(d[4], 2), int(d[5])]]}
        tracks.append(t); nxt.append(t)
    active = nxt
res = []
for t in tracks:
    b = np.array([x[1:5] for x in t['boxes']])
    pts = np.c_[(b[:, 0] + b[:, 2]) / 2, b[:, 3]]
    disp = float(np.linalg.norm(pts[-1] - pts[0])); path = float(np.abs(np.diff(pts, axis=0)).sum()) if len(pts) > 1 else 0
    cls = collections.Counter(COCO[x[6]] for x in t['boxes']).most_common(1)[0][0]
    res.append(dict(cid=t['cid'], f0=t['boxes'][0][0], f1=t['boxes'][-1][0], n=len(t['boxes']), cls=cls, disp=round(disp), path=round(path), boxes=t['boxes']))
json.dump(res, open(out, 'w'))
mv = [r for r in res if r['disp'] > 30]
print('tracklets', len(res), 'moving(disp>30px)', len(mv))
