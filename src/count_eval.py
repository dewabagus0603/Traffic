# Level 1 + Level 2 counting: trained PKJI YOLO + BoT-SORT on GPU, majority-vote class, zone hysteresis, origin-arm count.
# Evaluates per GT vehicle against _work/gt2/final_<V>.json and renders an annotated H.264 video.
import sys, json, cv2, numpy as np, collections, subprocess, os
from ultralytics import YOLO
R = 'D:/06_Project/03_Pribadi/202611_CVSIG/'; W = R + '_work/'
V, weights = sys.argv[1], sys.argv[2]
tag = sys.argv[3] if len(sys.argv) > 3 else 'final'
vid, zf = {'V1': ('PaOOhJ27NrA', 'zones_v1.json'), 'V2': ('-fiqBEPs49U', 'zones_v2.json')}[V]
NAMES = ['SM', 'MP', 'KS', 'BB', 'TB']; ARMS = ['TIMUR', 'SELATAN', 'BARAT', 'UTARA']
Z = {k: np.int32(p) for k, p in json.load(open(W + zf))['zones'].items()}
ZC = {'TIMUR': (0, 0, 255), 'SELATAN': (0, 230, 255), 'BARAT': (0, 200, 0), 'UTARA': (255, 60, 0), 'KOTAK': (40, 40, 40)}
CC = {'SM': (255, 0, 255), 'MP': (0, 255, 0), 'KS': (0, 165, 255), 'BB': (255, 255, 0), 'TB': (0, 0, 255)}
def zone(x, y):
    for k in ARMS + ['KOTAK']:
        if cv2.pointPolygonTest(Z[k], (float(x), float(y)), False) >= 0: return k
    return None
HOLD = 4  # frames a new zone must persist (hysteresis)
m = YOLO(weights)
T = collections.defaultdict(lambda: dict(votes=collections.Counter(), boxes={}, zone=None, cand=None, ccount=0, origin=None, exited=False, exit_to=None, pts=[]))
counted_L1 = {}; L2 = collections.Counter(); events = []
cap = cv2.VideoCapture(W + f'videos/{vid}.mp4'); fps = cap.get(5)
tmp = W + f'out_{V}_{tag}_raw.mp4'
out = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*'mp4v'), fps, (1920, 1080))
for i, r in enumerate(m.track(W + f'videos/{vid}.mp4', stream=True, device=0, half=True, imgsz=1280, conf=0.25, iou=0.6,
                              tracker='botsort.yaml', persist=True, verbose=False)):
    fr = r.orig_img.copy(); b = r.boxes
    if b.id is not None:
        for xyxy, c, cf, tid in zip(b.xyxy.tolist(), b.cls.tolist(), b.conf.tolist(), b.id.int().tolist()):
            x, y = (xyxy[0] + xyxy[2]) / 2, xyxy[3]
            if tid not in T:
                # track stitching: new ID inherits a recently-lost nearby track (occlusion / ID switch)
                best, bd = None, 1e9; w = xyxy[2] - xyxy[0]
                for o in {id(v): v for v in T.values()}.values():
                    if not o['pts'] or o.get('live') == i: continue
                    lf, lx, ly = o['pts'][-1]; gap = i - lf
                    if not (1 <= gap <= 75): continue
                    if len(o['pts']) >= 6:
                        f0, x0, y0 = o['pts'][-6]; vx, vy = (lx - x0) / max(1, lf - f0), (ly - y0) / max(1, lf - f0)
                    else: vx = vy = 0
                    d = np.hypot(x - (lx + vx * min(gap, 30)), y - (ly + vy * min(gap, 30)))
                    if d < max(120, 1.2 * w) and d < bd: best, bd = o, d
                if best is not None: T[tid] = best
                else: T[tid]['rep'] = tid
            t = T[tid]; t['live'] = i; t['votes'][int(c)] += cf; t['boxes'][i] = xyxy
            t['pts'].append((i, x, y))
            z = zone(x, y)
            if z is None: continue
            if t['zone'] is None:
                t['zone'] = z; t['origin'] = z if z in ARMS else None
            elif z != t['zone']:
                if z == t['cand']: t['ccount'] += 1
                else: t['cand'], t['ccount'] = z, 1
                if t['ccount'] >= HOLD:
                    t['zone'] = z
                    if t['origin'] and not t['exited']:
                        t['exited'] = True
                    if z in ARMS and t['origin'] and z != t['origin']: t['exit_to'] = z
            else: t['cand'], t['ccount'] = None, 0
    # moving-track L1 count (>=60 px path) and L2 count on origin exit
    for t in {id(v): v for v in T.values()}.values():
        tid = t['rep']
        if tid not in counted_L1 and len(t['pts']) > 10:
            p = np.array([q[1:] for q in t['pts']]); 
            if np.linalg.norm(p.max(0) - p.min(0)) > 60: counted_L1[tid] = i
        if t['exited'] and not t.get('l2done') and tid in counted_L1:
            t['l2done'] = True; cls = NAMES[t['votes'].most_common(1)[0][0]]
            L2[(cls, t['origin'])] += 1; events.append((i, tid, cls, t['origin']))
    # draw
    ov = fr.copy()
    for k, p in Z.items(): cv2.fillPoly(ov, [p], ZC[k])
    fr = cv2.addWeighted(ov, 0.15, fr, 0.85, 0)
    if b.id is not None:
        for xyxy, tid in zip(b.xyxy.tolist(), b.id.int().tolist()):
            t = T[tid]; cls = NAMES[t['votes'].most_common(1)[0][0]]; col = CC[cls]
            x1, y1, x2, y2 = map(int, xyxy); cv2.rectangle(fr, (x1, y1), (x2, y2), col, 3)
            lab = f"#{tid} {cls} {(t['origin'] or '?')[:3]}{'>' + t['exit_to'][:3] if t['exit_to'] else ''}"
            cv2.putText(fr, lab, (x1, y1 - 8), 0, 0.8, (0, 0, 0), 5); cv2.putText(fr, lab, (x1, y1 - 8), 0, 0.8, col, 2)
    l1 = collections.Counter(NAMES[T[t]['votes'].most_common(1)[0][0]] for t in counted_L1)
    cv2.rectangle(fr, (0, 0), (620, 330), (0, 0, 0), -1)
    cv2.putText(fr, f'{V}  t={i/fps:5.1f}s   LEVEL 1 (jenis)', (10, 30), 0, 0.8, (255, 255, 255), 2)
    cv2.putText(fr, '  '.join(f'{n}:{l1[n]}' for n in NAMES), (10, 62), 0, 0.8, (255, 255, 255), 2)
    cv2.putText(fr, 'LEVEL 2 (keluar dari jalur)   SM MP KS BB TB', (10, 100), 0, 0.7, (255, 255, 255), 2)
    for j, a in enumerate(ARMS):
        cv2.putText(fr, f'{a:8s}' + ''.join(f'{L2[(n, a)]:4d}' for n in NAMES), (10, 135 + 32 * j), 0, 0.75, ZC[a] if a != 'KOTAK' else (255, 255, 255), 2)
    cv2.putText(fr, f'Total L2: {sum(L2.values())}', (10, 300), 0, 0.75, (255, 255, 255), 2)
    out.write(fr)
out.release()
final = W + f'hasil/HASIL_{V}_{tag}.mp4'; os.makedirs(W + 'hasil', exist_ok=True)
subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', '-i', tmp, '-c:v', 'libx264', '-crf', '23', '-preset', 'fast', '-pix_fmt', 'yuv420p', final]); os.remove(tmp)

# ---------- evaluation vs GT2 ----------
G = json.load(open(W + f'gt2/final_{V}.json'))
def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    I = ix * iy; U = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - I
    return I / U if U > 0 else 0
res = []; used = set()
for g in G:
    occ = g.get('occluded') or []
    ov = collections.Counter()
    for f, gb in g['boxes'].items():
        f = int(f)
        if any(a <= f <= c for a, c in occ): continue
        for tid in counted_L1:
            pb = T[tid]['boxes'].get(f)
            if pb and iou(pb, gb) > 0.3: ov[tid] += 1
    tids = [t for t, n in ov.items() if n >= 5]
    best = ov.most_common(1)[0][0] if ov else None
    pcls = NAMES[T[best]['votes'].most_common(1)[0][0]] if best else None
    l1_ok = best is not None and pcls == g['cls']
    l2_gt = g['origin_zone'] in ARMS and g['exit_zone'] not in ('STILL_IN_ZONE',)
    po = T[best]['origin'] if best else None; pex = T[best]['exited'] if best else False
    l2_ok = (l2_gt and l1_ok and po == g['origin_zone'] and pex) or (not l2_gt and not (best and pex and po and l1_ok))
    used.update(tids)
    res.append(dict(gid=g['gid'], gt_cls=g['cls'], pred_cls=pcls, track=best, tracks=tids, L1_ok=l1_ok,
                    gt_origin=g['origin_zone'], gt_exit=g['exit_zone'], pred_origin=po, pred_exited=pex, L2_in_gt=l2_gt, L2_ok=l2_ok))
fp = [t for t in counted_L1 if t not in used]
summary = dict(video=V, weights=weights, n_gt=len(G), L1_correct=sum(r['L1_ok'] for r in res),
               L2_gt=sum(r['L2_in_gt'] for r in res), L2_correct=sum(r['L2_ok'] and r['L2_in_gt'] for r in res),
               L2_nonL2_correct=sum(r['L2_ok'] and not r['L2_in_gt'] for r in res),
               false_tracks=len(fp), L2_counts={f'{c}-{a}': n for (c, a), n in sorted(L2.items())},
               L1_counts=dict(collections.Counter(NAMES[T[t]['votes'].most_common(1)[0][0]] for t in counted_L1)))
json.dump(dict(summary=summary, per_vehicle=res, false_tracks=fp), open(W + f'hasil/eval_{V}_{tag}.json', 'w'), indent=1)
print(json.dumps(summary))
for r in res:
    if not (r['L1_ok'] and r['L2_ok']): print('ERR', r)
