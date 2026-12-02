# Render GT verification video: GT id + class + origin->exit on linked tracker boxes; zone overlay; side table
import json, cv2, numpy as np, collections, sys
P = 'D:/06_Project/03_Pribadi/202611_CVSIG/_work/'
v = sys.argv[1]
vid, zf = {'V1': ('PaOOhJ27NrA', 'zones_v1.json'), 'V2': ('-fiqBEPs49U', 'zones_v2.json')}[v]
GT = json.load(open(P + f'gt/gt_{v.lower()}_final.json'))
Z = json.load(open(P + zf))['zones']
ZC = {'TIMUR': (0, 0, 255), 'SELATAN': (0, 230, 255), 'BARAT': (0, 200, 0), 'UTARA': (255, 60, 0), 'KOTAK': (40, 40, 40)}
CC = {'SM': (255, 0, 255), 'MP': (0, 255, 0), 'KS': (0, 165, 255), 'BB': (255, 255, 0), 'TB': (0, 0, 255)}
t2g = {t: g for g in GT for t in g['track_ids']}
F = collections.defaultdict(list)
for f, tid, c, cf, x1, y1, x2, y2 in json.load(open(P + f'trk0_{vid}.json')):
    if tid in t2g: F[f].append((t2g[tid], (x1, y1, x2, y2)))
cap = cv2.VideoCapture(P + f'videos/{vid}.mp4')
out = cv2.VideoWriter(P + f'gt/GT_verify_{v}.mp4', cv2.VideoWriter_fourcc(*'mp4v'), 30, (1920, 1080))
i = 0
while True:
    ok, fr = cap.read()
    if not ok: break
    ov = fr.copy()
    for k, p in Z.items(): cv2.fillPoly(ov, [np.int32(p)], ZC[k])
    fr = cv2.addWeighted(ov, 0.18, fr, 0.82, 0)
    for k, p in Z.items(): cv2.polylines(fr, [np.int32(p)], True, ZC[k], 2)
    drawn = set()
    for g, (x1, y1, x2, y2) in F[i]:
        if g['gid'] in drawn: continue
        drawn.add(g['gid']); col = CC[g['cls']]
        cv2.rectangle(fr, (int(x1), int(y1)), (int(x2), int(y2)), col, 3)
        lab = f"{g['gid']} {g['cls']} {g['origin_zone'][:7]}>{g['exit_zone'][:7]}"
        cv2.putText(fr, lab, (int(x1), int(y1) - 8), 0, 0.8, (0, 0, 0), 5); cv2.putText(fr, lab, (int(x1), int(y1) - 8), 0, 0.8, col, 2)
    # untracked or currently-untracked active GT: dashed hint at first bbox for first 45 frames
    for g in GT:
        if g['gid'] not in drawn and g['first_frame'] <= i <= g['first_frame'] + 45:
            x1, y1, x2, y2 = map(int, g['bbox_first'])
            cv2.rectangle(fr, (x1, y1), (x2, y2), CC[g['cls']], 1)
            cv2.putText(fr, g['gid'] + ' ' + g['cls'] + ' (manual)', (x1, y1 - 6), 0, 0.7, CC[g['cls']], 2)
    active = [g for g in GT if g['first_frame'] <= i <= g['last_frame']]
    cv2.rectangle(fr, (0, 0), (560, 40 + 28 * len(active)), (0, 0, 0), -1)
    cv2.putText(fr, f'GT {v}  frame {i}  t={i/30:5.1f}s', (10, 28), 0, 0.8, (255, 255, 255), 2)
    for j, g in enumerate(active):
        cv2.putText(fr, f"{g['gid']} {g['cls']} {g['origin_zone']}>{g['exit_zone']}", (10, 58 + 28 * j), 0, 0.65, CC[g['cls']], 2)
    out.write(fr); i += 1
out.release(); print('frames', i)
