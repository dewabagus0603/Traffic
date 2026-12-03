# Render merged dense GT (gt2/merged_<V>.json): box on every frame, label gid cls origin>exit, zone overlay, side list
# Usage: python src/render_gt2.py V1 [out.mp4] [f_from f_to]
import json, cv2, numpy as np, sys
R = 'D:/06_Project/03_Pribadi/202611_CVSIG/_work/'
V = sys.argv[1]
vid, zf = {'V1': ('PaOOhJ27NrA', 'zones_v1.json'), 'V2': ('-fiqBEPs49U', 'zones_v2.json')}[V]
outp = sys.argv[2] if len(sys.argv) > 2 else R + f'gt2/GT2_verify_{V}.mp4'
fa, fb = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (0, 10 ** 6)
G = json.load(open(R + f'gt2/merged_{V}.json'))
Z = json.load(open(R + zf))['zones']
ZC = {'TIMUR': (0, 0, 255), 'SELATAN': (0, 230, 255), 'BARAT': (0, 200, 0), 'UTARA': (255, 60, 0), 'KOTAK': (40, 40, 40)}
CC = {'SM': (255, 0, 255), 'MP': (0, 255, 0), 'KS': (0, 165, 255), 'BB': (255, 255, 0), 'TB': (0, 0, 255)}
cap = cv2.VideoCapture(R + f'videos/{vid}.mp4'); cap.set(cv2.CAP_PROP_POS_FRAMES, fa)
out = cv2.VideoWriter(outp, cv2.VideoWriter_fourcc(*'mp4v'), 30, (1920, 1080)); i = fa
while i <= fb:
    ok, fr = cap.read()
    if not ok: break
    ov = fr.copy()
    for k, p in Z.items(): cv2.fillPoly(ov, [np.int32(p)], ZC[k])
    fr = cv2.addWeighted(ov, 0.15, fr, 0.85, 0)
    for k, p in Z.items(): cv2.polylines(fr, [np.int32(p)], True, ZC[k], 2)
    act = []
    for g in G:
        b = g['boxes'].get(str(i))
        if b is None: continue
        act.append(g); col = CC[g['cls']]
        occ = any(a <= i <= c for a, c in g['occluded'])
        x1, y1, x2, y2 = map(int, b)
        cv2.rectangle(fr, (x1, y1), (x2, y2), col, 1 if occ else 3)
        lab = f"{g['gid']} {g['cls']} {g['origin_zone'][:7]}>{g['exit_zone'][:7]}" + (' (tertutup)' if occ else '')
        cv2.putText(fr, lab, (x1, y1 - 8), 0, 0.75, (0, 0, 0), 5); cv2.putText(fr, lab, (x1, y1 - 8), 0, 0.75, col, 2)
    cv2.rectangle(fr, (0, 0), (600, 40 + 28 * len(act)), (0, 0, 0), -1)
    cv2.putText(fr, f'GT v2 {V}  frame {i}  t={i/30:5.1f}s', (10, 28), 0, 0.8, (255, 255, 255), 2)
    for j, g in enumerate(act):
        cv2.putText(fr, f"{g['gid']} {g['cls']} {g['origin_zone']}>{g['exit_zone']}", (10, 58 + 28 * j), 0, 0.65, CC[g['cls']], 2)
    out.write(fr); i += 1
out.release(); print('written', outp, i - fa, 'frames')
