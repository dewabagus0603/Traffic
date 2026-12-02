# Annotation helper for GT re-annotation.
# Usage:
#   python src/ann_view.py V1 <frame> [x1 y1 x2 y2] [--zoom 2] [--out path.jpg]
#   python src/ann_view.py V1 strip <f_from> <f_to> <x1> <y1> <x2> <y2> [--step 5] [--out path.jpg]
# Draws zone outlines and every candidate tracklet box (cid) from _work/cand_<V>.json present at that frame.
import sys, json, cv2, numpy as np, os
R = 'D:/06_Project/03_Pribadi/202611_CVSIG/_work/'
V = sys.argv[1]
vid, zf = {'V1': ('PaOOhJ27NrA', 'zones_v1.json'), 'V2': ('-fiqBEPs49U', 'zones_v2.json')}[V]
args = sys.argv[2:]
def opt(name, default):
    if name in args:
        i = args.index(name); v = args[i + 1]; del args[i:i + 2]; return v
    return default
zoom = float(opt('--zoom', 1)); outp = opt('--out', None); step = int(opt('--step', 5))
Z = json.load(open(R + zf))['zones']
ZC = {'TIMUR': (0, 0, 255), 'SELATAN': (0, 230, 255), 'BARAT': (0, 200, 0), 'UTARA': (255, 60, 0), 'KOTAK': (255, 255, 255)}
C = json.load(open(R + f'cand_{V}.json'))
byf = {}
for t in C:
    for b in t['boxes']: byf.setdefault(b[0], []).append((t['cid'], b))
def frame(n):
    cap = cv2.VideoCapture(R + f'videos/{vid}.mp4'); cap.set(cv2.CAP_PROP_POS_FRAMES, n); ok, im = cap.read(); return im
def draw(im, n):
    for k, p in Z.items(): cv2.polylines(im, [np.int32(p)], True, ZC[k], 2)
    near = [k for k in byf if abs(k - n) <= 2]
    for k in near:
        for cid, b in byf[k]:
            x1, y1, x2, y2 = map(int, b[1:5])
            cv2.rectangle(im, (x1, y1), (x2, y2), (0, 255, 255), 1)
            cv2.putText(im, cid, (x1, max(12, y1 - 3)), 0, 0.5, (0, 0, 0), 3); cv2.putText(im, cid, (x1, max(12, y1 - 3)), 0, 0.5, (0, 255, 255), 1)
    return im
if args[0] == 'strip':
    f0, f1, x1, y1, x2, y2 = map(int, args[1:7])
    cap = cv2.VideoCapture(R + f'videos/{vid}.mp4'); cap.set(cv2.CAP_PROP_POS_FRAMES, f0); tiles = []
    for n in range(f0, f1 + 1):
        ok, im = cap.read()
        if not ok: break
        if (n - f0) % step: continue
        im = draw(im, n)[y1:y2, x1:x2]
        im = cv2.resize(im, None, fx=zoom, fy=zoom)
        cv2.putText(im, f'f{n}', (4, 22), 0, 0.7, (0, 0, 0), 4); cv2.putText(im, f'f{n}', (4, 22), 0, 0.7, (255, 255, 255), 2)
        tiles.append(im)
    cols = max(1, min(4, 1600 // tiles[0].shape[1]))
    while len(tiles) % cols: tiles.append(np.zeros_like(tiles[0]))
    img = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
else:
    n = int(args[0]); im = draw(frame(n), n)
    if len(args) >= 5:
        x1, y1, x2, y2 = map(int, args[1:5]); im = im[y1:y2, x1:x2]
    img = cv2.resize(im, None, fx=zoom, fy=zoom)
    cv2.putText(img, f'{V} f{n}', (6, 26), 0, 0.8, (255, 255, 255), 2)
outp = outp or os.path.join(os.environ.get('TMPDIR', R), f'ann_{V}_{args[0]}_{args[1] if len(args) > 1 else ""}.jpg')
cv2.imwrite(outp, img); print(outp, img.shape)
