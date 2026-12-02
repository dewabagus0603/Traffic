# Render review frames: every STEP frames, draw pretrained track boxes + IDs + zone outlines
import sys, json, cv2, numpy as np, collections, os
vid, trk, zfile, outdir, step = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
COCO = {1: 'bic', 2: 'car', 3: 'moto', 5: 'bus', 7: 'truck'}
COL = {'TIMUR': (0, 0, 255), 'SELATAN': (0, 230, 255), 'BARAT': (0, 200, 0), 'UTARA': (255, 60, 0), 'KOTAK': (255, 255, 255)}
Z = json.load(open(zfile))['zones']
F = collections.defaultdict(list)
for f, tid, c, cf, x1, y1, x2, y2 in json.load(open(trk)): F[f].append((tid, c, cf, x1, y1, x2, y2))
os.makedirs(outdir, exist_ok=True)
cap = cv2.VideoCapture(vid); i = 0
while True:
    ok, fr = cap.read()
    if not ok: break
    if i % step == 0:
        for k, p in Z.items(): cv2.polylines(fr, [np.int32(p)], True, COL[k], 1)
        for tid, c, cf, x1, y1, x2, y2 in F[i]:
            col = (0, 255, 255) if c == 7 else (255, 0, 255) if c == 3 else (0, 255, 0)
            cv2.rectangle(fr, (int(x1), int(y1)), (int(x2), int(y2)), col, 2)
            cv2.putText(fr, f'{tid}', (int(x1), int(y1) - 4), 0, 0.9, (0, 0, 0), 5)
            cv2.putText(fr, f'{tid}', (int(x1), int(y1) - 4), 0, 0.9, col, 2)
        cv2.putText(fr, f'frame {i}  t={i/30:.1f}s', (20, 50), 0, 1.5, (0, 0, 0), 6)
        cv2.putText(fr, f'frame {i}  t={i/30:.1f}s', (20, 50), 0, 1.5, (255, 255, 255), 2)
        cv2.imwrite(os.path.join(outdir, f'f{i:05d}.jpg'), cv2.resize(fr, (1600, 900)), [cv2.IMWRITE_JPEG_QUALITY, 85])
    i += 1
print('done', i)
