# Tiled high-res detection (SAHI-style) with COCO YOLO11x on GPU, every STEP frames (keyframe seeds for GT)
import sys, json, cv2, torch, time
from ultralytics import YOLO
from torchvision.ops import batched_nms
vid, out, step = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 5
m = YOLO('models/yolo11x.pt')
TW, TH, OV = 800, 480, 160
xs = list(range(0, 1920 - TW + 1, TW - OV)) + [1920 - TW]
ys = list(range(200, 1080 - TH + 1, TH - OV)) + [1080 - TH]
tiles = sorted({(x, y) for x in xs for y in ys})
cap = cv2.VideoCapture(vid); res = []; i = 0; t0 = time.time()
while True:
    ok, fr = cap.read()
    if not ok: break
    if i % step == 0:
        crops = [fr[y:y + TH, x:x + TW] for x, y in tiles]
        rs = m.predict(crops, imgsz=1024, device=0, half=True, conf=0.08, classes=[0, 1, 2, 3, 5, 7], verbose=False)
        rf = m.predict(fr, imgsz=1920, device=0, half=True, conf=0.08, classes=[0, 1, 2, 3, 5, 7], verbose=False)
        B, S, C = [], [], []
        for (x, y), r in zip(tiles + [(0, 0)], list(rs) + list(rf)):
            b = r.boxes
            if len(b) == 0: continue
            bb = b.xyxy.clone(); bb[:, [0, 2]] += x; bb[:, [1, 3]] += y
            B.append(bb); S.append(b.conf); C.append(b.cls)
        if B:
            B = torch.cat(B).float(); S = torch.cat(S).float(); C = torch.cat(C)
            grp = (C == 0).long()
            for k in batched_nms(B, S, grp, 0.5).tolist():
                res.append([i, int(C[k]), round(float(S[k]), 3)] + [round(float(v), 1) for v in B[k]])
        if (i // step) % 30 == 0: print(i, f'{time.time() - t0:.0f}s', flush=True)
    i += 1
json.dump(res, open(out, 'w')); print('done', i, len(res), f'{time.time() - t0:.0f}s', flush=True)
