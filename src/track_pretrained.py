# Pass-0: COCO-pretrained YOLO11x + BoT-SORT on GPU -> raw tracklets (for GT bootstrap)
import sys, json, cv2
from ultralytics import YOLO
vid, out = sys.argv[1], sys.argv[2]
m = YOLO('models/yolo11x.pt')
rows = []
for i, r in enumerate(m.track(vid, stream=True, device=0, half=True, imgsz=1920, conf=0.10, iou=0.6,
                              classes=[1, 2, 3, 5, 7], tracker='botsort.yaml', persist=True, verbose=False)):
    b = r.boxes
    if b.id is None: continue
    for xyxy, c, cf, tid in zip(b.xyxy.tolist(), b.cls.tolist(), b.conf.tolist(), b.id.tolist()):
        rows.append([i, int(tid), int(c), round(cf, 3)] + [round(v, 1) for v in xyxy])
json.dump(rows, open(out, 'w'))
print(vid, 'frames', i + 1, 'dets', len(rows), 'tracks', len({r[1] for r in rows}))
