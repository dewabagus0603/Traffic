# Train PKJI 5-class YOLO on the laptop GPU (AMP, auto batch, RAM cache)
import sys
from ultralytics import YOLO
if __name__ == '__main__':
  split, epochs, model, imgsz = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4])
  R = 'D:/06_Project/03_Pribadi/202611_CVSIG/'
  m = YOLO(R + 'models/' + model)
  m.train(data=R + f'datasets/{split}/data.yaml', epochs=epochs, imgsz=imgsz, batch=int(sys.argv[5]) if len(sys.argv) > 5 else 4, device=0, amp=True,
          cache='ram', workers=2, project=R + 'runs', name=split, exist_ok=True, patience=0,
          mosaic=1.0, close_mosaic=5, fliplr=0.5, scale=0.3, degrees=0, plots=True, verbose=False)
