# GT ANNOTATION BRIEF (Level 1 + Level 2 ground truth)

Project: D:\06_Project\03_Pribadi\202611_CVSIG   Python with cv2: D:\06_Project\03_Pribadi\202611_CVSIG\.venv\Scripts\python.exe
Scene: fixed CCTV looking at a 4-arm unsignalised intersection near Semen Indonesia plant, Tuban. 1920x1080, 30 fps, ~52 s.

Videos:
- V1 = _work\videos\PaOOhJ27NrA.mp4 (1551 frames). Zones: _work\zones_v1.json. Review frames: _work\rev_frames_v1\fNNNNN.jpg (every 15 frames, 1600x900, pretrained YOLO11x+BoT-SORT boxes with track IDs; yellow=truck, green=car, magenta=moto)
- V2 = _work\videos\-fiqBEPs49U.mp4 (1558 frames). Zones: _work\zones_v2.json. Review frames: _work\rev_frames_v2\
- Zone colour outlines on review frames: red=TIMUR, yellow=SELATAN, green=BARAT, blue=UTARA, white=KOTAK (center box)
- Raw tracks: _work\trk0_<videoid>.json rows [frame, track_id, coco_cls(2 car,3 moto,5 bus,7 truck,1 bicycle), conf, x1,y1,x2,y2] in 1920x1080 px.
- Full-res pixels: read the mp4 with cv2 (cap.set(cv2.CAP_PROP_POS_FRAMES, n)) and crop/zoom to check class details (axles, length). Write any scratch images ONLY to the scratch folder given in your task.

Classes (PKJI 2023, only these 5):
- SM = sepeda motor (2/3 wheel motorbike, incl. motor with sidecar/load).
- MP = mobil penumpang: sedan, MPV, SUV, jeep, minibus, pickup, small box/light truck (<=5.5 m, 4 wheels).
- KS = kendaraan sedang: 2-axle medium truck (6-wheel, e.g. engkel / colt diesel / 2-axle dump truck), medium bus (<=9 m).
- BB = bus besar (big bus 2-3 axles, <=12 m).
- TB = truk berat: truck with >2 axles (tronton 3-axle, 4-axle), truck-trailer, semi-trailer, tanker/bulk trailer.
If axle count is not visible, judge by length/cabin: long rigid body with tandem rear = TB; short 6-wheel body = KS. Write your reasoning in 'notes' when unsure and set confidence 'low'.

Counting rules (user decisions):
- Count ONLY vehicles MOVING on the public road / intersection. EXCLUDE parked motorbikes bottom-right, vehicles parked whole video, trucks behind the fence / inside factory yard that never enter the road zones, people walking.
- A vehicle is one physical object even if the pretrained tracker split it into several IDs or missed it. Link ALL pretrained track IDs that belong to the vehicle; if it was never boxed, still list it with track_ids [] and a rough bbox at first_frame.
- origin_zone = first of TIMUR/SELATAN/BARAT/UTARA where its ground-contact point (bottom-centre) is first seen; exit = it leaves the origin zone into a different zone (KOTAK or another arm). Record exit_zone = the final arm zone it ends in (or KOTAK / OUT_OF_VIEW / STILL_IN_ZONE if it never reaches another arm). Vehicles already in KOTAK at frame 0: origin_zone 'KOTAK_AT_START'.
- Vehicles present at the very start or end, partially visible, are still listed (flag partial=true).
