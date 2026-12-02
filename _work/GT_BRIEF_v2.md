# GT RE-ANNOTATION BRIEF v2 (dense, full-res) — CVSIG traffic counting

Project root: D:\06_Project\03_Pribadi\202611_CVSIG   Python: .venv\Scripts\python.exe (run from project root)
Scene: fixed CCTV, 4-arm intersection near Semen Indonesia plant (Tuban). 1920x1080, 30 fps.
- V1 = _work\videos\PaOOhJ27NrA.mp4 (1551 frames), zones _work\zones_v1.json
- V2 = _work\videos\-fiqBEPs49U.mp4 (1558 frames), zones _work\zones_v2.json
Zone colours in images: red=TIMUR, yellow=SELATAN, green=BARAT, blue=UTARA, white=KOTAK (centre).

## Why this re-annotation exists (the user caught real errors — do not repeat them)
- V1-05 SM (red helmet, f~40-150): was logged "KOTAK -> OUT_OF_VIEW". TRUE path: UTARA -> BARAT. It came from the near road (UTARA) hidden behind the black billboard, then rode into BARAT.
- V1-21 SM (f~1096-1135): was logged "TIMUR -> OUT_OF_VIEW". TRUE: TIMUR -> BARAT. It entered BARAT at the right edge behind the gate pillars (~36 s).
- Lessons: (1) never write origin KOTAK for a vehicle that pops out from behind an occluder (billboard, truck, pole) - step BACKWARDS frame by frame to find where it came from; (2) never write OUT_OF_VIEW without checking the right-edge gate-pillar area (BARAT), the billboard (UTARA) and the left edge (TIMUR) every 5 frames at full resolution; (3) small far-road motorbikes are easy to miss - scan every 5 frames.

## Tool (use it, it is fast)
  .venv\Scripts\python.exe src\ann_view.py V1 <frame> [x1 y1 x2 y2] [--zoom 2] --out <scratch>\a.jpg
  .venv\Scripts\python.exe src\ann_view.py V1 strip <f_from> <f_to> <x1> <y1> <x2> <y2> [--step 5] [--zoom 1] --out <scratch>\s.jpg
It draws zone outlines and yellow candidate boxes with IDs "C###" = tracklets from a GPU tiled detector run every 5 frames
(file _work\cand_V1.json / cand_V2.json: list of {cid,f0,f1,cls,disp,boxes:[[frame,x1,y1,x2,y2,conf,coco_cls]]}).
Candidates include false positives (fence, billboard, parked bikes, yard trucks) and one vehicle may be split into several cids
or a cid may jump between vehicles. Then load the image with vision_analyze. Keep crops <= ~1500 px wide, zoom small areas 2-3x.
Always use full-res crops; do not judge small riders from whole-frame views.

## Classes (PKJI 2023, 5 only)
SM motorbike (2/3 wheel); MP car/MPV/SUV/minibus/pickup/light box <=5.5 m 4 wheels; KS 2-axle medium truck (6 wheels, engkel/colt diesel/2-axle dump) or medium bus;
BB big bus; TB truck >2 axles / tronton / trailer / semi-trailer / tanker. Bicycles and pedestrians are NOT counted.
Count only vehicles moving on the road. Exclude: parked motorbikes bottom-right (V1), vehicles that never move, trucks inside the factory yard that never enter road zones.
V2 dark pickup: COUNTED as MP while it moves (f0-~540), exits to TIMUR.

## Zone rules
origin_zone = first arm zone (TIMUR/SELATAN/BARAT/UTARA) where the vehicle's ground-contact point (bottom-centre) is, tracing back through occlusions.
exit_zone = arm zone it ends in after leaving origin (KOTAK if it is still in the centre at video end; STILL_IN_ZONE if it never leaves origin).
Use KOTAK_AT_START only if it is already in the centre at frame 0. OUT_OF_VIEW is allowed only with explicit evidence frames showing it cannot be in any arm.

## Output per vehicle (JSON list) — write to the file named in your task
{"key":"V1-s2-07", "cls":"SM", "first_frame":int, "last_frame":int,
 "segments":[{"cid":"C123","f_from":int,"f_to":int}],          # candidate tracklet pieces that are THIS vehicle (only the frame range where the cid is on it)
 "manual_kf":[[frame,x1,y1,x2,y2], ...],                         # your own boxes (full-res px) every 5 frames wherever no candidate covers it, incl. while partly hidden
 "occluded":[[f_from,f_to], ...],                                # spans where it is fully hidden (position is interpolated)
 "origin_zone":"...", "exit_zone":"...", "confidence":"high|low", "evidence":"frames checked for origin & exit", "notes":"..."}
Coverage requirement: from first_frame to last_frame every 5-frame step must be covered by a segment, a manual_kf, or an occluded span.
Also return a list "excluded" (moving-looking candidates you rejected and why).
