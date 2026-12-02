# SPEC — CVSIG Traffic Counting (Semen Indonesia Gresik, Simpang Tersus Tuban)

Project root: D:\06_Project\03_Pribadi\202611_CVSIG   (venv: .venv, Python 3.11, torch CUDA, ultralytics)
GPU: RTX 3050 Laptop 6 GB — all training/inference on GPU (device=0).

## Sources
- Videos (YouTube, 1920x1080, 30 fps, ~52 s each): _work/videos/PaOOhJ27NrA.mp4 (V1), _work/videos/-fiqBEPs49U.mp4 (V2)
- Vehicle classes: PKJI 2023 Tabel 1-1 (PDF p.5): SM, MP, KS, BB, TB (5 classes only, NO UM)
  - SM: motor roda 2/3, <2.5 m
  - MP: sedan, jeep, minibus, mikrobus, pickup, truk kecil (<=5.5 m)
  - KS: bus sedang / truk 2 sumbu <=9 m (bus tanggung, metromini, truk sedang)
  - BB: bus besar 2-3 gandar <=12 m
  - TB: truk >2 sumbu, truk gandeng, truk tempel/trailer/semi-trailer
- Zones: Mapping-Jalur-SIG.png (matches V1 camera). Red=TIMUR, Yellow=SELATAN, Green=BARAT, Blue=UTARA, Black=KOTAK
  - _work/zones_v1.json (extracted from mapping outlines), _work/zones_v2.json (V2 camera differs; hand-drawn draft, user must verify)

## User decisions (2026-12-01)
1. Ground truth: Chief/agents build manual GT per vehicle for both videos; user verifies table. Training uses frames from both videos; test = held-out time segments not used in training.
2. Classes: 5 PKJI classes.
3. Level 1 accuracy = per vehicle: vehicle detected AND class correct / total GT vehicles. Target >= 99%.
4. Level 2 count = ORIGIN arm: vehicle first in zone X, then moves to a different zone -> "keluar dari X". Per class per arm. Target >= 99%.
5. Count only moving vehicles on the road. Exclude parked motorbikes bottom-right, trucks behind fence / factory yard, parked pickup V2 left.
6. Each passed level -> record annotated output video for user verification.

## User decisions (round 2)
7. BB has 0 samples, KS ~3 in videos -> ADD public Indonesian vehicle dataset (Roboflow etc.) to TRAINING only, to enrich BB/KS. 99% test stays ONLY on the 2 YouTube videos.
8. Evaluation = 4-fold time cross-validation (videos cut into 4 time chunks; train on 3 (+public data), test on 1; repeat 4x). Accuracy over ALL GT vehicles.
9. V2 dark pickup: COUNT as MP for its moving part (f0-~550), exits to TIMUR.
10. Level 2: vehicles that never leave origin, or in KOTAK at frame 0 (unknown origin) -> NOT counted in L2, still counted in L1.
11. GT V1-05 (SM red helmet) corrected by user: UTARA -> BARAT. Lesson: the black billboard hides the near road; riders appearing above it came from UTARA side.
12. User ordered a FULL GT re-annotation: dense keyframes every 5 frames, full-res zoomed crops, plus GPU tiled detection; each vehicle sent to user for checking.
13. GT V1-21 (SM) corrected by user: TIMUR -> BARAT (enters BARAT at right edge behind gate pillars, ~36 s). Lesson: OUT_OF_VIEW exits near the right edge are usually BARAT; check the pillar area.
14. External training data = IndoTraffic only (CC BY 4.0, 178 img: BB 201, KS 16, TB 3). User accepts KS remains weak. No Roboflow.
15. 2026-12-02: 8-agent re-annotation failed (HTTP 429 then 401 token revoked), no output. User refreshed token; re-run in batches of 2 subagents with incremental saves. Training starts only after user approves the new GT.
