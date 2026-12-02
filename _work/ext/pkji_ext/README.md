# pkji_ext — external BB/KS enrichment (IndoTraffic subset)

YOLO format, class ids: 0=SM, 1=MP, 2=KS, 3=BB, 4=TB. Images in `images/`, labels in `labels/`, 178 images (1920x1080-ish CCTV/ATCS frames, elevated view, Indonesia).
No `data.yaml` is provided (this folder is meant to be merged into the main dataset).

## Source
- **IndoTraffic: Indonesian Mixed Traffic Vehicle Detection Dataset** (Suartawan et al., Politeknik Transportasi Darat Bali, 2025). Roboflow project `trafficheterogen/poltradadataset` v8.
- License: **CC BY 4.0** (attribution required). Zenodo record 10.5281/zenodo.17722304 (files are *restricted* there, not downloadable). Used the public mirror linked in https://github.com/ekasuartawan82/indotraffic-dataset (Google Drive folder `1arD3geb3A8kQcyp5WXzTWn21AdumD5It`, downloaded with gdown, no login).
- Raw download (labels of train/valid/test + 607 bus-containing images) is in `../indotraffic_raw/`.

## Original classes -> PKJI
Source: 0 Bus, 1 Mobil Penumpang, 2 Pejalan Kaki, 3 Sepeda Motor, 4 Truck, 5 Unmotorized.
| Source class | Result |
|---|---|
| Sepeda Motor | -> 0 SM (automatic) |
| Mobil Penumpang | -> 1 MP (automatic) |
| Pejalan Kaki, Unmotorized | dropped |
| **Bus** | source does NOT separate big/medium/mini. Each instance in frames containing a bus was **visually reviewed**; only clearly full-size buses -> 3 BB. Mini/micro buses, Trans-Jogja/teal medium-looking buses, blurry ones = unresolved |
| **Truck** | source mixes angkot/minibus, pickups, 2-axle, 3+ axle. Visually reviewed in the same frames: confident Canter/Colt-Diesel-type 6-wheel box/dump -> 2 KS; container semi-trailer/car-carrier -> 4 TB; one pickup flatbed -> 1 MP. Everything else unresolved |
| unresolved Bus/Truck with box width >= 50 px | **gray-masked (RGB 114) in the image and no label written**, so they are not trained as background. Smaller unresolved instances are left unlabeled and unmasked (small residual label noise) |

Only frames containing at least one reviewed BB/KS/TB/MP-pickup instance were kept (178 of 259 unique bus frames; augmented Roboflow duplicates `.rf.<hash>` collapsed to one variant per frame).
Review was by one reviewer (LLM) looking at crop montages, single-pass, not double annotated: treat BB as ~high confidence, KS/TB as moderate. 175 gray boxes inserted across images.

## Instance counts (computed by scripts/count.py -> stats.json)
| Class | Instances |
|---|---|
| SM | 4994 |
| MP | 1844 |
| KS | 16 |
| BB | 201 |
| TB | 3 |

Targets (>=300 BB, >=300 KS) NOT met: BB 201, KS 16. Source has no axle/size-level truck labels, so KS cannot be recovered at scale without a source that separates it (e.g. Roboflow datasets listed in the report, which need an API key).
Note SM/MP are numerous because they are labeled everywhere in these frames; subsample or use only images with BB/KS if you want to avoid skewing the main data.

## Scripts (`scripts/`)
dl.py (gdown downloader), tool.py (item list + review montage builder), build.py (verdict lists B/K/T/MP by item index -> labels/masks), count.py (instance counter).
