# Data card — PlantVillage (LeafScan)

## Source
| Item | Value |
|---|---|
| Dataset | PlantVillage (color images), 38 classes |
| Mirror used (D-01, DEC-006) | Kaggle `mohitsingh1804/plantvillage` (pre-split `train/` + `val/`, merged back into one folder per class) |
| Archive | `plantvillage.zip`, 857 MB, SHA-256 `3a147dd816784ac07bdabc4a9955cb116df7c789d0af4438f655b43eca9a5afb` |
| Retrieved | 2026-12-12 with `kaggle 2.2.5` (`make data` / `python scripts/download_data.py`) |
| Original study | Hughes, D. P. & Salathé, M. (2015). *An open access repository of images on plant health to enable the development of mobile disease diagnostics.* arXiv:1511.08060 |
| Related Mendeley record | Pandian, J. A. & Gopal, G. (2019). *Data for: Identification of Plant Leaf Diseases Using a 9-layer Deep Convolutional Neural Network.* Mendeley Data, V1. doi:10.17632/tywbtsjrjv.1 |

## License (verified 2026-12-12)
- Mendeley record `tywbtsjrjv/1`: the page states **CC0 1.0**. That record is the
  *augmented* 39-class version (61,486 images incl. `Background_without_leaves`), derived from PlantVillage.
- Kaggle mirror `mohitsingh1804/plantvillage`: **no license stated** in its metadata (API returned none).
- Practice in this project: images are never redistributed (git-ignored); always cite Hughes & Salathé (2015).
  Status of the original PlantVillage image license: unverified.
- The MIT license of this repository covers the code only, not these images, the field photos or the leaf photos in the figures.

## Contents
- 54,305 images, 38 classes, 14 crops: Apple, Blueberry, Cherry_(including_sour), Corn_(maize), Grape, Orange, Peach, Pepper,_bell, Potato, Raspberry, Soybean, Squash, Strawberry, Tomato.
- Labels = folder names (`<Crop>___<condition>`); `healthy` classes included.
- Every image is 256 × 256 px. Formats: 54,304 JPEG (RGB) + 1 PNG (RGBA, a screenshot:
  `Pepper,_bell___healthy/...Screen Shot 2015-05-06 at 4.01.13 PM.png`). Extensions: `.JPG` 52,803, `.jpg` 1,500, `.jpeg` 1, `.png` 1.
- The often quoted count is 54,303, two images fewer; the quality checks could not identify the two.
- Imbalance: smallest class `Potato___healthy` (152), largest `Orange___Haunglongbing_(Citrus_greening)` (5,507), ratio 36.2×.
- Known limitation: lab photos, single leaf on a plain background → risk of background shortcut learning.

## Per-class counts
| Class | Images |
|---|---|
| Apple___Apple_scab | 630 |
| Apple___Black_rot | 621 |
| Apple___Cedar_apple_rust | 275 |
| Apple___healthy | 1645 |
| Blueberry___healthy | 1502 |
| Cherry_(including_sour)___Powdery_mildew | 1052 |
| Cherry_(including_sour)___healthy | 854 |
| Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot | 513 |
| Corn_(maize)___Common_rust_ | 1192 |
| Corn_(maize)___Northern_Leaf_Blight | 985 |
| Corn_(maize)___healthy | 1162 |
| Grape___Black_rot | 1180 |
| Grape___Esca_(Black_Measles) | 1383 |
| Grape___Leaf_blight_(Isariopsis_Leaf_Spot) | 1076 |
| Grape___healthy | 423 |
| Orange___Haunglongbing_(Citrus_greening) | 5507 |
| Peach___Bacterial_spot | 2297 |
| Peach___healthy | 360 |
| Pepper,_bell___Bacterial_spot | 997 |
| Pepper,_bell___healthy | 1478 |
| Potato___Early_blight | 1000 |
| Potato___Late_blight | 1000 |
| Potato___healthy | 152 |
| Raspberry___healthy | 371 |
| Soybean___healthy | 5090 |
| Squash___Powdery_mildew | 1835 |
| Strawberry___Leaf_scorch | 1109 |
| Strawberry___healthy | 456 |
| Tomato___Bacterial_spot | 2127 |
| Tomato___Early_blight | 1000 |
| Tomato___Late_blight | 1909 |
| Tomato___Leaf_Mold | 952 |
| Tomato___Septoria_leaf_spot | 1771 |
| Tomato___Spider_mites Two-spotted_spider_mite | 1676 |
| Tomato___Target_Spot | 1404 |
| Tomato___Tomato_Yellow_Leaf_Curl_Virus | 5357 |
| Tomato___Tomato_mosaic_virus | 373 |
| Tomato___healthy | 1591 |

## Not in this folder
- `data/field_samples/`: 20–40 real-world photos for the field check (Phase 7, D-04). Never used for training or tuning.
- `data/processed/`: split manifests (Phase 3).

## Field-check photos (Phase 7, D-04, DEC-013)
- 40 photos, 26 of our classes, from PlantDoc (`pratikkayal/PlantDoc-Dataset`, pinned commit, `test/` folder),
  chosen by a seeded round-robin; per-photo source, license note and visible marks in `data/field_samples/README.md`.
- PlantDoc is distributed under CC BY 4.0 but built from internet-scraped images (19 of 40 carry a visible
  watermark or credit): photos stay local and are never published; only aggregate numbers are.
- Never used for training, tuning or fitting.
