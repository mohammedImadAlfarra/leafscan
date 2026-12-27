# 2. Data and quality

Numbers below come from `data/raw/download_summary.json`, `reports/data_quality.md` and `reports/eda_summary.json`
(`make data`, `make quality`, `make eda`).

**Source.** PlantVillage colour images (Hughes & Salathé, 2015), downloaded from the Kaggle mirror
`mohitsingh1804/plantvillage` (DEC-006): 54,305 JPEG/PNG files, 38 classes, 14 crops, all 256 × 256 px.
Licensing: a related Mendeley record states CC0 1.0; the Kaggle mirror states no license. Images are
never redistributed; the original study is always cited (`data/README.md`).

**Quality audit.** No file failed a full decode. 21 extra exact copies (same SHA-256, same class) were excluded, and
one file was excluded by hand: an RGBA screenshot of a diseased pepper *fruit* filed under `Pepper,_bell___healthy`.
54,283 images remain.

**Near duplicates.** A 64-bit perceptual hash matched different leaves (even Raspberry vs Soybean) at Hamming distance
2, so a 256-bit pHash was used. An all-pairs search plus visual inspection showed that same-class pairs up to distance
48 were almost always the same leaf photographed again, every inspected cross-class pair was two different leaves, and
from 52 on, chaining merged different leaves into groups of 30–330 images. Links are therefore made at ≤ 48 within a
class (DEC-007): 498 duplicate groups covering 1,112 images, largest 7. Groups will never be split across
train/validation/test (QR-02).

**Exploratory findings and decisions.**
- Imbalance 36.2× (`Potato___healthy` 152 vs `Orange___Haunglongbing_(Citrus_greening)` 5,507; median 1,092)
  → macro-F1 as the primary metric, stratified split, per-class recall in the evaluation.
- Orange and Squash have no healthy class → listed as a limitation; the model never saw a healthy leaf of these crops.
- Background bias: a nearest-centroid classifier that sees only the mean and spread of the 16-px border colour reaches
  20.7 % accuracy (macro recall 17.1 %) vs 2.6 % chance and 10.1 % for always predicting the largest class. The plain
  lab background carries label information, so a CNN can learn a shortcut. (Corn images are close-ups whose border is
  leaf, which inflates this probe slightly for corn.) Mitigation within scope: colour/brightness augmentation on train
  only, Grad-CAM inspection, and the field-photo check.
- Dataset mean RGB (0.466, 0.489, 0.410) is close to ImageNet's (0.485, 0.456, 0.406) → ImageNet normalization.
