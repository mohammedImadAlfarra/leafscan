# 5. Evaluation and calibration

Numbers from `reports/metrics.json` (test split, evaluated once per condition, DEC-014) and
`reports/field_check.json`. Figures: `reports/figures/confusion_C3.png`, `reliability_C3.png`,
`test_errors_C3.png` (and the `_C1` versions). Reproduce the figures with `make eval-figures`; the test pass and the
field check refuse a second run.

## 5.1 Protocol

- One frozen test split (8,151 images, manifest hash checked before anything is read, QR-03), the same for every
  condition. Model selection happened on validation only (Phases 5–6); the test split was then evaluated once.
- Checkpoints loaded through the checksum-verified loader with `weights_only=True` (QR-07); C3 is
  `models/C3-224-FULL.pt` (SHA-256 `22632e0d72cb…`, MLflow run `ec40b07d…`, best validation epoch 9).
- Test and field images go through the same `inference.preprocess` used for serving (QR-04).
- Metrics: accuracy, macro-F1 (headline), per-class precision/recall/F1 over all 38 labels, confusion matrix, top
  confused pairs, negative log-likelihood (NLL) and Expected Calibration Error (ECE, 15 equal-width bins).
- C2 (EfficientNet-B0 with a frozen backbone, optional) was not trained, so it is not evaluated.

## 5.2 Test results

| Condition | Model | Test macro-F1 | Test accuracy | Errors / 8,151 | NLL | ECE (15 bins) |
|---|---|---|---|---|---|---|
| C0 | majority class (`Orange___Haunglongbing_(Citrus_greening)`) | 0.0048 | 0.1013 | – | – | – |
| C1 | MobileNetV3-Small, frozen backbone, SUBSET 10 % | 0.9074 | 0.9270 | 595 | 0.2627 | 0.0432 |
| C3 | EfficientNet-B0, fine-tuned, FULL | **0.9944** | **0.9966** | 28 | 0.0172 | 0.0023 |

C3 passes the target set before the work (test macro-F1 ≥ 0.95). Test and validation agree (C3 validation macro-F1 0.9966,
test 0.9944), which is what a leakage-safe split predicts: no sign of an optimistic test score. C1 drops from 0.9275
(validation) to 0.9074 (test), likely because its validation set was a 10 % subset with very few images in some
classes.

Per class (C3): 23 of 38 classes have F1 = 1.0. The four classes below 0.98 are
`Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot` (F1 0.9404, recall 0.9221, 77 images),
`Corn_(maize)___Northern_Leaf_Blight` (0.9664), `Tomato___Early_blight` (0.9735) and `Potato___healthy` (0.9787,
23 images: one wrong prediction moves this class a lot).

## 5.3 Error analysis (C3)

The 28 errors are concentrated, not spread out. Top confused pairs (true → predicted, count):

| True | Predicted | Count |
|---|---|---|
| Corn Cercospora (gray) leaf spot | Corn Northern Leaf Blight | 6 |
| Corn Northern Leaf Blight | Corn Cercospora (gray) leaf spot | 3 |
| Pepper bell Bacterial spot | Tomato Early blight | 2 |
| Potato Late blight | Tomato Late blight | 2 |
| Tomato Target Spot | Tomato Early blight | 2 |

Patterns seen in `reports/figures/test_errors_C3.png` (11 misclassified test images from the top 4 pairs, sampled
with the seed, not hand-picked):

1. **Similar symptoms, same crop.** 9 of 28 errors are the two corn leaf diseases in either direction. Both show
   long, tan lesions running between the veins; several sampled images show both narrow rectangular lesions and
   small brown spots on the same leaf, so the visual boundary between the classes is genuinely thin.
2. **Same disease type, wrong crop.** Pepper bacterial spot → tomato early blight and potato late blight → tomato
   late blight. The sampled leaves are heavily diseased, curled or shrivelled, so the leaf shape that separates the
   crops is mostly lost and the lesion texture dominates. Tomato is the largest crop group in training (12,697 of
   37,977 images, 33 %), which may pull ambiguous cases toward it (hypothesis, not tested).
3. **Not background.** All sampled errors are on the uniform grey PlantVillage background shared by every class, so
   these errors are not explained by a background shortcut; whether the model uses the background on *other*
   images is a Grad-CAM question (Phase 8).

C1 errors are wider (595), led by `Tomato___Target_Spot` → `Tomato___Spider_mites Two-spotted_spider_mite` (20) and
`Tomato___Bacterial_spot` → `Tomato___Late_blight` (19): a frozen ImageNet backbone with a linear head separates the
tomato diseases much less well.

## 5.4 Calibration

ECE measures the gap between confidence and accuracy, averaged over confidence bins weighted by bin size:
ECE = Σ_b (|B_b| / N) · |acc(B_b) − conf(B_b)|.

| Condition | Mean confidence | Accuracy | ECE | Reading |
|---|---|---|---|---|
| C1 | 0.8840 | 0.9270 | 0.0432 | underconfident: bars above the diagonal in almost every bin |
| C3, T = 1 | 0.9977 | 0.9966 | 0.0023 | slightly overconfident |
| C3, T = 1.220 | 0.9966 | 0.9966 | 0.0015 | mean confidence equals accuracy |

Temperature scaling divides all logits by one scalar T before the softmax. T was fitted on the 8,155
validation images by minimizing NLL (validation NLL 0.01113 → 0.01066); it was never fitted on test or field photos.
On test, ECE drops from 0.0023 to 0.0015 and accuracy and macro-F1 are unchanged (dividing by T never changes the
argmax). Read with care: 8,083 of 8,151 C3 test predictions fall in the top bin (confidence > 0.933), so the lower
bins hold 1–21 images each and their bars in `reliability_C3.png` are noisy. ECE is small mostly because C3 is
almost always right and almost always sure; the C1 diagram is the clearer picture of miscalibration.

## 5.5 Lab vs field (D-04)

C3 was run once on 40 PlantDoc field photos from 26 of the 38 classes (DEC-013; photos kept local, never shown).
Same checkpoint (checksum checked against the test run), same preprocessing, temperature from validation.

| Metric | Field photos (n = 40) | Lab test split (n = 8,151) |
|---|---|---|
| Top-1 hit rate | **22.5 %** (9/40) | accuracy 99.66 %, macro-F1 0.9944 |
| Top-3 hit rate | 45.0 % (18/40) | – |
| Crop correct (top-1) | 55.0 % (22/40) | – |
| Mean calibrated confidence, correct / wrong | 0.78 / 0.69 | – |

- **The lab score does not transfer.** Top-1 falls from 99.66 % to 22.5 %. PlantVillage photos show one detached
  leaf on a plain background under controlled light; PlantDoc photos are taken in natural settings, typically with
  cluttered backgrounds, several leaves, uncontrolled light and varied framing. This is domain shift: the test split comes from the same distribution as training,
  the field photos do not.
- **Confidence does not transfer either.** On wrong field predictions the mean calibrated confidence is still 0.69,
  and 6 of the 31 wrong photos get ≥ 0.90. Temperature scaling fixed calibration on the lab distribution only; it
  says nothing about out-of-distribution inputs.
- **Failure mode:** predictions collapse onto a few classes: `Tomato___Late_blight` is predicted for 8 of the 40
  photos. Only 5 of 16 healthy-leaf photos are recognized.
- Photos with a visible watermark scored 31.6 % (19 photos) vs 14.3 % without (21 photos); with this sample size the
  difference is not evidence of anything.
- Caveats: 40 photos is a small sample (one photo = 2.5 points); the label mapping from PlantDoc classes is partly
  assumed (`configs/field.yaml`); `inference.preprocess` stretches non-square photos to 224 × 224. None of these
  were tuned on the field photos.

Conclusion: LeafScan is an accurate classifier **of PlantVillage-style photos** (single leaf, plain background). It
is not a field diagnosis tool, and its confidence must not be read as reliable on field photos. The demo must state
this (Phase 10), and section 9 lists it as the main limitation.
