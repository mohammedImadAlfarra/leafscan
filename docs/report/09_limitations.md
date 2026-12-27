# 9. Limitations

The three that matter most:

1. **Lab photos only.** 99.66 % accuracy on lab photos, 22.5 % top-1 on 40 field photos.
2. **No "not a leaf" answer.** Any picture gets three of the 38 classes, sometimes with high confidence.
3. **INT8 was rejected,** so the served file is 16.47 MB instead of 5.24 MB.

Details:

- Field-photo rights (DEC-013). The field check uses 40 photos from PlantDoc, which is distributed under
  CC BY 4.0 but was built from internet-scraped images; 19 of the 40 show a visible third-party watermark or
  credit (stock agencies, photographers). The original rights of each photo are therefore unverified, so the
  photos are kept local and git-ignored, and only aggregate numbers are published: no field photo appears in
  the README, this report or any figure (including Grad-CAM overlays). Source, license note and visible mark
  are recorded per photo in `data/field_samples/README.md`.
- Lab-to-field gap (Phase 7, `reports/field_check.md`). C3 reaches 99.66 % accuracy (macro-F1 0.9944) on the
  PlantVillage test split but only 22.5 % top-1 (9/40), 45.0 % top-3 and 55.0 % crop-correct on 40 PlantDoc field
  photos. Wrong field predictions still carry a mean calibrated confidence of 0.69 (6 of 31 at ≥ 0.90): the
  temperature fitted on validation calibrates the lab distribution only. LeafScan is therefore a classifier of
  PlantVillage-style photos (single detached leaf, plain background), not a field diagnosis tool. The field sample
  is small (one photo = 2.5 points), some PlantDoc-to-PlantVillage label mappings are assumed (`configs/field.yaml`),
  and the shared preprocessing stretches non-square photos; none of this was tuned on the field photos.
- Explainability limits (Phase 8, `reports/gradcam.md`). Grad-CAM on C3 uses a 7 x 7 map (one cell = 32 x 32
  pixels), so it localizes regions, not single lesions. On random and correct test predictions a median 65–77 % of
  the CAM mass lies on the leaf (heuristic mask), so a quarter to a third lies on the background. A random-weights
  sanity check gives median rank correlations of 0.14–0.37 with the trained maps: the maps depend on the learned
  weights, but partly reflect image structure. Field photos are not drawn (DEC-013), so the lab-to-field gap is
  not explained visually. Overlays are 24 seeded illustrations, not a statistical attribution study.
- Optimization limits (Phase 9, `reports/optimization.md`, DEC-016). INT8 failed its targets, so the served fp32 ONNX file
  is 16.47 MB instead of 5.24 MB. The loss was traced to the Conv layers as a group, not to specific layers. Latency
  was measured on one laptop CPU and covers the model call only (no decoding, preprocessing or network), so it does
  not predict the latency of the hosted demo, which runs on a different CPU.
- Demo and API limits (Phase 10, DEC-017). The EXIF orientation is applied once at upload (Phase 11), so a tagged phone
  photo is classified upright; a sideways photo without the tag stays sideways. The model has no "not a leaf" answer: any picture gets three of the 38
  classes, sometimes with high confidence. API latency was measured on localhost, one request at a time, not under load.
- Hosting limits (Phase 11, DEC-018). The free instance has 0.1 CPU: a 12-megapixel photo takes about 5 s, one visitor is served
  at a time, and after 15 idle minutes the first visitor waits for a cold start (42 s for our container alone in the local
  test; Render says about one minute). Memory for the largest accepted photos leaves about 70 MiB free. There is no
  login or rate limit. All numbers come from a local container with the same limits, not from Render.
