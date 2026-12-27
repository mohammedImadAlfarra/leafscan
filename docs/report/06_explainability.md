# 6. Explainability (Grad-CAM)

Numbers from `reports/gradcam.json` / `reports/gradcam.md`; figures `reports/figures/gradcam_random.png`,
`gradcam_correct.png`, `gradcam_wrong.png` and `gradcam_leaf_mask_check.png`. Reproduce with `make gradcam`
(about 13 s on the laptop CPU; a second run gives byte-identical galleries). Decisions: DEC-015.

## 6.1 Method

Grad-CAM (Selvaraju et al., 2017) explains one prediction of a CNN with a coarse heat map. For a class c and the
feature maps A_k (k = 1..K) of a chosen convolutional layer:

- weights: α_k^c = (1 / Z) Σ_i Σ_j ∂y^c / ∂A_k[i, j], the average gradient of the class score y^c (the logit,
  before softmax) over the h × w positions of channel k: how strongly channel k pushes class c;
- map: L^c = ReLU(Σ_k α_k^c A_k), an h × w map, ReLU keeping only regions that increase the class score;
- display: min-max scaled to [0, 1], resized to 224 × 224 and blended with the image the model saw.

Target layer: `bn2` of EfficientNet-B0 (BatchNorm + SiLU after `conv_head`), output 1280 × 7 × 7, the last spatial
map before global pooling and the 38-class linear layer. It holds the most class-specific features that still
have positions; the price is resolution: one cell covers 32 × 32 input pixels.

Sampling: test images only, from the saved one-time test predictions; 8 random, 8 correct and
8 wrong (of the 28 C3 errors), seed 42. Each image is checked to be in the frozen test split, not a field photo
(DEC-013), and its live prediction must equal the saved test prediction (it did for all 24, through the shared
`inference.preprocess`, QR-04). For wrong predictions the CAM of the true class is shown next to the CAM of the
predicted class. No field photo is explained or drawn; field attention can therefore not be shown (DEC-013).

## 6.2 What the overlays show

- **Random and correct predictions:** the heat sits on the leaf blade, usually over the lesion-rich or central part
  (e.g. Grape Esca, Peach bacterial spot, Potato early blight). For diseases that change the whole leaf
  (Orange Huanglongbing, Tomato mosaic virus) the map is one central blob: with a 7 × 7 grid Grad-CAM cannot
  point at diffuse symptoms.
- **Wrong predictions:** two corn errors (Cercospora ↔ Northern Leaf Blight) show the predicted-class and
  true-class CAMs on *different* lesions of the same leaf, consistent with the mixed symptoms seen in Phase 7. For
  Tomato bacterial spot → late blight (calibrated confidence 0.43) the predicted-class CAM sits on the leaf tip and
  the lower edge, and for Tomato late blight → target spot the true-class CAM has hot spots on the background:
  low-confidence errors tend to have less focused maps.
- **Background:** in some correct Corn common rust maps the heat spreads beyond the leaf edge. There is no sign
  of a model that looks *only* at the background, but background regions do receive weight in some images.

## 6.3 How much of the map is on the leaf (heuristic)

A leaf mask (background = colours close to the median border colour; threshold set on seeded train images,
`gradcam_leaf_mask_check.png`) gives the share of CAM mass on the leaf. A map spread evenly would score the leaf
area.

| Group | Images (valid mask) | Median leaf area | Median CAM on leaf |
|---|---|---|---|
| random | 8 (8) | 0.55 | 0.77 |
| correct | 8 (8) | 0.45 | 0.65 |
| wrong | 8 (7) | 0.52 | 0.59 (not interpreted, see below) |

For random and correct predictions the CAM is about 1.4× more concentrated on the leaf than an even spread,
and a quarter to a third of its mass (0.23 and 0.35) still falls on the background. The mask is a heuristic: a visual check found
it right on about 28 of 32 train images, but on the test sample 3 of the 8 wrong-group masks are clearly wrong
(two corn leaves filling the frame, one dark leaf), so the wrong-group number is not interpreted. No test image
was excluded by hand.

## 6.4 Sanity check and limits of saliency maps

Model-parameter randomization (Adebayo et al., 2018): if a saliency map looks the same for a randomly initialized
network, it explains the image, not the model. Spearman rank correlation between the C3 CAM and the CAM of a
random-weight EfficientNet-B0 (same class, same layer): median 0.37 (random group), 0.14 (correct), 0.15 (wrong);
range −0.41 to 0.60 over the 24 images. The maps clearly depend on the learned weights, but part of their shape
(leaf/background contrast, central position) would appear even without training.

Limits to keep in mind when reading any overlay:
1. Resolution: 7 × 7 cells upsampled to 224 × 224; smooth blobs are an artefact of the upsampling.
2. Grad-CAM shows *where* evidence for a class was found, not *what* it is (colour, texture or shape), and not a
   causal proof: removing the highlighted region was not tested.
3. Min-max scaling makes every map look confident; a weak, diffuse map and a sharp one look alike in colour.
4. 24 images are illustrations, not statistics; the sample is seeded so it cannot be chosen to look good.
5. The lab-to-field gap (section 5.5) cannot be explained with overlays here, because field photos are not drawn
   (DEC-013).
