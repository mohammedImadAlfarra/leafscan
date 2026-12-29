# 1. Problem and impact

Crop diseases cause large yield losses, and farmers often cannot reach an expert quickly. A model that names the crop
and disease from a single leaf photo, shows which part of the leaf drove the decision, and reports how confident it is,
can support (not replace) a diagnosis. LeafScan targets that use case under realistic constraints: the model must run
on an ordinary CPU, and its evaluation must say honestly how much of the lab accuracy survives on real field photos.

Scope: classification of 38 crop/disease classes with transfer learning, Grad-CAM explanations,
calibrated confidence, fp32 ONNX inference on CPU (INT8 was measured and rejected, section 7), a Gradio demo ([online](https://leafscan-wwth.onrender.com)) and a REST API (run locally). Not in scope: detection or
segmentation, training from scratch, a mobile app, collecting a new labelled dataset.
