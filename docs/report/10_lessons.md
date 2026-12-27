# 10. Lessons

**A high test score answers a narrow question.** 99.66 % on lab photos and 22.5 % on field photos describe the same model.
The split was clean and the test set was used once, so the score is honest, but only for photos like the training photos. The
field check was the most useful experiment of the project, although it used only 40 photos.

**Calibration does not travel.** Temperature scaling made the confidence match the accuracy on lab photos, yet 6 of the 31
wrong field photos still had a confidence of 0.90 or more. A confidence value is only as good as the match between the data it
was fitted on and the data it is used on.

**Look for duplicates before splitting.** PlantVillage holds several photos of the same leaf: 498 groups with 1,112 images.
A random split would have put some of them on both sides. The first group-aware split also had a flaw, all groups landed in
training, and it was found by looking at the counts, not by an error message.

**Measure an optimization before promising it.** INT8 was in the plan from the first day and failed. The cause was found by
quantizing one kind of layer at a time: with convolutions quantized the accuracy falls, without them the file does not shrink.
Exporting to fp32 ONNX, the simple step, gave the real gain.

**Understand the end of the network.** Only average pooling and one linear layer follow the last feature map of
EfficientNet-B0. That turned Grad-CAM into a small formula, removed PyTorch from the server, and could be checked against the
reference (largest difference 2.3e-06).

**Test the worst allowed input, not the usual one.** The container passed its first memory test with 12-megapixel photos.
Two rotated photos at the 25-megapixel limit then stopped it, because the code held three full-size copies. After the fix the
same kind of test peaks at 443 MiB of the 512 MB. In the same way, a hand-written request showed that the demo could be asked
to open a file that had never been uploaded.

**What would come next.** In order of value: training or adapting on field photos with clear rights; a larger, labelled field
test; a way to answer "not a leaf" or "not sure"; and the missing comparison C2, which would show how much fine-tuning alone
adds.
