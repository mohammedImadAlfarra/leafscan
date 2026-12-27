# 4. Models and training

Numbers from `reports/val_runs/` and `reports/resolution_sweep.md` (validation only).

All models come from one `timm` factory with a new 38-class linear head; checkpoints are a `state_dict` plus plain
metadata with a SHA-256 file, and are loaded only after the checksum matches and with `weights_only=True` (QR-07).
Training uses cross-entropy, AdamW (weight decay 0.01), one warm-up epoch then cosine decay, batch size 32, and early
stopping on validation macro-F1 (patience 4). Every run is logged to a local MLflow store.

| Condition | Model | Trainable / total params | Data | Val macro-F1 | Val accuracy |
|---|---|---|---|---|---|
| C0 | majority class | – | full val | 0.0048 | 0.1013 |
| C1 | MobileNetV3-Small, frozen backbone | 38,950 / 1,556,806 | SUBSET 10 %, CPU, 246 s | 0.9275 | 0.9438 |

Input resolution (D-02): C1 reached 0.8828 / 0.9131 / 0.9275 validation macro-F1 at 160 / 192 / 224 px, while
EfficientNet-B0 CPU latency (PyTorch, batch 1, default threads) was 12.5 / 15.9 / 18.6 ms p50. 224 px was chosen.

## 4.1 Full fine-tuning on a free GPU (C3)

Numbers from `reports/val_runs/C3-224-FULL.json` and `reports/val_runs/C3-224-FULL-per_class.json` (validation
only; the test split is untouched until Phase 7). Curves: `reports/figures/c3_training_curves.png`.

C3 is EfficientNet-B0 at 224 px, trained on the full training split (37,977 images, 8,155 validation images) on a
free Colab T4 GPU through `notebooks/colab_train.ipynb`, which only prepares the machine and calls
`python -m leafscan.train`. The code was shipped as a zip of one Git commit; the run's config hash
(`6ed7d602…`) equals the hash of the committed `configs/train.yaml` with Colab's 2 loader workers, so the run is
traceable to the code.

Unfreezing strategy (D-03, DEC-012): 2 epochs with only the new 38-class head trainable (48,678 parameters), then the
whole network (4,056,226 parameters) with the backbone learning rate at 0.1 × the head learning rate
(discriminative learning rates). 12 epochs, one warm-up epoch then cosine decay, mixed precision on the GPU, early
stopping and checkpoint selection on validation macro-F1 (minimum improvement 0.001).

| Condition | Model | Trainable / total params | Data | Val macro-F1 | Val accuracy |
|---|---|---|---|---|---|
| C0 | majority class | – | full val | 0.0048 | 0.1013 |
| C1 | MobileNetV3-Small, frozen backbone | 38,950 / 1,556,806 | SUBSET 10 %, CPU, 246 s | 0.9275 | 0.9438 |
| C3 | EfficientNet-B0, head 2 epochs then full | 4,056,226 / 4,056,226 | FULL, Colab T4, 2,539 s | 0.9966 | 0.9977 |

C1 and C3 differ in backbone, data size and training, so the table shows the progression, not the effect of
fine-tuning alone; that comparison would be C2 (same backbone as C3, frozen), which is optional.

Training dynamics: validation macro-F1 was 0.8894 and 0.9387 after the two head-only epochs, and 0.9794 after the
first epoch with the whole network trainable. The best checkpoint is epoch 9 (0.9966); epoch 11 reached 0.9969, but
the gain of 0.0003 was below the 0.001 threshold, so epoch 9 was kept. Training and validation loss fell together to
0.0051 and 0.0112, with no sign of overfitting within 12 epochs. An epoch took about 175–183 s head-only and
214–221 s with the whole network.

The weakest validation classes are `Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot` (F1 0.9536, 77 images) and
`Corn_(maize)___Northern_Leaf_Blight` (F1 0.9733); 24 of 38 classes have validation F1 = 1.0.

These are in-distribution numbers on lab photos with plain backgrounds. Test-set results, calibration and the
field-photo check (Phase 7) show how much of this holds outside the lab.
