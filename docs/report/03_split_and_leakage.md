# 3. Split and leakage

Numbers from `data/processed/split_manifest.json` (`make splits`).

The 54,283 kept images are split 70/15/15 into train (37,977), validation (8,155) and test (8,151), stratified by class
and with every duplicate group (Section 2) kept whole inside one split (DEC-009). Per class the ratios hold to within
one image (e.g. `Potato___healthy` 106/23/23, `Orange___Haunglongbing_(Citrus_greening)` 3,855/826/826).

A first version of the assignment used the absolute remaining quota per split; because train has the largest quota,
it received **all** 498 multi-image groups, leaving validation and test without any re-photographed leaves. Using the
relative remaining quota spreads them evenly (1.94 % / 2.10 % / 2.00 % of each split), which a regression test guards.

Leakage controls, all automated: no group id, file hash or path appears in two splits (`QR-02-01` on synthetic data,
`QR-02-02` on the committed manifests); the same seed reproduces byte-identical manifests regardless of input order
(`QR-01-01`); the test manifest hash is frozen in `tests/data/frozen_test_manifest.sha256` and checked by `QR-03-01`,
and `make splits` refuses to write a different test split. The test split is used once per condition, only for final
evaluation; model selection uses validation.

SUBSET mode for CPU work samples ~10 % of each class from train and validation, whole groups only
(3,801 train / 819 validation images at seed 42); the test split is never subsampled.
