"""Phase 4 pipeline tests: shared preprocessing, train-only augmentation, Dataset/DataLoader."""

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from leafscan.data import EvalTransform, LeafDataset, TrainTransform, class_names, make_loader
from leafscan.inference import IMAGENET_MEAN, IMAGENET_STD, normalize, preprocess

AUG = {
    "crop_scale": [0.7, 1.0],
    "crop_ratio": [0.9, 1.1],
    "rotate_limit": 30,
    "brightness": 0.3,
    "contrast": 0.3,
    "saturation": 0.3,
    "hue": 0.05,
    "color_p": 0.8,
    "blur_p": 0.1,
}
SIZE = 32


@pytest.fixture
def leaf_rows(tmp_path: Path) -> list[dict[str, str]]:
    """2 classes x 4 synthetic 48x48 images, one RGBA and one greyscale."""
    rng = np.random.default_rng(0)
    rows = []
    for c, label in enumerate(("Apple___healthy", "Tomato___Late_blight")):
        (tmp_path / label).mkdir()
        for i in range(4):
            arr = rng.integers(0, 256, size=(48, 48, 3), dtype=np.uint8)
            img = Image.fromarray(arr)
            if (c, i) == (0, 0):
                img = img.convert("RGBA")
            if (c, i) == (1, 0):
                img = img.convert("L")
            name = f"{label}/{i}.png"
            img.save(tmp_path / name)
            rows.append({"path": name, "label": label, "group_id": f"g{c}{i}", "sha256": "x"})
    return rows


def test_normalize_matches_imagenet_formula() -> None:
    pixel = np.array([[[255, 0, 128]]], dtype=np.uint8)
    out = normalize(pixel)
    expected = (np.array([1.0, 0.0, 128 / 255]) - IMAGENET_MEAN) / IMAGENET_STD
    assert out.shape == (3, 1, 1) and out.dtype == np.float32
    np.testing.assert_allclose(out[:, 0, 0], expected, rtol=1e-6)


def test_normalize_rejects_wrong_input() -> None:
    with pytest.raises(ValueError):
        normalize(np.zeros((4, 4, 3), dtype=np.float32))


@pytest.mark.parametrize("mode", ["RGB", "RGBA", "L"])
def test_preprocess_output_contract(mode: str) -> None:
    img = Image.new(mode, (256, 256))
    x = preprocess(img, 224)
    assert x.shape == (3, 224, 224) and x.dtype == np.float32 and x.flags["C_CONTIGUOUS"]


def test_qr04_01_eval_path_equals_shared_preprocess(
    leaf_rows: list[dict[str, str]], tmp_path: Path
) -> None:
    """Same image -> identical array in the evaluation path and in ``preprocess`` (used by apps)."""
    ds = LeafDataset(leaf_rows, class_names(leaf_rows), EvalTransform(SIZE), root=tmp_path)
    for i, row in enumerate(leaf_rows):
        x, _ = ds[i]
        with Image.open(tmp_path / row["path"]) as img:
            assert np.array_equal(x.numpy(), preprocess(img, SIZE))


def test_qr02_03_augmentation_only_in_train_transform(
    leaf_rows: list[dict[str, str]], tmp_path: Path
) -> None:
    with Image.open(tmp_path / leaf_rows[1]["path"]) as img:
        evals = [EvalTransform(SIZE)(img) for _ in range(3)]
        train_tf = TrainTransform(SIZE, AUG, seed=0)
        trains = [train_tf(img) for _ in range(3)]
    assert all(np.array_equal(evals[0], e) for e in evals)  # deterministic
    assert not np.array_equal(trains[0], trains[1])  # random
    assert trains[0].shape == evals[0].shape == (3, SIZE, SIZE)


def test_train_transform_is_seeded(leaf_rows: list[dict[str, str]], tmp_path: Path) -> None:
    with Image.open(tmp_path / leaf_rows[1]["path"]) as img:
        a = TrainTransform(SIZE, AUG, seed=7)(img)
        b = TrainTransform(SIZE, AUG, seed=7)(img)
    assert np.array_equal(a, b)


def test_dataset_labels_follow_sorted_classes(
    leaf_rows: list[dict[str, str]], tmp_path: Path
) -> None:
    classes = class_names(leaf_rows)
    assert classes == ["Apple___healthy", "Tomato___Late_blight"]
    ds = LeafDataset(leaf_rows, classes, EvalTransform(SIZE), root=tmp_path)
    assert [ds[i][1] for i in range(len(ds))] == [0, 0, 0, 0, 1, 1, 1, 1]


@pytest.mark.parametrize("workers", [0, 2])
def test_loader_batches_and_is_reproducible(
    leaf_rows: list[dict[str, str]], tmp_path: Path, workers: int
) -> None:
    def first_epoch() -> list[tuple[torch.Tensor, torch.Tensor]]:
        ds = LeafDataset(
            leaf_rows, class_names(leaf_rows), TrainTransform(SIZE, AUG, 0), root=tmp_path
        )
        return list(make_loader(ds, batch_size=3, shuffle=True, num_workers=workers, seed=0))

    a, b = first_epoch(), first_epoch()
    xb, yb = a[0]
    assert xb.shape == (3, 3, SIZE, SIZE) and xb.dtype == torch.float32
    assert yb.dtype == torch.int64
    assert [len(y) for _, y in a] == [3, 3, 2]
    for (xa, ya), (xb2, yb2) in zip(a, b, strict=True):
        assert torch.equal(ya, yb2) and torch.equal(xa, xb2)
