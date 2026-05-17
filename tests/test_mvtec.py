from __future__ import annotations

import json

from PIL import Image

from microdefect_ai.mvtec import extract_bounding_boxes, generate_robustness_splits, prepare_yolo_dataset


def test_extract_bounding_boxes_from_mask(tmp_path) -> None:
    mask = Image.new("L", (10, 10), 0)
    for x in range(2, 5):
        for y in range(3, 7):
            mask.putpixel((x, y), 255)
    path = tmp_path / "mask.png"
    mask.save(path)

    boxes = extract_bounding_boxes(path)
    assert len(boxes) == 1
    cx, cy, width, height = boxes[0]
    assert round(cx, 2) == 0.35
    assert round(cy, 2) == 0.50
    assert round(width, 2) == 0.30
    assert round(height, 2) == 0.40


def test_prepare_yolo_dataset_from_synthetic_mvtec(tmp_path) -> None:
    source = tmp_path / "mvtec" / "bottle"
    (source / "train" / "good").mkdir(parents=True)
    (source / "test" / "good").mkdir(parents=True)
    (source / "test" / "broken_small").mkdir(parents=True)
    (source / "ground_truth" / "broken_small").mkdir(parents=True)

    for index in range(2):
        Image.new("RGB", (16, 16), "white").save(source / "train" / "good" / f"{index:03d}.png")
    Image.new("RGB", (16, 16), "white").save(source / "test" / "good" / "100.png")
    for index in range(4):
        image_name = f"{200 + index}.png"
        Image.new("RGB", (16, 16), "white").save(source / "test" / "broken_small" / image_name)
        mask = Image.new("L", (16, 16), 0)
        for x in range(4, 8):
            for y in range(5, 10):
                mask.putpixel((x, y), 255)
        mask.save(source / "ground_truth" / "broken_small" / f"{200 + index}_mask.png")

    dest = tmp_path / "microdefect_yolo"
    counts = prepare_yolo_dataset(source, dest, seed=42)
    assert counts == {"train": 4, "val": 1, "test": 2}
    assert (dest / "dataset.yaml").exists()
    assert (dest / "labels" / "train").exists()
    assert (dest / "conversion_manifest.json").exists()

    manifest = json.loads((dest / "conversion_manifest.json").read_text(encoding="utf-8"))
    assert manifest["class_names"] == ["defect"]
    assert manifest["train_good"] == 2
    assert manifest["test_good"] == 1

    train_labels = list((dest / "labels" / "train").glob("*.txt"))
    assert any(path.read_text(encoding="utf-8").strip() == "" for path in train_labels)
    assert any(path.read_text(encoding="utf-8").strip().startswith("0 ") for path in train_labels)


def test_generate_robustness_splits_copies_test_labels(tmp_path) -> None:
    root = tmp_path / "microdefect_yolo"
    (root / "images" / "test").mkdir(parents=True)
    (root / "labels" / "test").mkdir(parents=True)
    Image.new("RGB", (16, 16), "white").save(root / "images" / "test" / "sample.png")
    (root / "labels" / "test" / "sample.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    counts = generate_robustness_splits(root)
    assert counts["low_light"] == 1
    assert (root / "robustness" / "blur" / "images" / "test" / "sample.png").exists()
    assert (root / "robustness" / "blur" / "labels" / "test" / "sample.txt").exists()
