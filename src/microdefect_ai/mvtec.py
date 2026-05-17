from __future__ import annotations

import json
import random
import shutil
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageChops, ImageEnhance, ImageFilter


DEFECT_CLASS_ID = 0
ROBUSTNESS_SPLITS = (
    "low_light",
    "over_exposure",
    "noise",
    "blur",
    "occlusion",
    "tiny_defect",
)


@dataclass(frozen=True)
class MVTecSample:
    split: str
    image_path: Path
    mask_path: Path | None
    defect_type: str
    is_good: bool


def discover_bottle_samples(source_root: str | Path) -> list[MVTecSample]:
    root = Path(source_root)
    train_good = root / "train" / "good"
    test_root = root / "test"
    ground_truth_root = root / "ground_truth"
    if not train_good.exists() or not test_root.exists() or not ground_truth_root.exists():
        raise FileNotFoundError(
            "Expected MVTec bottle directories: train/good, test, ground_truth"
        )

    samples: list[MVTecSample] = []
    for image_path in sorted(train_good.glob("*")):
        if image_path.is_file():
            samples.append(MVTecSample("train", image_path, None, "good", True))

    for defect_dir in sorted(test_root.iterdir()):
        if not defect_dir.is_dir():
            continue
        defect_type = defect_dir.name
        for image_path in sorted(defect_dir.glob("*")):
            if not image_path.is_file():
                continue
            if defect_type == "good":
                samples.append(MVTecSample("test", image_path, None, defect_type, True))
                continue
            mask_path = _resolve_mask_path(ground_truth_root, defect_type, image_path)
            samples.append(MVTecSample("test", image_path, mask_path, defect_type, False))
    return samples


def split_defect_samples(
    samples: list[MVTecSample],
    seed: int = 42,
    train_ratio: float = 0.7,
    val_ratio_of_remaining: float = 0.5,
) -> tuple[list[MVTecSample], list[MVTecSample], list[MVTecSample]]:
    defects = sorted(
        (sample for sample in samples if not sample.is_good),
        key=lambda item: item.image_path.name,
    )
    rng = random.Random(seed)
    defects = list(defects)
    rng.shuffle(defects)

    train_cut = int(len(defects) * train_ratio)
    train_defects = defects[:train_cut]
    remaining = defects[train_cut:]
    val_cut = int(len(remaining) * val_ratio_of_remaining)
    val_defects = remaining[:val_cut]
    test_defects = remaining[val_cut:]
    return train_defects, val_defects, test_defects


def extract_bounding_boxes(mask_path: str | Path) -> list[tuple[float, float, float, float]]:
    mask = Image.open(mask_path).convert("L")
    width, height = mask.size
    pixels = mask.load()
    visited: set[tuple[int, int]] = set()
    boxes: list[tuple[int, int, int, int]] = []

    for y in range(height):
        for x in range(width):
            if pixels[x, y] == 0 or (x, y) in visited:
                continue
            stack = [(x, y)]
            visited.add((x, y))
            min_x = max_x = x
            min_y = max_y = y

            while stack:
                cur_x, cur_y = stack.pop()
                min_x = min(min_x, cur_x)
                min_y = min(min_y, cur_y)
                max_x = max(max_x, cur_x)
                max_y = max(max_y, cur_y)
                for next_x, next_y in (
                    (cur_x - 1, cur_y),
                    (cur_x + 1, cur_y),
                    (cur_x, cur_y - 1),
                    (cur_x, cur_y + 1),
                ):
                    if not (0 <= next_x < width and 0 <= next_y < height):
                        continue
                    if pixels[next_x, next_y] == 0 or (next_x, next_y) in visited:
                        continue
                    visited.add((next_x, next_y))
                    stack.append((next_x, next_y))
            boxes.append((min_x, min_y, max_x, max_y))

    return [_box_to_yolo(box, width, height) for box in boxes]


def write_yolo_label(path: str | Path, boxes: list[tuple[float, float, float, float]]) -> None:
    label_path = Path(path)
    label_path.parent.mkdir(parents=True, exist_ok=True)
    if not boxes:
        label_path.write_text("", encoding="utf-8")
        return
    lines = [f"{DEFECT_CLASS_ID} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}" for cx, cy, w, h in boxes]
    label_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def prepare_yolo_dataset(source_root: str | Path, dest_root: str | Path, seed: int = 42) -> dict[str, int]:
    source = Path(source_root)
    dest = Path(dest_root)
    samples = discover_bottle_samples(source)

    train_good = [sample for sample in samples if sample.split == "train" and sample.is_good]
    test_good = [sample for sample in samples if sample.split == "test" and sample.is_good]
    train_defects, val_defects, test_defects = split_defect_samples(samples, seed=seed)

    if dest.exists():
        shutil.rmtree(dest)
    for subdir in (
        "images/train",
        "images/val",
        "images/test",
        "labels/train",
        "labels/val",
        "labels/test",
    ):
        (dest / subdir).mkdir(parents=True, exist_ok=True)

    counts = {"train": 0, "val": 0, "test": 0}
    for sample in train_good:
        _copy_sample(sample, "train", dest, [])
        counts["train"] += 1
    for sample in train_defects:
        _copy_sample(sample, "train", dest, extract_bounding_boxes(sample.mask_path))
        counts["train"] += 1
    for sample in val_defects:
        _copy_sample(sample, "val", dest, extract_bounding_boxes(sample.mask_path))
        counts["val"] += 1
    for sample in test_good:
        _copy_sample(sample, "test", dest, [])
        counts["test"] += 1
    for sample in test_defects:
        _copy_sample(sample, "test", dest, extract_bounding_boxes(sample.mask_path))
        counts["test"] += 1

    _write_dataset_yaml(dest)
    (dest / "conversion_manifest.json").write_text(
        json.dumps(
            {
                "source_root": str(source),
                "seed": seed,
                "counts": counts,
                "class_names": ["defect"],
                "train_good": len(train_good),
                "test_good": len(test_good),
                "train_defects": len(train_defects),
                "val_defects": len(val_defects),
                "test_defects": len(test_defects),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return counts


def generate_robustness_splits(dataset_root: str | Path) -> dict[str, int]:
    root = Path(dataset_root)
    image_root = root / "images" / "test"
    label_root = root / "labels" / "test"
    counts: dict[str, int] = {}

    for split_name in ROBUSTNESS_SPLITS:
        split_image_root = root / "robustness" / split_name / "images" / "test"
        split_label_root = root / "robustness" / split_name / "labels" / "test"
        split_image_root.mkdir(parents=True, exist_ok=True)
        split_label_root.mkdir(parents=True, exist_ok=True)
        counts[split_name] = 0

        for image_path in sorted(image_root.glob("*")):
            image = Image.open(image_path).convert("RGB")
            transformed = _transform_image(image, split_name)
            transformed.save(split_image_root / image_path.name)
            label_path = label_root / f"{image_path.stem}.txt"
            shutil.copy2(label_path, split_label_root / label_path.name)
            counts[split_name] += 1
    return counts


def _resolve_mask_path(ground_truth_root: Path, defect_type: str, image_path: Path) -> Path:
    candidates = (
        ground_truth_root / defect_type / f"{image_path.stem}_mask{image_path.suffix}",
        ground_truth_root / defect_type / f"{image_path.stem}_mask.png",
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Missing mask for {image_path}")


def _box_to_yolo(
    box: tuple[int, int, int, int],
    width: int,
    height: int,
) -> tuple[float, float, float, float]:
    min_x, min_y, max_x, max_y = box
    box_width = max_x - min_x + 1
    box_height = max_y - min_y + 1
    cx = (min_x + max_x + 1) / 2.0 / width
    cy = (min_y + max_y + 1) / 2.0 / height
    norm_w = box_width / width
    norm_h = box_height / height
    return cx, cy, norm_w, norm_h


def _copy_sample(
    sample: MVTecSample,
    split: str,
    dest_root: Path,
    boxes: list[tuple[float, float, float, float]],
) -> None:
    stem = f"bottle_{sample.split}_{sample.defect_type}_{sample.image_path.stem}"
    image_dest = dest_root / "images" / split / f"{stem}{sample.image_path.suffix.lower()}"
    label_dest = dest_root / "labels" / split / f"{stem}.txt"
    shutil.copy2(sample.image_path, image_dest)
    write_yolo_label(label_dest, boxes)


def _write_dataset_yaml(dest_root: Path) -> None:
    text = (
        f"path: {dest_root.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n"
        "  0: defect\n"
    )
    (dest_root / "dataset.yaml").write_text(text, encoding="utf-8")


def _transform_image(image: Image.Image, split_name: str) -> Image.Image:
    if split_name == "low_light":
        return ImageEnhance.Brightness(image).enhance(0.45)
    if split_name == "over_exposure":
        return ImageEnhance.Brightness(image).enhance(1.6)
    if split_name == "noise":
        noise = Image.effect_noise(image.size, 10.0).convert("L").convert("RGB")
        return ImageChops.add_modulo(image, noise)
    if split_name == "blur":
        return image.filter(ImageFilter.GaussianBlur(radius=1.5))
    if split_name == "occlusion":
        occluded = image.copy()
        patch_w = max(8, image.width // 5)
        patch_h = max(8, image.height // 5)
        patch = Image.new("RGB", (patch_w, patch_h), (0, 0, 0))
        occluded.paste(patch, (image.width // 3, image.height // 3))
        return occluded
    if split_name == "tiny_defect":
        downsampled = image.resize((max(8, image.width // 2), max(8, image.height // 2)))
        return downsampled.resize(image.size)
    raise ValueError(f"Unknown robustness split: {split_name}")
