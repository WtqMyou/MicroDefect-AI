# Dataset Layout

Place labeled images in YOLO format here. Large datasets are intentionally not
tracked by git.

The current baseline is `MVTec AD / bottle`. Keep the original extracted MVTec
files under `datasets/mvtec_ad_raw/bottle/` and generate the YOLO dataset under
`datasets/microdefect_yolo/` with `tools/prepare_mvtec_bottle.py`.

Expected structure:

```text
datasets/mvtec_ad_raw/
  bottle/
    train/
    test/
    ground_truth/

datasets/microdefect_yolo/
  images/
    train/
    val/
    test/
  labels/
    train/
    val/
    test/
  robustness/
    low_light/
    over_exposure/
    noise/
    occlusion/
    blur/
    tiny_defect/
```

Each label row uses:

```text
class_id x_center y_center width height
```

All coordinates are normalized to `[0, 1]`.
