from __future__ import annotations

from edge.postprocess import Detection, iou, nms


def test_iou_overlap() -> None:
    a = Detection(0, 0.9, 0.5, 0.5, 0.4, 0.4)
    b = Detection(0, 0.8, 0.5, 0.5, 0.4, 0.4)
    assert iou(a, b) == 1.0


def test_nms_suppresses_same_class_overlap() -> None:
    detections = [
        Detection(0, 0.9, 0.5, 0.5, 0.4, 0.4),
        Detection(0, 0.8, 0.52, 0.52, 0.4, 0.4),
        Detection(1, 0.7, 0.52, 0.52, 0.4, 0.4),
    ]
    kept = nms(detections, iou_threshold=0.45, max_detections=20)
    assert len(kept) == 2
    assert [item.class_id for item in kept] == [0, 1]
