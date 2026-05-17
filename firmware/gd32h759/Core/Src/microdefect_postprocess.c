#include "microdefect_postprocess.h"

static void microdefect_to_xyxy(
    const microdefect_detection_t *d,
    float *x1,
    float *y1,
    float *x2,
    float *y2)
{
    const float half_w = d->width * 0.5f;
    const float half_h = d->height * 0.5f;
    *x1 = d->cx - half_w;
    *y1 = d->cy - half_h;
    *x2 = d->cx + half_w;
    *y2 = d->cy + half_h;
}

static float microdefect_maxf(float a, float b)
{
    return (a > b) ? a : b;
}

static float microdefect_minf(float a, float b)
{
    return (a < b) ? a : b;
}

float microdefect_iou(
    const microdefect_detection_t *a,
    const microdefect_detection_t *b)
{
    float ax1;
    float ay1;
    float ax2;
    float ay2;
    float bx1;
    float by1;
    float bx2;
    float by2;
    float inter_w;
    float inter_h;
    float inter_area;
    float area_a;
    float area_b;
    float union_area;

    microdefect_to_xyxy(a, &ax1, &ay1, &ax2, &ay2);
    microdefect_to_xyxy(b, &bx1, &by1, &bx2, &by2);

    inter_w = microdefect_maxf(0.0f, microdefect_minf(ax2, bx2) - microdefect_maxf(ax1, bx1));
    inter_h = microdefect_maxf(0.0f, microdefect_minf(ay2, by2) - microdefect_maxf(ay1, by1));
    inter_area = inter_w * inter_h;
    area_a = microdefect_maxf(0.0f, ax2 - ax1) * microdefect_maxf(0.0f, ay2 - ay1);
    area_b = microdefect_maxf(0.0f, bx2 - bx1) * microdefect_maxf(0.0f, by2 - by1);
    union_area = area_a + area_b - inter_area;

    if (union_area <= 0.0f) {
        return 0.0f;
    }
    return inter_area / union_area;
}

uint8_t microdefect_nms(
    microdefect_detection_t *detections,
    uint8_t count,
    float iou_threshold,
    uint8_t max_detections)
{
    uint8_t kept = 0U;

    for (uint8_t i = 0U; i < count; ++i) {
        for (uint8_t j = (uint8_t)(i + 1U); j < count; ++j) {
            if (detections[j].score > detections[i].score) {
                microdefect_detection_t tmp = detections[i];
                detections[i] = detections[j];
                detections[j] = tmp;
            }
        }
    }

    for (uint8_t i = 0U; i < count; ++i) {
        uint8_t suppress = 0U;
        for (uint8_t j = 0U; j < kept; ++j) {
            if ((detections[i].class_id == detections[j].class_id) &&
                (microdefect_iou(&detections[i], &detections[j]) >= iou_threshold)) {
                suppress = 1U;
                break;
            }
        }
        if (suppress == 0U) {
            detections[kept] = detections[i];
            kept++;
            if (kept >= max_detections) {
                break;
            }
        }
    }

    return kept;
}
