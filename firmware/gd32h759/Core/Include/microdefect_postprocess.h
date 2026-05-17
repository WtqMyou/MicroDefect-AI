#ifndef MICRODEFECT_POSTPROCESS_H
#define MICRODEFECT_POSTPROCESS_H

#include "microdefect_ai.h"

#ifdef __cplusplus
extern "C" {
#endif

float microdefect_iou(
    const microdefect_detection_t *a,
    const microdefect_detection_t *b);

uint8_t microdefect_nms(
    microdefect_detection_t *detections,
    uint8_t count,
    float iou_threshold,
    uint8_t max_detections);

#ifdef __cplusplus
}
#endif

#endif
