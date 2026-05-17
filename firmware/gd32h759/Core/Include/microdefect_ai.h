#ifndef MICRODEFECT_AI_H
#define MICRODEFECT_AI_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MICRODEFECT_INPUT_WIDTH       160U
#define MICRODEFECT_INPUT_HEIGHT      160U
#define MICRODEFECT_INPUT_CHANNELS    3U
#define MICRODEFECT_MAX_DETECTIONS    20U
#define MICRODEFECT_CLASS_COUNT       4U

typedef enum {
    MICRODEFECT_OK = 0,
    MICRODEFECT_ERROR_NULL = -1,
    MICRODEFECT_ERROR_INPUT = -2,
    MICRODEFECT_ERROR_INVOKE = -3
} microdefect_status_t;

typedef struct {
    const uint8_t *data;
    uint16_t width;
    uint16_t height;
    uint8_t channels;
    uint32_t stride_bytes;
} microdefect_frame_t;

typedef struct {
    uint8_t class_id;
    float score;
    float cx;
    float cy;
    float width;
    float height;
} microdefect_detection_t;

typedef struct {
    uint8_t count;
    microdefect_detection_t detections[MICRODEFECT_MAX_DETECTIONS];
} microdefect_result_t;

typedef struct {
    uint32_t preprocess_us;
    uint32_t invoke_us;
    uint32_t postprocess_us;
    uint32_t total_us;
    uint32_t flash_kb;
    uint32_t ram_kb;
} microdefect_metrics_t;

microdefect_status_t microdefect_infer(
    const microdefect_frame_t *frame,
    microdefect_result_t *result,
    microdefect_metrics_t *metrics);

void microdefect_report_uart_json(
    const microdefect_result_t *result,
    const microdefect_metrics_t *metrics);

void microdefect_closed_loop_output(const microdefect_result_t *result);

#ifdef __cplusplus
}
#endif

#endif
