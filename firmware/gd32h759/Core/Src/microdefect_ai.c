#include "microdefect_ai.h"
#include "microdefect_postprocess.h"

#include <stdio.h>
#include <string.h>

#define MICRODEFECT_SCORE_THRESHOLD 0.35f
#define MICRODEFECT_NMS_IOU         0.45f

static int8_t g_input_tensor[
    MICRODEFECT_INPUT_WIDTH * MICRODEFECT_INPUT_HEIGHT * MICRODEFECT_INPUT_CHANNELS];

__attribute__((weak)) uint32_t microdefect_get_time_us(void)
{
    return 0U;
}

__attribute__((weak)) microdefect_status_t microdefect_preprocess_frame(
    const microdefect_frame_t *frame,
    int8_t *input_tensor,
    uint32_t input_size)
{
    (void)frame;
    memset(input_tensor, 0, input_size);
    return MICRODEFECT_OK;
}

__attribute__((weak)) microdefect_status_t microdefect_model_invoke(
    const int8_t *input_tensor,
    microdefect_detection_t *raw_detections,
    uint8_t *raw_count)
{
    (void)input_tensor;
    *raw_count = 0U;
    (void)raw_detections;
    return MICRODEFECT_OK;
}

microdefect_status_t microdefect_infer(
    const microdefect_frame_t *frame,
    microdefect_result_t *result,
    microdefect_metrics_t *metrics)
{
    microdefect_detection_t raw[MICRODEFECT_MAX_DETECTIONS];
    uint8_t raw_count = 0U;
    uint32_t t0;
    uint32_t t1;
    uint32_t t2;
    uint32_t t3;

    if ((frame == 0) || (result == 0) || (metrics == 0)) {
        return MICRODEFECT_ERROR_NULL;
    }
    if ((frame->data == 0) || (frame->channels != MICRODEFECT_INPUT_CHANNELS)) {
        return MICRODEFECT_ERROR_INPUT;
    }

    memset(result, 0, sizeof(*result));
    memset(metrics, 0, sizeof(*metrics));
    memset(raw, 0, sizeof(raw));

    t0 = microdefect_get_time_us();
    if (microdefect_preprocess_frame(frame, g_input_tensor, sizeof(g_input_tensor)) != MICRODEFECT_OK) {
        return MICRODEFECT_ERROR_INPUT;
    }
    t1 = microdefect_get_time_us();

    if (microdefect_model_invoke(g_input_tensor, raw, &raw_count) != MICRODEFECT_OK) {
        return MICRODEFECT_ERROR_INVOKE;
    }
    t2 = microdefect_get_time_us();

    for (uint8_t i = 0U; i < raw_count; ++i) {
        if (raw[i].score >= MICRODEFECT_SCORE_THRESHOLD) {
            result->detections[result->count] = raw[i];
            result->count++;
            if (result->count >= MICRODEFECT_MAX_DETECTIONS) {
                break;
            }
        }
    }
    result->count = microdefect_nms(
        result->detections,
        result->count,
        MICRODEFECT_NMS_IOU,
        MICRODEFECT_MAX_DETECTIONS);
    t3 = microdefect_get_time_us();

    metrics->preprocess_us = t1 - t0;
    metrics->invoke_us = t2 - t1;
    metrics->postprocess_us = t3 - t2;
    metrics->total_us = t3 - t0;

    microdefect_closed_loop_output(result);
    microdefect_report_uart_json(result, metrics);
    return MICRODEFECT_OK;
}

__attribute__((weak)) void microdefect_closed_loop_output(const microdefect_result_t *result)
{
    (void)result;
    /* Replace with OLED, LED, buzzer, relay, or GPIO output on the board. */
}

__attribute__((weak)) void microdefect_report_uart_json(
    const microdefect_result_t *result,
    const microdefect_metrics_t *metrics)
{
    if ((result == 0) || (metrics == 0)) {
        return;
    }
    printf(
        "{\"count\":%u,\"total_us\":%lu,\"invoke_us\":%lu}\r\n",
        (unsigned int)result->count,
        (unsigned long)metrics->total_us,
        (unsigned long)metrics->invoke_us);
}
