// SPDX-License-Identifier: Apache-2.0
// Qwen4-35B-A3B router, matching the operation boundaries of MLX 0.32.5
// Softmax and ArgPartition and the pinned MLX-VLM Qwen4 forward.
#include <metal_stdlib>
using namespace metal;

template <typename T>
static inline void qwen4_router_body(device const T* logits, device uint* indices,
    device float* scores, uint row, uint tid, uint lane, uint group,
    threadgroup float* probabilities, threadgroup float* partial,
    threadgroup float* selected, threadgroup uint* selected_id) {
#pragma METAL fp math_mode(safe)
    const uint base = row * 256;
    float values[4];
    float maximum = -INFINITY;
    for (uint i = 0; i < 4; ++i) {
        values[i] = float(bfloat(logits[base + tid * 4 + i]));
        maximum = max(maximum, values[i]);
    }
    maximum = simd_max(maximum);
    if (lane == 0) partial[group] = maximum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    maximum = max(partial[0], partial[1]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total = 0.0f;
    for (uint i = 0; i < 4; ++i) {
        values[i] = fast::exp(values[i] - maximum);
        total += values[i];
    }
    total = simd_sum(total);
    if (lane == 0) partial[group] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float scale = 1.0f / (partial[0] + partial[1]);
    for (uint i = 0; i < 4; ++i) {
        probabilities[tid * 4 + i] = float(bfloat(values[i] * scale));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (group != 0) return;

    // MLX ArgPartition on Metal returns ascending stable sort. Taking its
    // tail gives higher IDs precedence at the cut; write winners backward to
    // preserve the order of the selected tail for the downstream combine.
    float owned[8];
    for (uint i = 0; i < 8; ++i) owned[i] = probabilities[lane + i * 32];
    for (uint s = 8; s > 0; --s) {
        float best = -INFINITY;
        uint winner = 0;
        for (uint i = 0; i < 8; ++i) {
            if (owned[i] >= best) {
                best = owned[i];
                winner = lane + i * 32;
            }
        }
        float value = simd_max(best);
        uint id = simd_max(best == value ? winner : 0u);
        if (id % 32 == lane) owned[id / 32] = -INFINITY;
        if (lane == 0) {
            selected[s - 1] = value;
            selected_id[s - 1] = id;
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    // MLX's small contiguous row reduction applies the BF16 addition
    // primitive at each slot in order, including intermediate rounding.
    float denominator = 0.0f;
    for (uint i = 0; i < 8; ++i) denominator = float(bfloat(denominator + selected[i]));
    if (lane < 8) {
        indices[row * 8 + lane] = selected_id[lane];
        scores[row * 8 + lane] = float(bfloat(selected[lane] / denominator));
    }
}

#define QWEN4_ROUTER(NAME, T) \
kernel void NAME(device const T* logits [[buffer(0)]], \
    device uint* indices [[buffer(1)]], device float* scores [[buffer(2)]], \
    uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]], uint group [[simdgroup_index_in_threadgroup]]) { \
    threadgroup float probabilities[256], partial[2], selected[8]; \
    threadgroup uint selected_id[8]; \
    qwen4_router_body(logits, indices, scores, row, tid, lane, group, \
                      probabilities, partial, selected, selected_id); \
}
QWEN4_ROUTER(qwen4_router_f32, float)
QWEN4_ROUTER(qwen4_router_bf16, bfloat)
