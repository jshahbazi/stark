// SPDX-License-Identifier: MIT
// The SIMD reduction order follows MLX-VLM qwen4_exp/qsa_kernel.py at
// bb224121e7f5a88ba727635a2f1ae7a4a9b0ccb1, Copyright (c) 2025 Prince Canuma.
// See NOTICE for the full permission notice.
// Specialization for full visibility: derive the leading sentinel offset
// and complete block positions from the causal end, retaining the lane order.
#include <metal_stdlib>
using namespace metal;

static inline void qwen4_dense_token(
    device const bfloat* k,
    device const bfloat* v,
    thread const float* q,
    thread float* value_sum,
    thread float& peak,
    thread float& weight_sum
) {
    float score = 0.0f;
    for (uint d = 0; d < 8; ++d) {
        score += q[d] * float(k[d]);
    }
    score = simd_sum(score);
    const float next_peak = max(peak, score);
    const float retained = fast::exp(peak - next_peak);
    const float current = fast::exp(score - next_peak);
    peak = next_peak;
    weight_sum = weight_sum * retained + current;
    for (uint d = 0; d < 8; ++d) {
        value_sum[d] = value_sum[d] * retained + current * float(v[d]);
    }
}

kernel void qwen4_dense_prefill(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k [[buffer(1)]],
    device const bfloat* v [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant uint& capacity [[buffer(4)]],
    constant uint& base [[buffer(5)]],
    constant uint& query_heads [[buffer(6)]],
    constant uint& heads_per_cache [[buffer(7)]],
    constant float& scale [[buffer(8)]],
    uint2 at [[threadgroup_position_in_grid]],
    uint group [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint dim = 256;
    constexpr uint group_width = 32;
    constexpr uint block = 4;
    constexpr uint thread_width = dim / group_width;
    threadgroup float transpose[group_width * group_width];
    threadgroup float peaks[group_width];
    threadgroup float weights[group_width];

    const uint end = base + at.x + 1;
    const uint complete_tokens = (end / block) * block;
    // Source sorts the negative sentinels ahead of all real blocks.
    const uint first = (group + complete_tokens) % group_width;
    const uint cache_head = at.y / heads_per_cache;
    const uint head_offset = (at.x * query_heads + at.y) * dim;
    const ulong cache_offset = ulong(cache_head) * capacity * dim + lane * thread_width;
    const uint query_offset = head_offset + lane * thread_width;
    float query[thread_width];
    float value_sum[thread_width];
    for (uint d = 0; d < thread_width; ++d) {
        query[d] = scale * float(q[query_offset + d]);
        value_sum[d] = 0.0f;
    }
    float peak = -3.4028234663852886e38f;
    float weight_sum = 0.0f;
    for (uint token = first; token < complete_tokens; token += group_width) {
        const ulong key = cache_offset + ulong(token) * dim;
        qwen4_dense_token(k + key, v + key, query, value_sum, peak, weight_sum);
    }
    const uint tail = complete_tokens + group;
    if (tail < end) {
        const ulong key = cache_offset + ulong(tail) * dim;
        qwen4_dense_token(k + key, v + key, query, value_sum, peak, weight_sum);
    }
    if (lane == 0) {
        peaks[group] = peak;
        weights[group] = weight_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float part_peak = peaks[lane];
    const float global_peak = simd_max(part_peak);
    const float correction = fast::exp(part_peak - global_peak);
    const float norm = simd_sum(weights[lane] * correction);
    for (uint d = 0; d < thread_width; ++d) {
        transpose[lane * group_width + group] = value_sum[d];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        value_sum[d] = simd_sum(transpose[group * group_width + lane] * correction);
        value_sum[d] = norm == 0.0f ? 0.0f : value_sum[d] / norm;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0) {
        for (uint d = 0; d < thread_width; ++d) {
            out[head_offset + group * thread_width + d] = bfloat(value_sum[d]);
        }
    }
}
