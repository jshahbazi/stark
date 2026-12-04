// SPDX-License-Identifier: MIT
// Derived from MLX v0.32.5 mlx/backend/metal/kernels/sdpa_vector.h.
// Copyright (c) 2024 Apple Inc. See LICENSE.mlx and NOTICE.
#include <metal_stdlib>
using namespace metal;

kernel void qwen4_dense_decode(
    device const bfloat* query [[buffer(0)]],
    device const bfloat* key [[buffer(1)]],
    device const bfloat* value [[buffer(2)]],
    device bfloat* output [[buffer(3)]],
    constant uint& cache_stride [[buffer(4)]],
    constant uint& length [[buffer(5)]],
    constant uint& group_size [[buffer(6)]],
    constant float& scale [[buffer(7)]],
    uint head [[threadgroup_position_in_grid]],
    uint group [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint width = 32;
    constexpr uint head_dim = 256;
    constexpr uint per_lane = head_dim / width;
    threadgroup float output_tiles[width * width];
    threadgroup float maxima[width];
    threadgroup float denominators[width];

    const ulong offset = ulong(head / group_size) * cache_stride * head_dim + lane * per_lane;
    const device bfloat* q = query + head * head_dim + lane * per_lane;
    const device bfloat* k = key + offset;
    const device bfloat* v = value + offset;
    float scaled_query[per_lane];
    float result[per_lane];
    for (uint component = 0; component < per_lane; ++component) {
        scaled_query[component] = scale * float(q[component]);
        result[component] = 0.0f;
    }

    float maximum = -FLT_MAX;
    float denominator = 0.0f;
    for (uint position = group; position < length; position += width) {
        const ulong row = ulong(position) * head_dim;
        float dot = 0.0f;
        for (uint component = 0; component < per_lane; ++component) {
            dot += scaled_query[component] * float(k[row + component]);
        }
        const float score = simd_sum(dot);
        const float next_maximum = max(maximum, score);
        const float previous_scale = fast::exp(maximum - next_maximum);
        const float weight = fast::exp(score - next_maximum);
        maximum = next_maximum;
        denominator = denominator * previous_scale + weight;
        for (uint component = 0; component < per_lane; ++component) {
            result[component] = result[component] * previous_scale + weight * float(v[row + component]);
        }
    }

    if (lane == 0) {
        maxima[group] = maximum;
        denominators[group] = denominator;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    maximum = maxima[lane];
    const float maximum_scale = fast::exp(maximum - simd_max(maximum));
    denominator = simd_sum(denominators[lane] * maximum_scale);

    for (uint component = 0; component < per_lane; ++component) {
        output_tiles[lane * width + group] = result[component];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        result[component] = simd_sum(output_tiles[group * width + lane] * maximum_scale);
        result[component] = denominator == 0.0f ? result[component] : result[component] / denominator;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0) {
        for (uint component = 0; component < per_lane; ++component) {
            output[head * head_dim + group * per_lane + component] = bfloat(result[component]);
        }
    }
}
