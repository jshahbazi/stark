// SPDX-License-Identifier: MIT
// Source order follows MLX v0.32.5 affine_qmv_wide, Copyright 2023-2024 Apple Inc.
// See LICENSE.mlx and NOTICE.
#include <metal_stdlib>
using namespace metal;

template <uint V>
static inline void q8_wide(
    device const uchar* codes,
    device const bfloat* scales,
    device const bfloat* offsets,
    device const bfloat* input,
    device bfloat* output,
    uint n,
    uint m,
    uint2 at,
    uint subgroup,
    uint lane
) {
    constexpr uint inner = 2048;
    constexpr uint groups = inner / 64;
    const uint k_lane = lane % 8;
    const uint column = at.y * 8 + subgroup * 4 + lane / 8;
    const uint first = at.x * V;
    const ulong bank = ulong(column) * inner;
    const uint affine = column * groups;
    float sums[V] = {0};
    const device bfloat* input_rows[V];
    for (uint v = 0; v < V; ++v) {
        input_rows[v] = input + min(first + v, m - 1) * inner;
    }
    for (uint group = k_lane; group < groups; group += 8) {
        const float scale = float(scales[affine + group]);
        const float offset = float(offsets[affine + group]);
#pragma unroll
        for (uint chunk = 0; chunk < 64; chunk += 8) {
            const uint k = group * 64 + chunk;
            float weights[8];
#pragma unroll
            for (uint i = 0; i < 8; ++i) {
                weights[i] = scale * float(codes[bank + k + i]) + offset;
            }
#pragma unroll
            for (uint v = 0; v < V; ++v) {
                float block = 0.0f;
#pragma unroll
                for (uint i = 0; i < 8; ++i) {
                    block += float(input_rows[v][k + i]) * weights[i];
                }
                sums[v] += block;
            }
        }
    }
    for (uint v = 0; v < V; ++v) {
        sums[v] += simd_shuffle_down(sums[v], 4);
        sums[v] += simd_shuffle_down(sums[v], 2);
        sums[v] += simd_shuffle_down(sums[v], 1);
    }
    if (k_lane == 0) {
        for (uint v = 0; v < V; ++v) {
            if (first + v < m) {
                output[(first + v) * n + column] = bfloat(sums[v]);
            }
        }
    }
}

#define WIDE(V) \
kernel void qwen4_q8_wide_##V( \
    device const uchar* codes [[buffer(0)]], \
    device const bfloat* scales [[buffer(1)]], \
    device const bfloat* offsets [[buffer(2)]], \
    device const bfloat* input [[buffer(3)]], \
    device bfloat* output [[buffer(4)]], \
    constant uint& n [[buffer(5)]], \
    constant uint& m [[buffer(6)]], \
    uint2 at [[threadgroup_position_in_grid]], \
    uint subgroup [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
    q8_wide<V>(codes, scales, offsets, input, output, n, m, at, subgroup, lane); \
}
WIDE(6)
WIDE(7)
WIDE(8)
