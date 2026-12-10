// SPDX-License-Identifier: MIT
// RMS reduction and reciprocal square root follow MLX v0.32.5
// reduction/reduce_row.h and unary_ops.h,
// Copyright 2023-2024 Apple Inc. See LICENSE.mlx and NOTICE.
#include <metal_stdlib>
using namespace metal;

// MLX-VLM bb224121 rope_utils.compute_inv_freq(64, 10000000.0) on MLX
// 0.32.5 GPU. Theta, the rotary width, and F32 rounding determine every word.
constant uint qwen4_rotary_inv_freq[32] = {
    0x3f800000, 0x3f1ab32b, 0x3ebaf81a, 0x3e61f835,
    0x3e088d77, 0x3da50956, 0x3d47763e, 0x3cf11177,
    0x3c91ad39, 0x3c301051, 0x3bd4ca14, 0x3b80967d,
    0x3b1b690d, 0x3abbd3ed, 0x3a6301e0, 0x3a092e02,
    0x39a5cb60, 0x394860c1, 0x38f22ce2, 0x3892587e,
    0x3830df51, 0x37d5c441, 0x37812dab, 0x371c1fc3,
    0x36bcb0c1, 0x36640cc6, 0x3609cf4a, 0x35a68e4b,
    0x35494c57, 0x34f3499b, 0x3493048d, 0x3431af43,
};

static inline float qwen4_attention_rms(device const bfloat* values, uint lane, float eps) {
#pragma METAL fp contract(off)
    float sum = 0.0f;
    for (uint block = 0; block < 256; block += 128) {
        for (uint i = 0; i < 4; ++i) {
            const float value = float(values[block + lane * 4 + i]);
            sum += value * value;
        }
    }
    return precise::rsqrt(simd_sum(sum) / 256.0f + eps);
}

static inline bfloat qwen4_attention_normalize(bfloat value, bfloat weight, float inv_rms, float norm_bias) {
#pragma METAL fp contract(off)
    const float scaled = float(value) * inv_rms;
    return bfloat(scaled * (norm_bias + float(weight)));
}

kernel void qwen4_attention_prep(
    device const bfloat* input [[buffer(0)]],
    device const bfloat* norm [[buffer(1)]],
    device bfloat* output [[buffer(2)]],
    device bfloat* gate [[buffer(3)]],
    device const uint* positions [[buffer(4)]],
    constant uint& heads [[buffer(5)]],
    constant uint& base [[buffer(6)]],
    constant uint& cache_stride [[buffer(7)]],
    constant uint& split_gate [[buffer(8)]],
    constant uint& position_rows [[buffer(9)]],
    constant int& position_base_or_delta [[buffer(10)]],
    constant float& eps [[buffer(11)]],
    constant float& norm_bias [[buffer(12)]],
    uint2 at [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint d = 256;
    constexpr uint half_rot = 32;
    const uint seq = base + at.y;
    const ulong row_offset = (ulong(at.y) * heads + at.x) * d;
    const ulong out_offset = cache_stride == 0
        ? row_offset : (ulong(at.x) * cache_stride + seq) * d;
    const device bfloat* values = input + row_offset * (1 + split_gate);
    const float inv_rms = qwen4_attention_rms(values, lane, eps);

    // Normalization rounds before the FP32 rotary pair products.
    const float low = float(qwen4_attention_normalize(values[lane], norm[lane], inv_rms, norm_bias));
    const float high = float(qwen4_attention_normalize(values[lane + half_rot], norm[lane + half_rot], inv_rms, norm_bias));
    // Interleaved section lengths 11, 11, 10 cover all 32 rotary pairs.
    const uint axis = lane % 3;
    const float pos = position_rows
        ? float(positions[(seq - uint(position_base_or_delta)) * 3 + axis])
        : float(int(seq) + position_base_or_delta);
    const float angle = pos * as_type<float>(qwen4_rotary_inv_freq[lane]);
    const float c = cos(angle);
    const float s = sin(angle);
    output[out_offset + lane] = bfloat(low * c - high * s);
    output[out_offset + lane + half_rot] = bfloat(high * c + low * s);
    for (uint j = 2 * half_rot + lane; j < d; j += half_rot) {
        output[out_offset + j] = qwen4_attention_normalize(values[j], norm[j], inv_rms, norm_bias);
    }
    if (split_gate != 0) {
        for (uint j = lane; j < d; j += half_rot) {
            gate[row_offset + j] = values[d + j];
        }
    }
}
