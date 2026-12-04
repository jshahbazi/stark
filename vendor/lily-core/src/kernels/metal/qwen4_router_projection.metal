// SPDX-License-Identifier: MIT
// Copyright (c) 2023-2025 Apple Inc. See LICENSE.mlx.
// BF16 router specializations of MLX v0.32.5 gemv.h, steel_gemm_thin_nax.h
// and steel_gemm_splitk_nax.h. Each request retains its own row schedule.
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

template <typename Output>
inline void qwen4_router_vector(device const bfloat4* weights, device const bfloat4* inputs,
                                device Output* out, uint2 group, uint lane,
                                uint k_lanes, bool singleton) {
    const uint dest = group.x * (32 / k_lanes) + lane / k_lanes;
    const uint offset = lane % k_lanes;
    const device bfloat4* w = weights + dest * 512;
    const device bfloat4* x = inputs + group.y * 512;
    float value = 0;
    if (singleton) {
        for (uint i = offset; i < 512; i += 32) {
            float4 a = float4(x[i]), b = float4(w[i]);
            for (uint j = 0; j < 4; ++j) value += a[j] * b[j];
        }
    } else {
        for (uint i = offset; i < 512; i += 8 * k_lanes) {
            float block = 0;
            for (uint j = 0; j < 8; ++j) {
                uint k = i + j * k_lanes;
                block += dot(float4(w[k]), float4(x[k]));
            }
            value += block;
        }
    }
    for (uint delta = k_lanes / 2; delta; delta /= 2) value += simd_shuffle_down(value, delta);
    if (offset == 0) out[group.y * 256 + dest] = Output(bfloat(value));
}

#define ROUTER_VECTOR(NAME, TYPE) \
kernel void NAME(device const bfloat4* w [[buffer(0)]], device const bfloat4* x [[buffer(1)]], \
                 device TYPE* y [[buffer(2)]], constant uint& lanes [[buffer(3)]], \
                 constant uint& singleton [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]], \
                 uint lane [[thread_index_in_simdgroup]]) { \
    qwen4_router_vector(w,x,y,group,lane,lanes,singleton != 0); \
}
ROUTER_VECTOR(qwen4_router_vector_bf16, bfloat)
ROUTER_VECTOR(qwen4_router_vector_f32, float)

// M=16..64 interleaves 64 columns per SIMD group. Wider prompts split the
// 2048-column inner product into two contiguous 1024-column partitions.
kernel void qwen4_router_matrix(device bfloat* w [[buffer(0)]], device bfloat* x [[buffer(1)]],
                                device bfloat* y [[buffer(2)]], constant uint& m [[buffer(3)]],
                                constant uint& parts [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]],
                                uint part [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    using namespace mpp::tensor_ops;
    constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, true,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, metal::execution_simdgroup> op;
    auto a = op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto b = op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c = op.get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
    for (uint i = 0; i < 16; ++i) c[i] = 0;
    const uint quad = lane >> 2;
    const uint row = (quad & 4) | ((lane >> 1) & 3);
    const uint column = ((quad & 2) | (lane & 1)) * 4;
    const uint row0 = group.y * 16, col0 = group.x * 32;
    const uint block = parts == 4 ? 64 : 1024;
    for (uint base = part * block; base < 2048; base += parts * block) {
        for (uint inner = 0; inner < block; inner += 16) {
            const uint k = base + inner + column;
            for (uint j = 0; j < 4; ++j) {
                a[j] = x[min(row0 + row, m - 1) * 2048 + k + j];
                a[4 + j] = x[min(row0 + row + 8, m - 1) * 2048 + k + j];
                for (uint r = 0; r < 4; ++r) b[4*r+j] = w[(col0+row+8*r)*2048+k+j];
            }
            op.run(a, b, c);
        }
    }
    threadgroup float partials[3][32][16];
    if (part) for (uint i = 0; i < 16; ++i) partials[part-1][lane][i] = c[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (part == 0) {
        for (uint i = 0; i < 16; ++i) {
            const uint r = row0 + row + ((i/4)%2)*8;
            const uint col = col0 + (i/8)*16 + column + i%4;
            float value = c[i];
            for (uint split = 1; split < parts; ++split) value += partials[split-1][lane][i];
            if (r < m) y[r * 256 + col] = bfloat(value);
        }
    }
}
