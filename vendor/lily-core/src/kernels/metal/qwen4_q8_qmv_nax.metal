// Copyright © 2023-2024 Apple Inc. (quantized_nax.h).
// Copyright © 2025 Apple Inc. (steel/gemm/nax.h).
// Adapted from MLX v0.32.5 affine_qmv_nax for BF16 Q8/G64. See LICENSE.mlx.
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

kernel void qwen4_q8_qmv_nax(device const uint* codes [[buffer(0)]],
                             device const bfloat* scales [[buffer(1)]],
                             device const bfloat* biases [[buffer(2)]],
                             device const bfloat* input [[buffer(3)]],
                             device bfloat* output [[buffer(4)]],
                             constant uint& k [[buffer(5)]],
                             constant uint& n [[buffer(6)]],
                             constant uint& m [[buffer(7)]],
                             uint group [[threadgroup_position_in_grid]],
                             uint simdgroup [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint partitions = 8;
    constexpr uint partition_step = 128;
    constexpr uint values_per_lane = 16;
    const uint quad = lane >> 2;
    const uint row = (quad & 4) | ((lane >> 1) & 3);
    const uint col = ((quad & 2) | (lane & 1)) * 4;
    const uint k_lane = col * 8;
    const uint first_output = group * 32;
    threadgroup float partials[(partitions - 1) * 32 * values_per_lane];

    using namespace mpp::tensor_ops;
    constexpr auto descriptor = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, metal::execution_simdgroup> op;
    auto a = op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto b = op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c = op.get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
#pragma clang loop unroll(full)
    for (uint i = 0; i < values_per_lane; ++i) {
        c[i] = 0.0f;
    }

    for (uint block = simdgroup * partition_step; block < k; block += partitions * partition_step) {
        uint packed[4][8];
        float local_scales[4], local_biases[4];
        const uint start_k = block + k_lane;
#pragma clang loop unroll(full)
        for (uint r = 0; r < 4; ++r) {
            const uint weight_row = first_output + row + 8 * r;
            const ulong weight_offset = (ulong)weight_row * (k / 4) + start_k / 4;
#pragma clang loop unroll(full)
            for (uint word = 0; word < 8; ++word) {
                packed[r][word] = codes[weight_offset + word];
            }
            const uint metadata = weight_row * (k / 64) + start_k / 64;
            local_scales[r] = float(scales[metadata]);
            local_biases[r] = float(biases[metadata]);
        }
#pragma clang loop unroll(full)
        for (uint word = 0; word < 8; ++word) {
#pragma clang loop unroll(full)
            for (uint i = 0; i < 4; ++i) {
                const uint key = start_k + 4 * word + i;
                a[i] = row < m ? input[(ulong)row * k + key] : bfloat(0.0f);
                a[4 + i] = row + 8 < m ? input[(ulong)(row + 8) * k + key] : bfloat(0.0f);
#pragma clang loop unroll(full)
                for (uint r = 0; r < 4; ++r) {
                    const float code = float((packed[r][word] >> (8 * i)) & 255u);
                    b[r * 4 + i] = bfloat(local_scales[r] * code + local_biases[r]);
                }
            }
            op.run(a, b, c);
        }
    }

    if (simdgroup > 0) {
        const uint slot = ((simdgroup - 1) * 32 + lane) * values_per_lane;
#pragma clang loop unroll(full)
        for (uint i = 0; i < values_per_lane; ++i) {
            partials[slot + i] = c[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simdgroup == 0) {
#pragma clang loop unroll(full)
        for (uint i = 0; i < values_per_lane; ++i) {
            const uint output_row = row + ((i / 4) % 2) * 8;
            const uint output_col = first_output + (i / 8) * 16 + col + i % 4;
            float value = c[i];
#pragma clang loop unroll(full)
            for (uint part = 0; part < partitions - 1; ++part) {
                value += partials[(part * 32 + lane) * values_per_lane + i];
            }
            if (output_row < m) {
                output[(ulong)output_row * n + output_col] = bfloat(value);
            }
        }
    }
}
