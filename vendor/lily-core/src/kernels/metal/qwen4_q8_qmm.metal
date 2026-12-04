// Copyright © 2023-2024 Apple Inc. (quantized_nax.h).
// Copyright © 2025 Apple Inc. (steel/gemm/nax.h).
// Adapted from MLX v0.32.5 quantized_nax.h and steel/gemm/nax.h, MIT.
// Specialize the staged affine QMM to Q8, group 64 and BF16 operands.
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

static inline void load_q8_qmm_words(device const uint* codes, thread uint* packed) {
#pragma clang loop unroll(full)
    for (uint i = 0; i < 8; ++i) {
        packed[i] = codes[i];
    }
}

static inline void store_q8_qmm_weights(threadgroup bfloat* tile, thread const uint* packed,
                                        float scale, float bias) {
#pragma clang loop unroll(full)
    for (uint i = 0; i < 8; ++i) {
        const uint word = packed[i];
#pragma clang loop unroll(full)
        for (uint byte = 0; byte < 4; ++byte) {
            tile[4 * i + byte] = bfloat(scale * float((word >> (8 * byte)) & 255u) + bias);
        }
    }
}

kernel void qwen4_q8_qmm_partial(device const uint* codes [[buffer(0)]],
                                 device const bfloat* scales [[buffer(1)]],
                                 device const bfloat* biases [[buffer(2)]],
                                 device const bfloat* input [[buffer(3)]],
                                 device float* output [[buffer(4)]],
                                 constant uint& k [[buffer(5)]],
                                 constant uint& n [[buffer(6)]],
                                 constant uint& m [[buffer(7)]],
                                 constant uint& partition_size [[buffer(8)]],
                                 uint3 group [[threadgroup_position_in_grid]],
                                 uint thread_id [[thread_index_in_threadgroup]],
                                 uint simdgroup [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint tile_size = 64 * 64;
    threadgroup bfloat weights[2 * tile_size];
    const uint start_k = group.z * partition_size;
    const uint start_col = group.x * 64;
    const uint start_row = group.y * 64 + simdgroup * 16;
    const uint weight_row = start_col + thread_id / 2;
    const uint weight_col = (thread_id % 2) * 32;
    const uint metadata = weight_row * (k / 64) + start_k / 64;
    const uint weights_offset = weight_row * (k / 4) + (start_k + weight_col) / 4;

    // Each lane holds four adjacent columns of two rows eight apart.
    const uint quad = lane >> 2;
    const uint row_fragment = (quad & 4) | ((lane >> 1) & 3);
    const uint col_fragment = ((quad & 2) | (lane & 1)) * 4;
    const uint input_row0 = min(start_row + row_fragment, m - 1);
    const uint input_row1 = min(start_row + row_fragment + 8, m - 1);
    const ulong input0 = (ulong)input_row0 * k + start_k + col_fragment;
    const ulong input1 = (ulong)input_row1 * k + start_k + col_fragment;

    using namespace mpp::tensor_ops;
    constexpr auto descriptor = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, metal::execution_simdgroup> op;
    auto left = op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto right = op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto tile_out = op.get_destination_cooperative_tensor<decltype(left), decltype(right), float>();
    float accumulators[2][16] = {{0.0f}};

    uint packed[8];
    const uint local_weights = (thread_id / 2) * 64 + weight_col;
    load_q8_qmm_words(codes + weights_offset, packed);
    store_q8_qmm_weights(weights + local_weights, packed, float(scales[metadata]), float(biases[metadata]));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint block = 0; block < partition_size; block += 64) {
        const bool next = block + 64 < partition_size;
        float next_scale = 0.0f, next_bias = 0.0f;
        if (next) {
            load_q8_qmm_words(codes + weights_offset + (block + 64) / 4, packed);
            next_scale = float(scales[metadata + block / 64 + 1]);
            next_bias = float(biases[metadata + block / 64 + 1]);
        }
        if (start_row < m) {
            const threadgroup bfloat* current = weights + ((block / 64) & 1) * tile_size;
#pragma clang loop unroll(full)
            for (uint inner = 0; inner < 64; inner += 16) {
#pragma clang loop unroll(full)
                for (uint i = 0; i < 4; ++i) {
                    left[i] = input[input0 + block + inner + i];
                    left[4 + i] = input[input1 + block + inner + i];
                }
#pragma clang loop unroll(full)
                for (uint panel = 0; panel < 2; ++panel) {
#pragma clang loop unroll(full)
                    for (uint i = 0; i < 16; ++i) {
                        const uint weight_fragment_row = panel * 32 + (i / 8) * 16 + row_fragment + ((i / 4) % 2) * 8;
                        right[i] = current[weight_fragment_row * 64 + inner + col_fragment + i % 4];
                        tile_out[i] = accumulators[panel][i];
                    }
                    op.run(left, right, tile_out);
#pragma clang loop unroll(full)
                    for (uint i = 0; i < 16; ++i) {
                        accumulators[panel][i] = tile_out[i];
                    }
                }
            }
        }
        if (next) {
            const uint stage = ((block / 64 + 1) & 1) * tile_size;
            store_q8_qmm_weights(weights + stage + local_weights, packed, next_scale, next_bias);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    output += (ulong)group.z * m * n;
#pragma clang loop unroll(full)
    for (uint panel = 0; panel < 2; ++panel) {
#pragma clang loop unroll(full)
        for (uint i = 0; i < 16; ++i) {
            const uint row = start_row + row_fragment + ((i / 4) % 2) * 8;
            const uint col = start_col + panel * 32 + (i / 8) * 16 + col_fragment + i % 4;
            if (row < m) {
                output[(ulong)row * n + col] = accumulators[panel][i];
            }
        }
    }
}

kernel void qwen4_q8_qmm_reduce(device const float* partials [[buffer(0)]],
                               device bfloat* output [[buffer(1)]],
                               constant uint& partitions [[buffer(2)]],
                               constant uint& values [[buffer(3)]],
                               uint index [[thread_position_in_grid]]) {
    float result = 0.0f;
    for (uint part = 0; part < partitions; ++part) {
        result += partials[part * values + index];
    }
    output[index] = bfloat(result);
}
