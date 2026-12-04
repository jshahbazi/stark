// SPDX-License-Identifier: MIT
// Affine gather-QMV uses the MLX 0.32.5 lane and reduction order from
// quantized.h. Copyright (c) 2023-2024 Apple Inc. See LICENSE.mlx.
// The surrounding gate/up fusion and ordered expert blend are Stark-local.
static inline float qwen4_gather_load(const device bfloat* row, thread float* x) {
    float sum = 0.0f;
    for (uint i = 0; i < 16; i += 4) {
        sum += float(row[i]) + float(row[i+1]) + float(row[i+2]) + float(row[i+3]);
        x[i] = float(row[i]);
        x[i+1] = float(row[i+1]) / 16.0f;
        x[i+2] = float(row[i+2]) / 256.0f;
        x[i+3] = float(row[i+3]) / 4096.0f;
    }
    return sum;
}
kernel void qwen4_gather_q4_gate_up(
    device const uchar* gate_codes [[buffer(0)]], device const bfloat* gate_scales [[buffer(1)]],
    device const bfloat* gate_biases [[buffer(2)]], device const uchar* up_codes [[buffer(3)]],
    device const bfloat* up_scales [[buffer(4)]], device const bfloat* up_biases [[buffer(5)]],
    device const bfloat* x [[buffer(6)]], device const uint* ids [[buffer(7)]],
    device bfloat* out [[buffer(8)]], uint3 group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint K = 2048, N = 512, routes = 8;
    const uint pair = group.y * routes + group.z;
    const uint first = group.x * 8 + simd * 4;
    const ulong expert_row = ulong(ids[pair]) * N + first;
    float gate[4] = {}, up[4] = {};
    for (uint base = lane * 16; base < K; base += 512) {
        float input[16];
        float sum = qwen4_gather_load(x + ulong(group.y) * K + base, input);
        for (uint r = 0; r < 4; ++r) {
            ulong offset = (expert_row + r) * K + base;
            gate[r] += official_q8_gdn_qdot<float, 16, 4>(gate_codes + offset/2, input,
                float(gate_scales[offset/64]), float(gate_biases[offset/64]), sum);
            up[r] += official_q8_gdn_qdot<float, 16, 4>(up_codes + offset/2, input,
                float(up_scales[offset/64]), float(up_biases[offset/64]), sum);
        }
    }
    for (uint r = 0; r < 4; ++r) {
        float g = simd_sum(gate[r]), u = simd_sum(up[r]);
        if (lane == 0) out[ulong(pair) * N + first + r] = qwen4_moe_swiglu(bfloat(g), bfloat(u));
    }
}

template<typename Gate>
inline void qwen4_gather_q4_down(const device uchar* codes, const device bfloat* scales,
    const device bfloat* biases, const device bfloat* x, const device uint* ids,
    const device float* scores, const device bfloat* shared, const device Gate* gate,
    device bfloat* out, uint2 group, uint slot, uint lane, threadgroup bfloat projected[8][4]) {
    constexpr uint K = 512, N = 2048, routes = 8;
    const uint pair = group.y * routes + slot, first = group.x * 4;
    float input[16];
    const uint base = lane * 16;
    float sum = qwen4_gather_load(x + ulong(pair) * K + base, input);
    for (uint r = 0; r < 4; ++r) {
        ulong offset = (ulong(ids[pair]) * N + first + r) * K + base;
        float value = official_q8_gdn_qdot<float, 16, 4>(codes + offset/2, input,
            float(scales[offset/64]),float(biases[offset/64]),sum);
        value = simd_sum(value);
        if (lane == 0) projected[slot][r] = bfloat(value);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (slot == 0 && lane < 4) {
        float acc = 0.0f;
        for (uint i = 0; i < routes; ++i)
            acc = qwen4_moe_weighted_add(acc, scores[group.y * routes+i], float(projected[i][lane]));
        ulong dest = ulong(group.y) * N + first + lane;
        out[dest] = qwen4_moe_shared_add(acc, float(gate[group.y]), shared[dest]);
    }
}

#define QWEN4_GATHER_DOWN(NAME, GATE) \
kernel void NAME(const device uchar* codes [[buffer(0)]], const device bfloat* scales [[buffer(1)]], \
    const device bfloat* biases [[buffer(2)]], const device bfloat* x [[buffer(3)]], \
    const device uint* ids [[buffer(4)]], const device float* scores [[buffer(5)]], \
    const device bfloat* shared [[buffer(6)]], const device GATE* gate [[buffer(7)]], \
    device bfloat* out [[buffer(8)]], uint2 group [[threadgroup_position_in_grid]], \
    uint slot [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup bfloat projected[8][4]; \
    qwen4_gather_q4_down(codes,scales,biases,x,ids,scores,shared,gate,out,group,slot,lane,projected); \
}
QWEN4_GATHER_DOWN(qwen4_gather_down_bf16, bfloat)
QWEN4_GATHER_DOWN(qwen4_gather_down_f32, float)
