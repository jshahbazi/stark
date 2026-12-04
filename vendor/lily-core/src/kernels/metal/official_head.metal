// Official MLX head-output precision policy. F32 accumulation is preserved;
// final values are BF16-rounded and widened into the F32 sampler/scorer buffer.
// Stock evidence: mlx-serve046b6476 / MLX64ea011c QuantizedMatmul, output T=x.dtype.
// Contains the preserved native-body epilogue control and the scoped stock
// affine QMV fast port below, with separate validation records.

static inline float official_head_bf16_value(float value) {
    const uint bits = as_type<uint>(value);
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return as_type<float>((bits & 0xffff0000u) | 0x00400000u);
    }
    const uint rounded = bits + 0x7fffu + ((bits >> 16) & 1u);
    return as_type<float>(rounded & 0xffff0000u);
}

kernel void gemv_q4_bf16_bf16values_f32out(
    device const uint* codes [[buffer(0)]],
    device const bfloat* scales [[buffer(1)]],
    device const bfloat* biases [[buffer(2)]],
    device const bfloat* x [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant uint& K [[buffer(5)]],
    constant uint& GS [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
    GEMV_Q4_BODY(y[row] = official_head_bf16_value(sum))
}

kernel void official_head_round_bf16_values_f32(
    device float* values [[buffer(0)]],
    constant uint& count [[buffer(1)]],
    uint i [[thread_position_in_grid]]) {
    if (i < count) values[i] = official_head_bf16_value(values[i]);
}


// Copyright © 2023-2024 Apple Inc.
// Source: MLX64ea011cb65f14d9ce2737e60db9a4ae91ed7441
// mlx/backend/metal/kernels/quantized.h (MIT; see NOTICE).
// Exact affine Q4 qmv_fast helper/loop expressions. Local changes: symbol
// prefixes, inline spelling, F32 transport, and integer-RNE BF16 output store.
// SIMD geometry remains stock: 2 groups of32, four rows/group,16 K values/lane.
#include <metal_simdgroup>
static constant constexpr const int OFFICIAL_HEAD_MLX_SIMD_SIZE = 32;

template <int bits, int wsize = 8>
inline constexpr short official_head_mlx_get_pack_factor() {
  return (bits == 3 || bits == 5) ? 8 : (bits == 6 ? 4 : wsize / bits);
}

template <int bits, int wsize = 8>
inline constexpr short official_head_mlx_get_bytes_per_pack() {
  constexpr int power_of_2_bits = (bits & (bits - 1)) == 0;
  return power_of_2_bits ? (wsize / 8) : (bits == 5 ? 5 : 3);
}

template <typename T, typename U, int values_per_thread, int bits>
inline U official_head_mlx_load_vector(const device T* x, thread U* x_thread) {
  static_assert(
      bits == 2 || bits == 3 || bits == 4 || bits == 5 || bits == 6 ||
          bits == 8,
      "Template undefined for bits not in {2, 3, 4, 5, 6, 8}");

  U sum = 0;

  if (bits == 2) {
    for (int i = 0; i < values_per_thread; i += 4) {
      sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3];
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 4.0f;
      x_thread[i + 2] = x[i + 2] / 16.0f;
      x_thread[i + 3] = x[i + 3] / 64.0f;
    }
  }

  else if (bits == 3) {
    for (int i = 0; i < values_per_thread; i += 8) {
      sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3] + x[i + 4] + x[i + 5] +
          x[i + 6] + x[i + 7];
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 8.0f;
      x_thread[i + 2] = x[i + 2] / 64.0f;
      x_thread[i + 3] = x[i + 3] / 2.0f;
      x_thread[i + 4] = x[i + 4] / 16.0f;
      x_thread[i + 5] = x[i + 5] / 128.0f;
      x_thread[i + 6] = x[i + 6] / 4.0f;
      x_thread[i + 7] = x[i + 7] / 32.0f;
    }
  }

  else if (bits == 4) {
    for (int i = 0; i < values_per_thread; i += 4) {
      sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3];
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 16.0f;
      x_thread[i + 2] = x[i + 2] / 256.0f;
      x_thread[i + 3] = x[i + 3] / 4096.0f;
    }
  }

  else if (bits == 5) {
    for (int i = 0; i < values_per_thread; i += 8) {
      sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3] + x[i + 4] + x[i + 5] +
          x[i + 6] + x[i + 7];
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 32.0f;
      x_thread[i + 2] = x[i + 2] / 4.0f;
      x_thread[i + 3] = x[i + 3] / 128.0f;
      x_thread[i + 4] = x[i + 4] / 16.0f;
      x_thread[i + 5] = x[i + 5] / 2.0f;
      x_thread[i + 6] = x[i + 6] / 64.0f;
      x_thread[i + 7] = x[i + 7] / 8.0f;
    }
  }

  else if (bits == 6) {
    for (int i = 0; i < values_per_thread; i += 4) {
      sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3];
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 64.0f;
      x_thread[i + 2] = x[i + 2] / 16.0f;
      x_thread[i + 3] = x[i + 3] / 4.0f;
    }
  }

  else if (bits == 8) {
    for (int i = 0; i < values_per_thread; i++) {
      sum += x[i];
      x_thread[i] = x[i];
    }
  }

  return sum;
}

template <typename U, int values_per_thread, int bits>
inline U official_head_mlx_qdot(
    const device uint8_t* w,
    const thread U* x_thread,
    U scale,
    U bias,
    U sum) {
  static_assert(
      bits == 2 || bits == 3 || bits == 4 || bits == 5 || bits == 6 ||
          bits == 8,
      "Template undefined for bits not in {2, 3, 4, 5, 6, 8}");

  U accum = 0;

  if (bits == 2) {
    for (int i = 0; i < (values_per_thread / 4); i++) {
      accum +=
          (x_thread[4 * i] * (w[i] & 0x03) +
           x_thread[4 * i + 1] * (w[i] & 0x0c) +
           x_thread[4 * i + 2] * (w[i] & 0x30) +
           x_thread[4 * i + 3] * (w[i] & 0xc0));
    }
  }

  else if (bits == 3) {
    for (int i = 0; i < (values_per_thread / 8); i++) {
      x_thread += 8 * i;
      w += 3 * i;

      accum += (w[0] & 0x07) * x_thread[0];
      accum += (w[0] & 0x38) * x_thread[1];
      accum += (w[0] & 0xc0) * x_thread[2];
      accum += (w[1] & 0x01) * (x_thread[2] * 256.0f);

      accum += (w[1] & 0x0e) * x_thread[3];
      accum += (w[1] & 0x70) * x_thread[4];
      accum += (w[1] & 0x80) * x_thread[5];
      accum += (w[2] & 0x03) * (x_thread[5] * 256.0f);

      accum += (w[2] & 0x1c) * x_thread[6];
      accum += (w[2] & 0xe0) * x_thread[7];
    }
  }

  else if (bits == 4) {
    const device uint16_t* ws = (const device uint16_t*)w;
    for (int i = 0; i < (values_per_thread / 4); i++) {
      accum +=
          (x_thread[4 * i] * (ws[i] & 0x000f) +
           x_thread[4 * i + 1] * (ws[i] & 0x00f0) +
           x_thread[4 * i + 2] * (ws[i] & 0x0f00) +
           x_thread[4 * i + 3] * (ws[i] & 0xf000));
    }
  }

  else if (bits == 5) {
    for (int i = 0; i < (values_per_thread / 8); i++) {
      x_thread += 8 * i;
      w += 5 * i;

      accum += (w[0] & 0x1f) * x_thread[0];
      accum += (w[0] & 0xe0) * x_thread[1];
      accum += (w[1] & 0x3) * (x_thread[1] * 256.0f);
      accum += (w[1] & 0x7c) * x_thread[2];
      accum += (w[1] & 0x80) * x_thread[3];
      accum += (w[2] & 0xf) * (x_thread[3] * 256.0f);
      accum += (w[2] & 0xf0) * x_thread[4];
      accum += (w[3] & 0x1) * (x_thread[4] * 256.0f);
      accum += (w[3] & 0x3e) * x_thread[5];
      accum += (w[3] & 0xc0) * x_thread[6];
      accum += (w[4] & 0x7) * (x_thread[6] * 256.0f);
      accum += (w[4] & 0xf8) * x_thread[7];
    }
  }

  else if (bits == 6) {
    for (int i = 0; i < (values_per_thread / 4); i++) {
      x_thread += 4 * i;
      w += 3 * i;

      accum += (w[0] & 0x3f) * x_thread[0];

      accum += (w[0] & 0xc0) * x_thread[1];
      accum += (w[1] & 0x0f) * (x_thread[1] * 256.0f);

      accum += (w[1] & 0xf0) * x_thread[2];
      accum += (w[2] & 0x03) * (x_thread[2] * 256.0f);

      accum += (w[2] & 0xfc) * x_thread[3];
    }
  }

  else if (bits == 8) {
    for (int i = 0; i < values_per_thread; i++) {
      accum += x_thread[i] * w[i];
    }
  }

  return scale * accum + sum * bias;
}

template <typename T, int group_size, int bits>
inline void official_head_mlx_qmv_fast_impl(
    const device uint32_t* w,
    const device T* scales,
    const device T* biases,
    const device T* x,
    device float* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int packs_per_thread = bits == 2 ? 1 : 2;
  constexpr int num_simdgroups = 2;
  constexpr int results_per_simdgroup = 4;
  constexpr int pack_factor = official_head_mlx_get_pack_factor<bits, 32>();
  constexpr int bytes_per_pack = official_head_mlx_get_bytes_per_pack<bits, 32>();
  constexpr int values_per_thread = pack_factor * packs_per_thread;
  constexpr int block_size = values_per_thread * OFFICIAL_HEAD_MLX_SIMD_SIZE;
  constexpr int scale_step_per_thread = group_size / values_per_thread;

  const device uint8_t* ws = (const device uint8_t*)w;

  typedef float U;

  thread U x_thread[values_per_thread];
  thread U result[results_per_simdgroup] = {0};

  // Adjust positions
  const int in_vec_size_w = in_vec_size * bytes_per_pack / pack_factor;
  const int in_vec_size_g = in_vec_size / group_size;
  const int out_row = tid.y * (num_simdgroups * results_per_simdgroup) +
      simd_gid * results_per_simdgroup;

  ws += out_row * in_vec_size_w + simd_lid * packs_per_thread * bytes_per_pack;
  scales += out_row * in_vec_size_g + simd_lid / scale_step_per_thread;
  biases += out_row * in_vec_size_g + simd_lid / scale_step_per_thread;
  x += tid.x * in_vec_size + simd_lid * values_per_thread;
  y += tid.x * out_vec_size + out_row;

  for (int k = 0; k < in_vec_size; k += block_size) {
    U sum = official_head_mlx_load_vector<T, U, values_per_thread, bits>(x, x_thread);

    for (int row = 0; row < results_per_simdgroup; row++) {
      auto wl = (const device uint8_t*)(ws + row * in_vec_size_w);
      const device T* sl = scales + row * in_vec_size_g;
      const device T* bl = biases + row * in_vec_size_g;

      U s = sl[0];
      U b = bl[0];
      result[row] += official_head_mlx_qdot<U, values_per_thread, bits>(wl, x_thread, s, b, sum);
    }

    ws += block_size * bytes_per_pack / pack_factor;
    scales += block_size / group_size;
    biases += block_size / group_size;
    x += block_size;
  }

  for (int row = 0; row < results_per_simdgroup; row++) {
    result[row] = simd_sum(result[row]);
    if (simd_lid == 0) {
      y[row] = official_head_bf16_value(result[row]);
    }
  }
}

kernel void official_head_qmv_fast_q4_g64_bf16_values_f32(
    device const uint* codes [[buffer(0)]],
    device const bfloat* scales [[buffer(1)]],
    device const bfloat* biases [[buffer(2)]],
    device const bfloat* x [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant int& K [[buffer(5)]],
    constant int& N [[buffer(6)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
    official_head_mlx_qmv_fast_impl<bfloat, 64, 4>(
        codes, scales, biases, x, y, K, N, tid, simd_gid, simd_lid);
}

// Stark's short-verifier adaptation of the stock helper above. The input
// axis lives in registers; packed codes and affine terms are loaded once
// across it. Every accumulator has the original stock K and SIMD ordering.
template <int M>
inline void official_head_mlx_qmv_exact_rows_impl(
    const device uint* codes,
    const device bfloat* scales,
    const device bfloat* biases,
    const device bfloat* x,
    device float* y,
    constant int& K,
    constant int& N,
    uint3 tid,
    uint simd_gid,
    uint simd_lid) {
    constexpr int values_per_thread = 16;
    constexpr int block_size = values_per_thread * 32;
    constexpr int results_per_simdgroup = 4;
    const int out_row = tid.y * 8 + simd_gid * results_per_simdgroup;
    const int row_bytes = K / 2;
    const int groups_per_row = K / 64;
    const device uchar* ws = reinterpret_cast<const device uchar*>(codes)
        + out_row * row_bytes + simd_lid * 8;
    scales += out_row * groups_per_row + simd_lid / 4;
    biases += out_row * groups_per_row + simd_lid / 4;
    x += simd_lid * values_per_thread;
    float result[M][results_per_simdgroup] = {};
    for (int k = 0; k < K; k += block_size) {
        float x_thread[M][values_per_thread];
        float sums[M];
        #pragma clang loop unroll(full)
        for (int input = 0; input < M; ++input) {
            sums[input] = official_head_mlx_load_vector<
                bfloat, float, values_per_thread, 4>(x + input * K, x_thread[input]);
        }
        #pragma clang loop unroll(full)
        for (int row = 0; row < results_per_simdgroup; ++row) {
            const device ushort* packed = reinterpret_cast<const device ushort*>(
                ws + row * row_bytes);
            ushort words[4];
            #pragma clang loop unroll(full)
            for (int word = 0; word < 4; ++word) words[word] = packed[word];
            const float scale = float(scales[row * groups_per_row]);
            const float bias = float(biases[row * groups_per_row]);
            #pragma clang loop unroll(full)
            for (int input = 0; input < M; ++input) {
                float accum = 0;
                #pragma clang loop unroll(full)
                for (int word = 0; word < 4; ++word) {
                    accum +=
                        (x_thread[input][4 * word] * (words[word] & 0x000f) +
                         x_thread[input][4 * word + 1] * (words[word] & 0x00f0) +
                         x_thread[input][4 * word + 2] * (words[word] & 0x0f00) +
                         x_thread[input][4 * word + 3] * (words[word] & 0xf000));
                }
                result[input][row] += scale * accum + sums[input] * bias;
            }
        }
        ws += block_size / 2;
        scales += block_size / 64;
        biases += block_size / 64;
        x += block_size;
    }
    #pragma clang loop unroll(full)
    for (int input = 0; input < M; ++input) {
        #pragma clang loop unroll(full)
        for (int row = 0; row < results_per_simdgroup; ++row) {
            const float value = simd_sum(result[input][row]);
            if (simd_lid == 0) {
                y[input * N + out_row + row] = official_head_bf16_value(value);
            }
        }
    }
}

#define OFFICIAL_HEAD_EXACT_ROWS(M) \
kernel void official_head_qmv_exact_rows##M##_q4_g64_bf16_values_f32( \
    device const uint* codes [[buffer(0)]], \
    device const bfloat* scales [[buffer(1)]], \
    device const bfloat* biases [[buffer(2)]], \
    device const bfloat* x [[buffer(3)]], \
    device float* y [[buffer(4)]], \
    constant int& K [[buffer(5)]], \
    constant int& N [[buffer(6)]], \
    uint3 tid [[threadgroup_position_in_grid]], \
    uint simd_gid [[simdgroup_index_in_threadgroup]], \
    uint simd_lid [[thread_index_in_simdgroup]]) { \
    official_head_mlx_qmv_exact_rows_impl<M>( \
        codes, scales, biases, x, y, K, N, tid, simd_gid, simd_lid); \
}
OFFICIAL_HEAD_EXACT_ROWS(2)
OFFICIAL_HEAD_EXACT_ROWS(3)
OFFICIAL_HEAD_EXACT_ROWS(4)
OFFICIAL_HEAD_EXACT_ROWS(5)
