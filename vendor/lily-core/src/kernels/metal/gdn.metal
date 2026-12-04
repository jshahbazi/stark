// Gated DeltaNet recurrence, causal depthwise conv1d, and gated RMSNorm.
// The gated delta step is adapted from MLX-LM; see NOTICE.
#include <metal_stdlib>
using namespace metal;

#define DIM 128

// Output-gate activation selector shared by the gated norms: 0 = SiLU
// (Qwen3.5), 1 = sigmoid (Qwen3.8-Flash-Next's `output_gate_type`).
#define GDN_GATE_SILU 0u
#define GDN_GATE_SIGMOID 1u

static inline float gate_activation(float gate, uint gate_act) {
    const float sig = 1.0f / (1.0f + exp(-gate));
    return gate_act == GDN_GATE_SIGMOID ? sig : gate * sig;
}

// Rows of the state a decode-step thread loads per register block.
#define GDN_STEP_RB 8

// One GDN decode step per value head; each thread owns one state column.
// Value head h uses key head h / vpk; state is FP32 [H, DIM, DIM].
template <typename StateT>
static inline float gdn_step_body(device const bfloat* q,
                                 device const bfloat* k,
                                 device const bfloat* v,
                                 device const bfloat* a,
                                 device const bfloat* b,
                                 device const float* a_log,
                                 device const bfloat* dt_bias,
                                 device StateT* state,
                                 float scale,
                                 uint vpk,
                                 uint h,
                                 uint tid,
                                 uint sg,
                                 uint lane,
                                 threadgroup float* q_norm,
                                 threadgroup float* k_norm,
                                 threadgroup float* part_q,
                                 threadgroup float* part_k,
                                 threadgroup float* gates) {

    const uint hk = h / vpk;
    float qv = float(q[hk * DIM + tid]);
    float kv = float(k[hk * DIM + tid]);
    float sq = simd_sum(qv * qv);
    float sk = simd_sum(kv * kv);
    if (lane == 0) {
        part_q[sg] = sq;
        part_k[sg] = sk;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tq = 0.0f;
        float tk = 0.0f;
        for (uint i = 0; i < DIM / 32; ++i) {
            tq += part_q[i];
            tk += part_k[i];
        }
        // Keep zero rows finite.
        gates[0] = 1.0f / max(sqrt(tq), 1e-12f);
        gates[1] = 1.0f / max(sqrt(tk), 1e-12f);
        // Stable softplus.
        float x = float(a[h]) + float(dt_bias[h]);
        float softplus = x > 20.0f ? x : log(1.0f + exp(x));
        gates[2] = exp(-exp(a_log[h]) * softplus);
        gates[3] = 1.0f / (1.0f + exp(-float(b[h])));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    q_norm[tid] = qv * gates[0] * scale;
    k_norm[tid] = kv * gates[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float decay = gates[2];
    float beta = gates[3];
    device StateT* st = state + (ulong)h * DIM * DIM;

    // Predict from the fully decayed state before applying the delta update.
    // Both walks take the column in register blocks of GDN_STEP_RB rows
    // (the loads of a block issued before its math) in the same
    // accumulation order as a plain loop: the plain loop left the compiler
    // pipelining one or two loads and ran the 48 heads' step at 19 us
    // per layer in the decode chain against 16 for the blocked one
    // (docs/performance.md); 16- and 32-row blocks measured within a
    // microsecond of 8 but moved the fast-math contraction, 8 is
    // bit-identical to the plain loop.
    float kv_pred = 0.0f;
    for (uint k0 = 0; k0 < DIM; k0 += GDN_STEP_RB) {
        float sv[GDN_STEP_RB];
        _Pragma("clang loop unroll(full)")
        for (uint j = 0; j < GDN_STEP_RB; ++j) {
            sv[j] = float(st[(k0 + j) * DIM + tid]);
        }
        _Pragma("clang loop unroll(full)")
        for (uint j = 0; j < GDN_STEP_RB; ++j) {
            kv_pred += k_norm[k0 + j] * sv[j] * decay;
        }
    }
    const float v_new = (float(v[h * DIM + tid]) - kv_pred) * beta;
    float o = 0.0f;
    for (uint k0 = 0; k0 < DIM; k0 += GDN_STEP_RB) {
        float sv[GDN_STEP_RB];
        _Pragma("clang loop unroll(full)")
        for (uint j = 0; j < GDN_STEP_RB; ++j) {
            sv[j] = float(st[(k0 + j) * DIM + tid]);
        }
        _Pragma("clang loop unroll(full)")
        for (uint j = 0; j < GDN_STEP_RB; ++j) {
            const float updated = sv[j] * decay + k_norm[k0 + j] * v_new;
            st[(k0 + j) * DIM + tid] = StateT(updated);
            o += q_norm[k0 + j] * updated;
        }
    }
    return o;
}

// Modified by Stark: keep each thread's BF16-rounded raw value local. No
// other thread reads it before the following norm reduction.
#define GDN_STEP_GATED_WRAPPER(NAME, STATE_T)                                 \
kernel void NAME(device const bfloat* q       [[buffer(0)]],                  \
                 device const bfloat* k       [[buffer(1)]],                  \
                 device const bfloat* v       [[buffer(2)]],                  \
                 device const bfloat* a       [[buffer(3)]],                  \
                 device const bfloat* b       [[buffer(4)]],                  \
                 device const float*  a_log   [[buffer(5)]],                  \
                 device const bfloat* dt_bias [[buffer(6)]],                  \
                 device STATE_T*      state   [[buffer(7)]],                  \
                 device const bfloat* z       [[buffer(8)]],                  \
                 device const float*  norm_w  [[buffer(9)]],                  \
                 device bfloat*       out     [[buffer(10)]],                 \
                 constant float&      scale   [[buffer(11)]],                 \
                 constant uint&       vpk     [[buffer(12)]],                 \
                 constant float&      eps     [[buffer(13)]],                 \
                 constant uint&       gate_act [[buffer(14)]],                \
                 uint h    [[threadgroup_position_in_grid]],                  \
                 uint tid  [[thread_index_in_threadgroup]],                   \
                 uint sg   [[simdgroup_index_in_threadgroup]],                \
                 uint lane [[thread_index_in_simdgroup]]) {                   \
    threadgroup float q_norm[DIM];                                            \
    threadgroup float k_norm[DIM];                                            \
    threadgroup float part_q[DIM / 32];                                       \
    threadgroup float part_k[DIM / 32];                                       \
    threadgroup float gates[4];                                               \
    threadgroup float norm_part[DIM / 32];                                    \
    threadgroup float inv_rms = 0.0f;                                         \
    const float o = gdn_step_body(q, k, v, a, b, a_log, dt_bias, state,      \
                                  scale, vpk, h, tid, sg, lane, q_norm,       \
                                  k_norm, part_q, part_k, gates);             \
    const float rv = float(bfloat(o));                                        \
    const float ss = simd_sum(rv * rv);                                       \
    if (lane == 0) {                                                          \
        norm_part[sg] = ss;                                                   \
    }                                                                         \
    threadgroup_barrier(mem_flags::mem_threadgroup);                          \
    if (tid == 0) {                                                           \
        float total = 0.0f;                                                   \
        for (uint i = 0; i < DIM / 32; ++i) {                                \
            total += norm_part[i];                                            \
        }                                                                     \
        inv_rms = rsqrt(total / float(DIM) + eps);                            \
    }                                                                         \
    threadgroup_barrier(mem_flags::mem_threadgroup);                          \
    const float gate = float(z[h * DIM + tid]);                               \
    const float act = gate_activation(gate, gate_act);                        \
    out[h * DIM + tid] = bfloat(norm_w[tid] * rv * inv_rms * act);            \
}

GDN_STEP_GATED_WRAPPER(gdn_step_gated, float)
#undef GDN_STEP_GATED_WRAPPER

// Stark's short verification scan retains the ordinary decode helper and
// output-rounding boundary. All rows of one value head run in one threadgroup.
kernel void gdn_verify_gated_exact(device const bfloat* qkv [[buffer(0)]],
                                  device const bfloat* a [[buffer(1)]],
                                  device const bfloat* b [[buffer(2)]],
                                  device const float* a_log [[buffer(3)]],
                                  device const bfloat* dt_bias [[buffer(4)]],
                                  device float* state [[buffer(5)]],
                                  device const bfloat* z [[buffer(6)]],
                                  device const float* norm_w [[buffer(7)]],
                                  device bfloat* out [[buffer(8)]],
                                  device float* mid [[buffer(9)]],
                                  constant uint& M [[buffer(10)]],
                                  constant uint& H [[buffer(11)]],
                                  constant uint& HK [[buffer(12)]],
                                  constant uint& mid_count [[buffer(13)]],
                                  constant float& scale [[buffer(14)]],
                                  constant float& eps [[buffer(15)]],
                                  constant uint& gate_act [[buffer(16)]],
                                  uint h [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float q_norm[DIM];
    threadgroup float k_norm[DIM];
    threadgroup float part_q[DIM / 32];
    threadgroup float part_k[DIM / 32];
    threadgroup float gates[4];
    threadgroup float norm_part[DIM / 32];
    threadgroup float inv_rms;
    const uint C = (2 * HK + H) * DIM;
    for (uint row = 0; row < M; ++row) {
        device const bfloat* raw = qkv + (ulong)row * C;
        const float o = gdn_step_body(raw, raw + HK * DIM, raw + 2 * HK * DIM,
            a + (ulong)row * H, b + (ulong)row * H, a_log, dt_bias, state,
            scale, H / HK, h, tid, sg, lane, q_norm, k_norm, part_q, part_k, gates);
        const float rv = float(bfloat(o));
        const float ss = simd_sum(rv * rv);
        if (lane == 0) {
            norm_part[sg] = ss;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float total = 0.0f;
            for (uint i = 0; i < DIM / 32; ++i) {
                total += norm_part[i];
            }
            inv_rms = rsqrt(total / float(DIM) + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const ulong at = ((ulong)row * H + h) * DIM + tid;
        const float gate = float(z[at]);
        const float act = gate_activation(gate, gate_act);
        out[at] = bfloat(norm_w[tid] * rv * inv_rms * act);
        if (row < mid_count) {
            for (uint k0 = 0; k0 < DIM; ++k0) {
                const ulong index = ((ulong)h * DIM + k0) * DIM + tid;
                mid[(ulong)row * H * DIM * DIM + index] = state[index];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    }
}

// Register-resident alternative of the same short scan. Each thread retains
// its state column across the rows.
// Modified by Stark: the state is read from `state_in` and only the final
// row's state is written, to `state_out`; no per-row captures. Each thread
// reads its whole column before it writes it, so `state_in` may alias
// `state_out` (in place). A verify pass keeps the pre-verify state by
// writing to a separate buffer; rollback reruns this same kernel from that
// state over the accepted rows only (replay), which reproduces ordinary
// decode's state bytes for every accepted prefix.
kernel void gdn_verify_gated_exact_register(device const bfloat* qkv [[buffer(0)]],
                                           device const bfloat* a [[buffer(1)]],
                                           device const bfloat* b [[buffer(2)]],
                                           device const float* a_log [[buffer(3)]],
                                           device const bfloat* dt_bias [[buffer(4)]],
                                           device const float* state_in [[buffer(5)]],
                                           device const bfloat* z [[buffer(6)]],
                                           device const float* norm_w [[buffer(7)]],
                                           device bfloat* out [[buffer(8)]],
                                           device float* state_out [[buffer(9)]],
                                           constant uint& M [[buffer(10)]],
                                           constant uint& H [[buffer(11)]],
                                           constant uint& HK [[buffer(12)]],
                                           constant float& scale [[buffer(13)]],
                                           constant float& eps [[buffer(14)]],
                                           constant uint& gate_act [[buffer(15)]],
                                           uint h [[threadgroup_position_in_grid]],
                                           uint tid [[thread_index_in_threadgroup]],
                                           uint sg [[simdgroup_index_in_threadgroup]],
                                           uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float q_norm[DIM];
    threadgroup float k_norm[DIM];
    threadgroup float part_q[DIM / 32];
    threadgroup float part_k[DIM / 32];
    threadgroup float gates[4];
    threadgroup float norm_part[DIM / 32];
    threadgroup float inv_rms;
    const uint C = (2 * HK + H) * DIM;
    const uint hk = h / (H / HK);
    device const float* st = state_in + (ulong)h * DIM * DIM;
    float column[DIM];
    for (uint k0 = 0; k0 < DIM; ++k0) {
        column[k0] = st[k0 * DIM + tid];
    }
    for (uint row = 0; row < M; ++row) {
        device const bfloat* raw = qkv + (ulong)row * C;
        float qv = float(raw[hk * DIM + tid]);
        float kv = float(raw[(HK + hk) * DIM + tid]);
        float sq = simd_sum(qv * qv);
        float sk = simd_sum(kv * kv);
        if (lane == 0) {
            part_q[sg] = sq;
            part_k[sg] = sk;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float tq = 0.0f;
            float tk = 0.0f;
            for (uint i = 0; i < DIM / 32; ++i) {
                tq += part_q[i];
                tk += part_k[i];
            }
            gates[0] = 1.0f / max(sqrt(tq), 1e-12f);
            gates[1] = 1.0f / max(sqrt(tk), 1e-12f);
            float x = float(a[(ulong)row * H + h]) + float(dt_bias[h]);
            float softplus = x > 20.0f ? x : log(1.0f + exp(x));
            gates[2] = exp(-exp(a_log[h]) * softplus);
            gates[3] = 1.0f / (1.0f + exp(-float(b[(ulong)row * H + h])));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        q_norm[tid] = qv * gates[0] * scale;
        k_norm[tid] = kv * gates[1];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float decay = gates[2];
        float beta = gates[3];
        float kv_pred = 0.0f;
        for (uint k0 = 0; k0 < DIM; k0 += GDN_STEP_RB) {
            float sv[GDN_STEP_RB];
            _Pragma("clang loop unroll(full)")
            for (uint j = 0; j < GDN_STEP_RB; ++j) {
                sv[j] = column[k0 + j];
            }
            _Pragma("clang loop unroll(full)")
            for (uint j = 0; j < GDN_STEP_RB; ++j) {
                kv_pred += k_norm[k0 + j] * sv[j] * decay;
            }
        }
        const float v_new = (float(raw[(2 * HK + h) * DIM + tid]) - kv_pred) * beta;
        float o = 0.0f;
        for (uint k0 = 0; k0 < DIM; k0 += GDN_STEP_RB) {
            float sv[GDN_STEP_RB];
            _Pragma("clang loop unroll(full)")
            for (uint j = 0; j < GDN_STEP_RB; ++j) {
                sv[j] = column[k0 + j];
            }
            _Pragma("clang loop unroll(full)")
            for (uint j = 0; j < GDN_STEP_RB; ++j) {
                const float updated = sv[j] * decay + k_norm[k0 + j] * v_new;
                column[k0 + j] = updated;
                o += q_norm[k0 + j] * updated;
            }
        }
        const float rv = float(bfloat(o));
        const float ss = simd_sum(rv * rv);
        if (lane == 0) {
            norm_part[sg] = ss;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float total = 0.0f;
            for (uint i = 0; i < DIM / 32; ++i) {
                total += norm_part[i];
            }
            inv_rms = rsqrt(total / float(DIM) + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const ulong at = ((ulong)row * H + h) * DIM + tid;
        const float gate = float(z[at]);
        const float act = gate_activation(gate, gate_act);
        out[at] = bfloat(norm_w[tid] * rv * inv_rms * act);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    device float* final_state = state_out + (ulong)h * DIM * DIM;
    for (uint k0 = 0; k0 < DIM; ++k0) {
        final_state[k0 * DIM + tid] = column[k0];
    }
}

// Normalizes q/k rows for the register scan.
kernel void gdn_qk_l2norm(device const bfloat* qkv   [[buffer(0)]],  // [M, C]
                          device bfloat*       qk    [[buffer(1)]],  // [M, 2*HK*DIM]
                          constant float&      scale [[buffer(2)]],
                          constant uint&       HK    [[buffer(3)]],
                          constant uint&       H     [[buffer(4)]],
                          uint3 gid  [[thread_position_in_grid]],
                          uint  lane [[thread_index_in_simdgroup]]) {
    const uint hk = gid.y;
    const ulong row = (ulong)gid.z * (2 * HK + H) * DIM;
    const ulong out_row = (ulong)gid.z * 2 * HK * DIM;
    float qv[DIM / 32], kv[DIM / 32];
    float sq = 0.0f, sk = 0.0f;
    for (uint i = 0; i < DIM / 32; ++i) {
        uint d = lane + 32 * i;
        qv[i] = float(qkv[row + hk * DIM + d]);
        kv[i] = float(qkv[row + (HK + hk) * DIM + d]);
        sq += qv[i] * qv[i];
        sk += kv[i] * kv[i];
    }
    float inv_q = 1.0f / max(sqrt(simd_sum(sq)), 1e-12f);
    float inv_k = 1.0f / max(sqrt(simd_sum(sk)), 1e-12f);
    for (uint i = 0; i < DIM / 32; ++i) {
        uint d = lane + 32 * i;
        qk[out_row + hk * DIM + d] = bfloat(qv[i] * inv_q * scale);
        qk[out_row + (HK + hk) * DIM + d] = bfloat(kv[i] * inv_k);
    }
}

// Computes FP32 decay and beta gates.
kernel void gdn_gates(device const bfloat* a       [[buffer(0)]],  // [M, H]
                      device const bfloat* b       [[buffer(1)]],  // [M, H]
                      device const float*  a_log   [[buffer(2)]],  // [H]
                      device const bfloat* dt_bias [[buffer(3)]],  // [H]
                      device float*        decay   [[buffer(4)]],  // [M, H]
                      device float*        beta    [[buffer(5)]],  // [M, H]
                      constant uint&       H       [[buffer(6)]],
                      uint gid [[thread_position_in_grid]]) {
    uint h = gid % H;
    float x = float(a[gid]) + float(dt_bias[h]);
    float softplus = x > 20.0f ? x : log(1.0f + exp(x));
    decay[gid] = exp(-exp(a_log[h]) * softplus);
    beta[gid] = 1.0f / (1.0f + exp(-float(b[gid])));
}

// Register-resident prefill scan over tokens, one simdgroup per value column.
// After token t < mid_count the running state is also written to `mid` slot t
// (`[mid_count, H, DIM, DIM]`), so a caller that later rejects tokens t+1..
// can roll the recurrence back without rerunning it.
template <typename StateT>
static inline void gdn_prefill_regscan_body(device const bfloat* qkv,
                                            device const bfloat* qk,
                                            device const float* decay,
                                            device const float* beta,
                                            device StateT* state,
                                            device bfloat* out,
                                            device StateT* mid,
                                            uint M,
                                            uint H,
                                            uint vpk,
                                            uint mid_count,
                                            uint2 tg,
                                            uint sg,
                                            uint lane) {
    const uint NK = DIM / 32;  // state rows per lane
    const uint h = tg.x;
    const uint dv = tg.y * 4 + sg;
    const uint HK = H / vpk;
    const uint hk = h / vpk;
    const uint C = (2 * HK + H) * DIM;

    // Each lane owns NK rows of one state column.
    device StateT* st = state + ((ulong)h * DIM + NK * lane) * DIM + dv;
    float s[NK];
    for (uint i = 0; i < NK; ++i) {
        s[i] = st[i * DIM];
    }

    for (uint t = 0; t < M; ++t) {
        device const bfloat* qrow =
            qk + (ulong)t * 2 * HK * DIM + hk * DIM + NK * lane;
        device const bfloat* krow = qrow + HK * DIM;
        float g = decay[t * H + h];
        float kh[NK];
        float kv = 0.0f;
        for (uint i = 0; i < NK; ++i) {
            kh[i] = float(krow[i]);
            s[i] *= g;
            kv += kh[i] * s[i];
        }
        kv = simd_sum(kv);
        float v_new = (float(qkv[(ulong)t * C + (2 * HK + h) * DIM + dv]) - kv)
            * beta[t * H + h];
        float o = 0.0f;
        for (uint i = 0; i < NK; ++i) {
            s[i] += kh[i] * v_new;
            o += float(qrow[i]) * s[i];
        }
        o = simd_sum(o);
        if (lane == 0) {
            out[((ulong)t * H + h) * DIM + dv] = bfloat(o);
        }
        if (t < mid_count) {
            device StateT* md = mid + (ulong)t * H * DIM * DIM
                + ((ulong)h * DIM + NK * lane) * DIM + dv;
            for (uint i = 0; i < NK; ++i) {
                md[i * DIM] = StateT(s[i]);
            }
        }
    }
    for (uint i = 0; i < NK; ++i) {
        st[i * DIM] = StateT(s[i]);
    }
}

// One token's operands of the scan for a lane: its NK k and q values and the
// decay and beta gates.
static inline void gdn_scan_load(device const bfloat* qk, device const float* decay,
                                 device const float* beta, uint t, uint H, uint HK, uint hk,
                                 uint h, uint lane0, thread float* kh, thread float* qh,
                                 thread float& g, thread float& b) {
    device const bfloat* qrow = qk + (ulong)t * 2 * HK * DIM + hk * DIM + lane0;
    device const bfloat* krow = qrow + HK * DIM;
    for (uint i = 0; i < DIM / 32; ++i) {
        kh[i] = float(krow[i]);
        qh[i] = float(qrow[i]);
    }
    g = decay[t * H + h];
    b = beta[t * H + h];
}

// The scan with CS value columns per simdgroup (dv .. dv + CS - 1), sharing
// each token's k, q and gate loads across the columns (the single-column
// scan reloads them per column: 128 simdgroups per head read the same
// rows), and with PF the next token's operands loaded a token ahead. Per
// column the arithmetic and its order are the single-column scan's; the
// results differ from it only by the compiler's fast-math contraction of
// the interleaved column updates (the 4-layer golden probes moved by less
// than a bf16 ulp of their logit gap).
template <typename StateT, int CS, bool PF>
static inline void gdn_prefill_regscan_cols_body(device const bfloat* qkv,
                                                 device const bfloat* qk,
                                                 device const float* decay,
                                                 device const float* beta,
                                                 device StateT* state,
                                                 device bfloat* out,
                                                 device StateT* mid,
                                                 uint M,
                                                 uint H,
                                                 uint vpk,
                                                 uint mid_count,
                                                 uint2 tg,
                                                 uint sg,
                                                 uint lane) {
    const uint NK = DIM / 32;
    const uint h = tg.x;
    const uint dv = (tg.y * 4 + sg) * uint(CS);
    const uint HK = H / vpk;
    const uint hk = h / vpk;
    const uint C = (2 * HK + H) * DIM;

    device StateT* st = state + ((ulong)h * DIM + NK * lane) * DIM + dv;
    float s[CS][DIM / 32];
    for (uint c = 0; c < uint(CS); ++c) {
        for (uint i = 0; i < NK; ++i) {
            s[c][i] = st[i * DIM + c];
        }
    }
    float kh[DIM / 32], qh[DIM / 32], g = 0.0f, b = 0.0f, v[CS];
    if (PF && M > 0) {
        gdn_scan_load(qk, decay, beta, 0u, H, HK, hk, h, NK * lane, kh, qh, g, b);
        for (uint c = 0; c < uint(CS); ++c) {
            v[c] = float(qkv[(2 * HK + h) * DIM + dv + c]);
        }
    }
    for (uint t = 0; t < M; ++t) {
        float kn[DIM / 32], qn[DIM / 32], gn = 0.0f, bn = 0.0f, vn[CS];
        if (PF) {
            if (t + 1 < M) {
                gdn_scan_load(qk, decay, beta, t + 1, H, HK, hk, h, NK * lane, kn, qn, gn, bn);
                for (uint c = 0; c < uint(CS); ++c) {
                    vn[c] = float(qkv[(ulong)(t + 1) * C + (2 * HK + h) * DIM + dv + c]);
                }
            }
        } else {
            gdn_scan_load(qk, decay, beta, t, H, HK, hk, h, NK * lane, kh, qh, g, b);
            for (uint c = 0; c < uint(CS); ++c) {
                v[c] = float(qkv[(ulong)t * C + (2 * HK + h) * DIM + dv + c]);
            }
        }
        float kv[CS];
        for (uint c = 0; c < uint(CS); ++c) {
            kv[c] = 0.0f;
        }
        for (uint i = 0; i < NK; ++i) {
            for (uint c = 0; c < uint(CS); ++c) {
                s[c][i] *= g;
                kv[c] += kh[i] * s[c][i];
            }
        }
        float vnew[CS];
        for (uint c = 0; c < uint(CS); ++c) {
            vnew[c] = (v[c] - simd_sum(kv[c])) * b;
        }
        float o[CS];
        for (uint c = 0; c < uint(CS); ++c) {
            o[c] = 0.0f;
        }
        for (uint i = 0; i < NK; ++i) {
            for (uint c = 0; c < uint(CS); ++c) {
                s[c][i] += kh[i] * vnew[c];
                o[c] += qh[i] * s[c][i];
            }
        }
        for (uint c = 0; c < uint(CS); ++c) {
            const float oc = simd_sum(o[c]);
            if (lane == 0) {
                out[((ulong)t * H + h) * DIM + dv + c] = bfloat(oc);
            }
        }
        if (t < mid_count) {
            device StateT* md = mid + (ulong)t * H * DIM * DIM
                + ((ulong)h * DIM + NK * lane) * DIM + dv;
            for (uint c = 0; c < uint(CS); ++c) {
                for (uint i = 0; i < NK; ++i) {
                    md[i * DIM + c] = StateT(s[c][i]);
                }
            }
        }
        if (PF) {
            for (uint i = 0; i < NK; ++i) {
                kh[i] = kn[i];
                qh[i] = qn[i];
            }
            g = gn;
            b = bn;
            for (uint c = 0; c < uint(CS); ++c) {
                v[c] = vn[c];
            }
        }
    }
    for (uint c = 0; c < uint(CS); ++c) {
        for (uint i = 0; i < NK; ++i) {
            st[i * DIM + c] = StateT(s[c][i]);
        }
    }
}

#define GDN_REGSCAN_WRAPPER(NAME, STATE_T)                                    \
kernel void NAME(device const bfloat* qkv   [[buffer(0)]],                    \
                 device const bfloat* qk    [[buffer(1)]],                    \
                 device const float*  decay [[buffer(2)]],                    \
                 device const float*  beta  [[buffer(3)]],                    \
                 device STATE_T*      state [[buffer(4)]],                    \
                 device bfloat*       out   [[buffer(5)]],                    \
                 device STATE_T*      mid   [[buffer(6)]],                    \
                 constant uint&       M     [[buffer(7)]],                    \
                 constant uint&       H     [[buffer(8)]],                    \
                 constant uint&       vpk   [[buffer(9)]],                    \
                 constant uint&       mid_count [[buffer(10)]],               \
                 uint2 tg   [[threadgroup_position_in_grid]],                 \
                 uint  sg   [[simdgroup_index_in_threadgroup]],               \
                 uint  lane [[thread_index_in_simdgroup]]) {                  \
    gdn_prefill_regscan_body(qkv, qk, decay, beta, state, out, mid, M, H, vpk,\
                             mid_count, tg, sg, lane);                        \
}

// The single-column scan, kept for comparison by name (`LILY_GDN_SCAN_KERNEL`).
GDN_REGSCAN_WRAPPER(gdn_prefill_regscan_c1, float)
#undef GDN_REGSCAN_WRAPPER

#define GDN_REGSCAN_VARIANT(NAME, CS, PF)                                      \
kernel void NAME(device const bfloat* qkv   [[buffer(0)]],                    \
                 device const bfloat* qk    [[buffer(1)]],                    \
                 device const float*  decay [[buffer(2)]],                    \
                 device const float*  beta  [[buffer(3)]],                    \
                 device float*        state [[buffer(4)]],                    \
                 device bfloat*       out   [[buffer(5)]],                    \
                 device float*        mid   [[buffer(6)]],                    \
                 constant uint&       M     [[buffer(7)]],                    \
                 constant uint&       H     [[buffer(8)]],                    \
                 constant uint&       vpk   [[buffer(9)]],                    \
                 constant uint&       mid_count [[buffer(10)]],               \
                 uint2 tg   [[threadgroup_position_in_grid]],                 \
                 uint  sg   [[simdgroup_index_in_threadgroup]],               \
                 uint  lane [[thread_index_in_simdgroup]]) {                  \
    gdn_prefill_regscan_cols_body<float, CS, PF>(qkv, qk, decay, beta, state, \
                                                 out, mid, M, H, vpk, mid_count,\
                                                 tg, sg, lane);               \
}
// The shipped scan: four value columns per simdgroup. Measured per dispatch
// on the profile transport at the chunk shape (4096 tokens, 48 heads), two
// rotated runs: one column 7.8 to 8.4 ms, two 5.7 to 6.7, four 5.2 to 6.6,
// eight 7.5 to 9.2, sixteen 23 to 25 (registers); loading the next token's
// operands a token ahead was slower at every width (the recurrence's own
// latency, not the loads', is the chain).
GDN_REGSCAN_VARIANT(gdn_prefill_regscan, 4, false)
GDN_REGSCAN_VARIANT(gdn_prefill_regscan_c2, 2, false)
#undef GDN_REGSCAN_VARIANT

// Causal depthwise conv1d + SiLU; window stores KD-1 inputs oldest first.
kernel void conv1d_step_bf16(device bfloat*       window [[buffer(0)]],  // [C, KD-1]
                             device const bfloat* x      [[buffer(1)]],  // [C]
                             device const bfloat* w      [[buffer(2)]],  // [KD, C]
                             device bfloat*       out    [[buffer(3)]],  // [C]
                             constant uint&       C      [[buffer(4)]],
                             constant uint&       KD     [[buffer(5)]],
                             uint c [[thread_position_in_grid]]) {
    uint taps = KD - 1;
    float acc = 0.0f;
    for (uint t = 0; t < taps; ++t) {
        acc += float(window[c * taps + t]) * float(w[t * C + c]);
    }
    float xc = float(x[c]);
    acc += xc * float(w[taps * C + c]);
    out[c] = bfloat(acc / (1.0f + exp(-acc)));
    for (uint t = 0; t + 1 < taps; ++t) {
        window[c * taps + t] = window[c * taps + t + 1];
    }
    window[c * taps + taps - 1] = bfloat(xc);
}

// Rewinds a conv window: `win_out` becomes the window after only the first
// `n` rows of `x` followed `win_in` (the last S inputs of win_in ++ x[0..n]).
// Shared by the GDN conv (S = KD-1) and the dilated PLE conv (S = (KD-1)*DIL).
kernel void conv_window_rollback_bf16(device const bfloat* win_in  [[buffer(0)]],  // [C, S]
                                      device const bfloat* x       [[buffer(1)]],  // [M, C]
                                      device bfloat*       win_out [[buffer(2)]],  // [C, S]
                                      constant uint&       C       [[buffer(3)]],
                                      constant uint&       S       [[buffer(4)]],
                                      constant uint&       n       [[buffer(5)]],
                                      uint c [[thread_position_in_grid]]) {
    for (uint s = 0; s < S; ++s) {
        const uint i = n + s;  // index into win_in ++ x[0..n]
        win_out[c * S + s] = i < S ? win_in[c * S + i] : x[(ulong)(i - S) * C + c];
    }
}

// Tiled conv1d prefill uses separate input/output windows to avoid races.
#define CONV_TILE 64  // must match CONV1D_PREFILL_TILE in kernels/gdn.rs

static inline bfloat official_gdn_silu(float acc);

template<bool CAPTURE, bool ROUND = false>
static inline void conv1d_prefill_bf16_body(
        device const bfloat* win_in,
        device bfloat*       win_out,
        device const bfloat* x,
        device const bfloat* w,
        device bfloat*       out,
        device bfloat*       snapshot,
        uint C,
        uint KD,
        uint M,
        uint capture_after,
        uint2 gid) {
    uint c = gid.x;
    uint m0 = gid.y * CONV_TILE;
    uint m1 = min(m0 + CONV_TILE, M);
    uint taps = KD - 1;
    // Prime the register window with inputs preceding this tile.
    float win[8];  // supports KD <= 9; Qwen3.5 uses KD = 4
    for (uint t = 0; t < taps; ++t) {
        uint i = m0 + t;
        win[t] = i >= taps ? float(x[(ulong)(i - taps) * C + c])
                           : float(win_in[c * taps + i]);
    }
    for (uint m = m0; m < m1; ++m) {
        float acc = 0.0f;
        for (uint t = 0; t < taps; ++t) {
            acc += win[t] * float(w[t * C + c]);
        }
        float xc = float(x[(ulong)m * C + c]);
        acc += xc * float(w[taps * C + c]);
        out[(ulong)m * C + c] = ROUND ? official_gdn_silu(acc)
                                      : bfloat(acc / (1.0f + exp(-acc)));
        for (uint t = 0; t + 1 < taps; ++t) {
            win[t] = win[t + 1];
        }
        win[taps - 1] = xc;
    }
    if (CAPTURE && m1 == capture_after) {
        for (uint t = 0; t < taps; ++t) {
            snapshot[c * taps + t] = bfloat(win[t]);
        }
    }
    // The final tile writes the post-chunk window.
    if (m1 == M) {
        for (uint t = 0; t < taps; ++t) {
            win_out[c * taps + t] = bfloat(win[t]);
        }
    }
}

kernel void conv1d_prefill_bf16(device const bfloat* win_in  [[buffer(0)]],  // [C, KD-1]
                                device bfloat*       win_out [[buffer(1)]],  // [C, KD-1]
                                device const bfloat* x       [[buffer(2)]],  // [M, C]
                                device const bfloat* w       [[buffer(3)]],  // [KD, C]
                                device bfloat*       out     [[buffer(4)]],  // [M, C]
                                constant uint&       C       [[buffer(5)]],
                                constant uint&       KD      [[buffer(6)]],
                                constant uint&       M       [[buffer(7)]],
                                uint2 gid [[thread_position_in_grid]]) {
    conv1d_prefill_bf16_body<false>(
        win_in, win_out, x, w, out, nullptr, C, KD, M, 0, gid);
}

kernel void stark_conv1d_prefill_bf16_capture(
        device const bfloat* win_in       [[buffer(0)]],
        device bfloat*       win_out      [[buffer(1)]],
        device const bfloat* x            [[buffer(2)]],
        device const bfloat* w            [[buffer(3)]],
        device bfloat*       out          [[buffer(4)]],
        device bfloat*       snapshot     [[buffer(5)]],
        constant uint&       C            [[buffer(6)]],
        constant uint&       KD           [[buffer(7)]],
        constant uint&       M            [[buffer(8)]],
        constant uint&       capture_after[[buffer(9)]],
        constant uint&       round_conv   [[buffer(10)]],
        uint2 gid [[thread_position_in_grid]]) {
    if (round_conv) {
        conv1d_prefill_bf16_body<true, true>(
            win_in, win_out, x, w, out, snapshot, C, KD, M, capture_after, gid);
    } else {
        conv1d_prefill_bf16_body<true>(
            win_in, win_out, x, w, out, snapshot, C, KD, M, capture_after, gid);
    }
}

// Gated RMSNorm, one threadgroup per row.
#define TG 256

kernel void gated_rmsnorm_bf16(device const bfloat* x    [[buffer(0)]],  // [rows, D]
                               device const bfloat* gate [[buffer(1)]],  // [rows, D]
                               device const float*  w    [[buffer(2)]],  // [D]
                               device bfloat*       out  [[buffer(3)]],  // [rows, D]
                               constant uint&       D    [[buffer(4)]],
                               constant float&      eps  [[buffer(5)]],
                               constant uint&       gate_act [[buffer(6)]],
                               uint row  [[threadgroup_position_in_grid]],
                               uint tid  [[thread_index_in_threadgroup]],
                               uint sg   [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[TG / 32];
    threadgroup float inv_rms;

    float acc = 0.0f;
    for (uint i = tid; i < D; i += TG) {
        float v = float(x[row * D + i]);
        acc += v * v;
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        partial[sg] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float total = 0.0f;
        for (uint i = 0; i < TG / 32; ++i) {
            total += partial[i];
        }
        inv_rms = rsqrt(total / float(D) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < D; i += TG) {
        float g = float(gate[row * D + i]);
        float s = gate_activation(g, gate_act);
        out[row * D + i] = bfloat(w[i] * float(x[row * D + i]) * inv_rms * s);
    }
}

// ---------------------------------------------------------------------------
// Chunked prefill scan on the tensor ops (Metal 4). The recurrence over a
// chunk of GDN_CHUNK tokens is written in its WY form: with the local
// cumulative log-decay G_i, beta_i and the unit-norm keys,
//
//     A[i][j] = beta_i (k_i . k_j) exp(G_i - G_j)      (j < i)
//     T       = (I + A)^-1
//     W       = T diag(beta exp(G)) K          U = T diag(beta) V
//     u~      = U - W S_0                                  (pseudo values)
//     o_t     = exp(G_t) q_t S_0 + sum_{i<=t} (q_t . k_i) exp(G_t - G_i) u~_i
//     S_C     = exp(G_C) S_0 + sum_i exp(G_C - G_i) k_i u~_i^T
//
// The WY pass (`gdn_chunk_wy3`, or `gdn_chunk_wy` for more than three
// value heads per key head) does the part that needs no state, for every
// chunk at once: A, T by forward substitution, W, U and the decayed causal
// Q K^T product P. M is a multiple of GDN_CHUNK: the products over a
// chunk's tokens take that dimension as a dynamic extent, and an extent
// short of the chunk read rows past it (the tensor ops pad the reduction
// dimension, not the tile edges), which in the unit tests' exactly-sized
// buffers picked up other allocations' words and, under concurrent tests,
// NaNs; the dispatch hands a ragged tail to the token-serial scan instead. `gdn_chunk_scan` walks the chunks of one head in order
// for a block of GDN_CHUNK_NB state columns, carrying the fp32 state in a
// cooperative tensor and reading it through a bf16 copy. The results
// differ from the token-serial scan by the bf16 rounding of the state and
// pseudo-value reads and by the accumulation order of the tensor products.
//
// Measured at the chunk shape (4 096 tokens, 48 value heads over 16 key
// heads) on the profile transport: the two passes 0.86 + 1.75 ms against
// the serial scan's 4.7. The scan pass is bound by streaming each chunk's
// W, K, Q and P rows into the cores, not by the products: with every
// threadgroup reading one head's (cache-resident) rows it took 0.49 ms,
// the same as with no products at all. Wider column blocks (32, 64, 128
// with the state copy in device memory) read fewer bytes but ran with too
// few threadgroups to cover the dependent-product latency (2.2, 2.8 and
// 3.2 ms); narrower ones (8) doubled the bytes (3.8 ms); touching the
// next chunk's lines ahead did not help (2.2 to 2.5 ms), nor did
// pre-transposed keys for the state update or eight simdgroups.
#if __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

#define GDN_CHUNK 64        // tokens per chunk
#define GDN_CHUNK_SG 4      // simdgroups per `gdn_chunk_scan` threadgroup
#define GDN_CHUNK_NB 16     // state columns per `gdn_chunk_scan` threadgroup

static inline float gdn_log_decay(float a, float a_log, float dt_bias) {
    const float x = a + dt_bias;
    const float softplus = x > 20.0f ? x : log(1.0f + exp(x));
    return -exp(a_log) * softplus;
}

// The WY pass with one threadgroup per (chunk, key head), the value heads
// of the key head in turn, one column of T per lane in registers.
static inline void gdn_chunk_wy_body(device bfloat* qkv,
                                     device bfloat* qk,
                                     device const bfloat* a,
                                     device const bfloat* b,
                                     device const float* a_log,
                                     device const bfloat* dt_bias,
                                     device bfloat* w_out,
                                     device bfloat* u_out,
                                     device bfloat* p_out,
                                     device float* g_out,
                                     uint M,
                                     uint H,
                                     uint vpk,
                                     threadgroup float* A,   // [C, C]: A, then T_w | T_u as bf16
                                     threadgroup float* G,   // [C]
                                     threadgroup float* Bt,  // [C]
                                     threadgroup float* g_total,
                                     uint2 tg,
                                     uint tid,
                                     uint sg,
                                     uint lane) {
    using namespace mpp::tensor_ops;
    constexpr int C = GDN_CHUNK;
    constexpr int SG = 4;

    const uint t0 = tg.x * uint(C);
    if (t0 >= M) {
        return;
    }
    const uint n = min(uint(C), M - t0);
    const uint hk = tg.y;
    const uint HK = H / vpk;
    const uint CW = (2 * HK + H) * uint(DIM);

    const array<int, 2> qk_strides{1, int(2 * HK * uint(DIM))};
    auto tK = tensor(qk + (ulong)t0 * 2 * HK * DIM + (HK + hk) * DIM,
                     dextents<int32_t, 2>(DIM, int(n)), qk_strides);
    auto tQ = tensor(qk + (ulong)t0 * 2 * HK * DIM + hk * DIM,
                     dextents<int32_t, 2>(DIM, int(n)), qk_strides);
    using KT = decltype(tK);

    // Products of chunk rows: [n x DIM] . [n x DIM]^T.
    constexpr auto kk_desc = matmul2d_descriptor(
        C, C, DIM, false, /*transpose_right=*/true, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<kk_desc, metal::execution_simdgroups<SG>> kk_op;
    // T_w . K and T_u . V: [C x C] . [n x DIM] over the chunk's tokens.
    constexpr auto tw_desc = matmul2d_descriptor(
        C, DIM, static_cast<int>(metal::dynamic_extent), false, false, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<tw_desc, metal::execution_simdgroups<SG>> tw_op;

    threadgroup bfloat* Tw = (threadgroup bfloat*)A;
    threadgroup bfloat* Tu = Tw + C * C;
    auto tTw = tensor(Tw, dextents<int32_t, 2>(C, C));
    auto tTu = tensor(Tu, dextents<int32_t, 2>(C, C));
    using TT = decltype(tTw);
    const array<int, 2> wu_strides{1, int(H * uint(DIM))};

    for (uint v = 0; v < vpk; ++v) {
        const uint h = hk * vpk + v;

        // Local cumulative log-decay and beta; tokens past the chunk's end
        // carry no decay and no write.
        {
            float lg = 0.0f;
            float bt = 0.0f;
            if (tid < n) {
                const ulong r = (ulong)(t0 + tid) * H + h;
                lg = gdn_log_decay(float(a[r]), a_log[h], float(dt_bias[h]));
                bt = 1.0f / (1.0f + exp(-float(b[r])));
            }
            const float pre = simd_prefix_inclusive_sum(lg);
            if (sg == 0 && lane == 31) {
                *g_total = pre;
            }
            if (tid < uint(C)) {
                Bt[tid] = bt;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < uint(C)) {
                G[tid] = pre + (sg == 1 ? *g_total : 0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // A from K K^T (recomputed per value head, cheaper than holding it).
        {
            auto kk = kk_op.template get_destination_cooperative_tensor<KT, KT, float>();
            kk_op.run(tK, tK, kk);
            for (uint16_t i = 0; i < kk.get_capacity(); ++i) {
                if (kk.is_valid_element(i)) {
                    const auto ix = kk.get_multidimensional_index(i);
                    const uint j = uint(ix[0]);
                    const uint r = uint(ix[1]);
                    A[r * C + j] = (j < r && r < n) ? Bt[r] * kk[i] * exp(G[r] - G[j]) : 0.0f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // T = (I + A)^-1 by forward substitution, one column per lane, the
        // column in registers, four accumulation chains.
        float t[C];
        if (tid < uint(C)) {
            const uint c = tid;
#pragma clang loop unroll(full)
            for (int i = 0; i < C; ++i) {
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma clang loop unroll(full)
                for (int j = 0; j + 3 < i; j += 4) {
                    s0 = fma(A[i * C + j], t[j], s0);
                    s1 = fma(A[i * C + j + 1], t[j + 1], s1);
                    s2 = fma(A[i * C + j + 2], t[j + 2], s2);
                    s3 = fma(A[i * C + j + 3], t[j + 3], s3);
                }
#pragma clang loop unroll(full)
                for (int j = i & ~3; j < i; ++j) {
                    s0 = fma(A[i * C + j], t[j], s0);
                }
                const float s = (s0 + s1) + (s2 + s3);
                t[i] = uint(i) == c ? 1.0f : (uint(i) < c ? 0.0f : -s);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < uint(C)) {
            const uint c = tid;
            const float bw = Bt[c] * exp(G[c]);
            const float bu = Bt[c];
#pragma clang loop unroll(full)
            for (int i = 0; i < C; ++i) {
                Tw[i * C + c] = bfloat(t[i] * bw);
                Tu[i * C + c] = bfloat(t[i] * bu);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // W = T_w K and U = T_u V, rows of this chunk, stored as bf16 tiles
        // (the accumulation stays fp32; a bf16 destination rounds once).
        {
            auto acc = tw_op.template get_destination_cooperative_tensor<TT, KT, bfloat>();
            tw_op.run(tTw, tK, acc);
            auto tWo = tensor(w_out + ((ulong)t0 * H + h) * DIM, dextents<int32_t, 2>(DIM, int(n)),
                              wu_strides);
            acc.store(tWo);
        }
        {
            const array<int, 2> v_strides{1, int(CW)};
            auto tV = tensor(qkv + (ulong)t0 * CW + (2 * HK + h) * DIM,
                             dextents<int32_t, 2>(DIM, int(n)), v_strides);
            using VT = decltype(tV);
            auto acc = tw_op.template get_destination_cooperative_tensor<TT, VT, bfloat>();
            tw_op.run(tTu, tV, acc);
            auto tUo = tensor(u_out + ((ulong)t0 * H + h) * DIM, dextents<int32_t, 2>(DIM, int(n)),
                              wu_strides);
            acc.store(tUo);
        }

        // P = causal Q K^T with the decay between the two tokens, through a
        // staged tile (over T_w, which the products above are done with),
        // written out as whole rows.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup bfloat* Pt = Tw;
        {
            auto qkp = kk_op.template get_destination_cooperative_tensor<KT, KT, float>();
            kk_op.run(tQ, tK, qkp);
            for (uint16_t i = 0; i < qkp.get_capacity(); ++i) {
                if (qkp.is_valid_element(i)) {
                    const auto ix = qkp.get_multidimensional_index(i);
                    const uint j = uint(ix[0]);
                    const uint r = uint(ix[1]);
                    if (r < n) {
                        Pt[r * C + j] = bfloat(j <= r ? qkp[i] * exp(G[r] - G[j]) : 0.0f);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const threadgroup uint4* src = (const threadgroup uint4*)Pt;
            for (uint i = tid; i < uint(C) * (C / 8); i += 32u * SG) {
                const uint r = i / (C / 8);
                if (r < n) {
                    ((device uint4*)(p_out + ((ulong)(t0 + r) * H + h) * C))[i - r * (C / 8)] = src[i];
                }
            }
        }
        if (tid < n) {
            g_out[(ulong)(t0 + tid) * H + h] = G[tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void gdn_chunk_wy(device bfloat*       qkv     [[buffer(0)]],  // [M, (2*HK+H)*DIM]
                         device bfloat*       qk      [[buffer(1)]],  // [M, 2*HK*DIM] normalized
                         device const bfloat* a       [[buffer(2)]],  // [M, H]
                         device const bfloat* b       [[buffer(3)]],  // [M, H]
                         device const float*  a_log   [[buffer(4)]],  // [H]
                         device const bfloat* dt_bias [[buffer(5)]],  // [H]
                         device bfloat*       w_out   [[buffer(6)]],  // [M, H, DIM]
                         device bfloat*       u_out   [[buffer(7)]],  // [M, H, DIM]
                         device bfloat*       p_out   [[buffer(8)]],  // [M, H, GDN_CHUNK]
                         device float*        g_out   [[buffer(9)]],  // [M, H] local cumsum
                         constant uint&       M       [[buffer(10)]],
                         constant uint&       H       [[buffer(11)]],
                         constant uint&       vpk     [[buffer(12)]],
                         uint2 tg   [[threadgroup_position_in_grid]],
                         uint  tid  [[thread_index_in_threadgroup]],
                         uint  sg   [[simdgroup_index_in_threadgroup]],
                         uint  lane [[thread_index_in_simdgroup]]) {
    threadgroup float A[GDN_CHUNK * GDN_CHUNK];
    threadgroup float G[GDN_CHUNK], Bt[GDN_CHUNK];
    threadgroup float g_total;
    gdn_chunk_wy_body(qkv, qk, a, b, a_log, dt_bias, w_out, u_out, p_out, g_out, M, H, vpk, A,
                      G, Bt, &g_total, tg, tid, sg, lane);
}

// The WY pass with the three value heads of a key head solved at once:
// 256 threads, thread (v, c) owns column c of head v's T. The three A
// matrices are held as fp16 (|A| <= 1) so they fit beside the tiles; the
// K K^T and Q K^T products are computed once. Measured 0.86 ms against
// 1.13 for the per-head pass at the chunk shape.
static inline void gdn_chunk_wy3_body(device bfloat* qkv,
                                      device bfloat* qk,
                                      device const bfloat* a,
                                      device const bfloat* b,
                                      device const float* a_log,
                                      device const bfloat* dt_bias,
                                      device bfloat* w_out,
                                      device bfloat* u_out,
                                      device bfloat* p_out,
                                      device float* g_out,
                                      uint M,
                                      uint H,
                                      uint vpk,
                                      threadgroup half* A3,    // [3][C][C]: A; then T_w | T_u | P tile
                                      threadgroup float* G,    // [3][C]
                                      threadgroup float* Bt,   // [3][C]
                                      threadgroup float* g_total,  // [3]
                                      uint2 tg,
                                      uint tid,
                                      uint sg,
                                      uint lane) {
    using namespace mpp::tensor_ops;
    constexpr int C = GDN_CHUNK;
    constexpr int SG = 8;
    constexpr uint THREADS = 32u * SG;

    const uint t0 = tg.x * uint(C);
    if (t0 >= M) {
        return;
    }
    const uint n = min(uint(C), M - t0);
    const uint hk = tg.y;
    const uint HK = H / vpk;
    const uint CW = (2 * HK + H) * uint(DIM);
    const uint v = tid / uint(C);   // value head of this thread (3 = idle)
    const uint c = tid % uint(C);

    const array<int, 2> qk_strides{1, int(2 * HK * uint(DIM))};
    auto tK = tensor(qk + (ulong)t0 * 2 * HK * DIM + (HK + hk) * DIM,
                     dextents<int32_t, 2>(DIM, int(n)), qk_strides);
    auto tQ = tensor(qk + (ulong)t0 * 2 * HK * DIM + hk * DIM,
                     dextents<int32_t, 2>(DIM, int(n)), qk_strides);
    using KT = decltype(tK);

    constexpr auto kk_desc = matmul2d_descriptor(
        C, C, DIM, false, /*transpose_right=*/true, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<kk_desc, metal::execution_simdgroups<SG>> kk_op;
    constexpr auto tw_desc = matmul2d_descriptor(
        C, DIM, static_cast<int>(metal::dynamic_extent), false, false, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<tw_desc, metal::execution_simdgroups<SG>> tw_op;

    threadgroup bfloat* Tw = (threadgroup bfloat*)A3;
    threadgroup bfloat* Tu = Tw + C * C;
    threadgroup bfloat* Pt = Tu + C * C;
    auto tTw = tensor(Tw, dextents<int32_t, 2>(C, C));
    auto tTu = tensor(Tu, dextents<int32_t, 2>(C, C));
    using TT = decltype(tTw);

    // Gates: thread (v, i) for i < n; the prefix sum runs per head over its
    // two simdgroups.
    {
        float lg = 0.0f;
        float bt = 0.0f;
        if (v < vpk && c < n) {
            const ulong r = (ulong)(t0 + c) * H + hk * vpk + v;
            lg = gdn_log_decay(float(a[r]), a_log[hk * vpk + v], float(dt_bias[hk * vpk + v]));
            bt = 1.0f / (1.0f + exp(-float(b[r])));
        }
        const float pre = simd_prefix_inclusive_sum(lg);
        if ((sg & 1u) == 0u && lane == 31 && v < 3) {
            g_total[v] = pre;
        }
        if (v < 3) {
            Bt[v * C + c] = bt;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (v < 3) {
            G[v * C + c] = pre + ((sg & 1u) ? g_total[v] : 0.0f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto kk = kk_op.template get_destination_cooperative_tensor<KT, KT, float>();
    kk_op.run(tK, tK, kk);
    for (uint16_t i = 0; i < kk.get_capacity(); ++i) {
        if (kk.is_valid_element(i)) {
            const auto ix = kk.get_multidimensional_index(i);
            const uint j = uint(ix[0]);
            const uint r = uint(ix[1]);
            for (uint vv = 0; vv < 3; ++vv) {
                A3[(vv * C + r) * C + j] = half(
                    (j < r && r < n) ? Bt[vv * C + r] * kk[i] * exp(G[vv * C + r] - G[vv * C + j]) : 0.0f);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float t[C];
    if (v < 3) {
        const threadgroup half* Av = A3 + v * C * C;
#pragma clang loop unroll(full)
        for (int i = 0; i < C; ++i) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma clang loop unroll(full)
            for (int j = 0; j + 3 < i; j += 4) {
                s0 = fma(float(Av[i * C + j]), t[j], s0);
                s1 = fma(float(Av[i * C + j + 1]), t[j + 1], s1);
                s2 = fma(float(Av[i * C + j + 2]), t[j + 2], s2);
                s3 = fma(float(Av[i * C + j + 3]), t[j + 3], s3);
            }
#pragma clang loop unroll(full)
            for (int j = i & ~3; j < i; ++j) {
                s0 = fma(float(Av[i * C + j]), t[j], s0);
            }
            const float sum = (s0 + s1) + (s2 + s3);
            t[i] = uint(i) == c ? 1.0f : (uint(i) < c ? 0.0f : -sum);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto qkp = kk_op.template get_destination_cooperative_tensor<KT, KT, float>();
    kk_op.run(tQ, tK, qkp);

    const array<int, 2> wu_strides{1, int(H * uint(DIM))};
    for (uint vv = 0; vv < vpk; ++vv) {
        const uint h = hk * vpk + vv;
        if (v == vv) {
            const float bw = Bt[v * C + c] * exp(G[v * C + c]);
            const float bu = Bt[v * C + c];
#pragma clang loop unroll(full)
            for (int i = 0; i < C; ++i) {
                Tw[i * C + c] = bfloat(t[i] * bw);
                Tu[i * C + c] = bfloat(t[i] * bu);
            }
        }
        for (uint16_t i = 0; i < qkp.get_capacity(); ++i) {
            if (qkp.is_valid_element(i)) {
                const auto ix = qkp.get_multidimensional_index(i);
                const uint j = uint(ix[0]);
                const uint r = uint(ix[1]);
                if (r < n) {
                    Pt[r * C + j] = bfloat(j <= r ? qkp[i] * exp(G[vv * C + r] - G[vv * C + j]) : 0.0f);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            auto acc = tw_op.template get_destination_cooperative_tensor<TT, KT, bfloat>();
            tw_op.run(tTw, tK, acc);
            auto tWo = tensor(w_out + ((ulong)t0 * H + h) * DIM, dextents<int32_t, 2>(DIM, int(n)),
                              wu_strides);
            acc.store(tWo);
        }
        {
            const array<int, 2> v_strides{1, int(CW)};
            auto tV = tensor(qkv + (ulong)t0 * CW + (2 * HK + h) * DIM,
                             dextents<int32_t, 2>(DIM, int(n)), v_strides);
            using VT = decltype(tV);
            auto acc = tw_op.template get_destination_cooperative_tensor<TT, VT, bfloat>();
            tw_op.run(tTu, tV, acc);
            auto tUo = tensor(u_out + ((ulong)t0 * H + h) * DIM, dextents<int32_t, 2>(DIM, int(n)),
                              wu_strides);
            acc.store(tUo);
        }
        {
            const threadgroup uint4* src = (const threadgroup uint4*)Pt;
            for (uint i = tid; i < uint(C) * (C / 8); i += THREADS) {
                const uint r = i / (C / 8);
                if (r < n) {
                    ((device uint4*)(p_out + ((ulong)(t0 + r) * H + h) * C))[i - r * (C / 8)] = src[i];
                }
            }
        }
        if (tid < n) {
            g_out[(ulong)(t0 + tid) * H + h] = G[vv * C + tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void gdn_chunk_wy3(device bfloat*       qkv     [[buffer(0)]],                            \
                 device bfloat*       qk      [[buffer(1)]],                            \
                 device const bfloat* a       [[buffer(2)]],                            \
                 device const bfloat* b       [[buffer(3)]],                            \
                 device const float*  a_log   [[buffer(4)]],                            \
                 device const bfloat* dt_bias [[buffer(5)]],                            \
                 device bfloat*       w_out   [[buffer(6)]],                            \
                 device bfloat*       u_out   [[buffer(7)]],                            \
                 device bfloat*       p_out   [[buffer(8)]],                            \
                 device float*        g_out   [[buffer(9)]],                            \
                 constant uint&       M       [[buffer(10)]],                           \
                 constant uint&       H       [[buffer(11)]],                           \
                 constant uint&       vpk     [[buffer(12)]],                           \
                 uint2 tg   [[threadgroup_position_in_grid]],                           \
                 uint  tid  [[thread_index_in_threadgroup]],                            \
                 uint  sg   [[simdgroup_index_in_threadgroup]],                         \
                 uint  lane [[thread_index_in_simdgroup]]) {                            \
    threadgroup half A3[3 * GDN_CHUNK * GDN_CHUNK];                                     \
    threadgroup float G[3 * GDN_CHUNK], Bt[3 * GDN_CHUNK];                              \
    threadgroup float g_total[3];                                                       \
    gdn_chunk_wy3_body(qkv, qk, a, b, a_log, dt_bias, w_out, u_out, p_out,             \
                       g_out, M, H, vpk, A3, G, Bt, g_total, tg, tid, sg, lane);        \
}


// One threadgroup per (block of NB state columns, value head), the chunks
// in order. The fp32 state block lives in the accumulator of the state
// update; its bf16 copy `Sb` feeds the two reads of it. The three products
// with a chunk's rows on the left share one descriptor (dynamic K,
// accumulate), so the output's two terms land in one accumulator with the
// exp(G_t) row scale applied between them.
template <int NB, int SG, typename ST, bool CAPTURE>
static inline void gdn_chunk_scan_body(device bfloat* qk,
                                       device bfloat* w,
                                       device bfloat* u,
                                       device bfloat* p,
                                       device const float* g,
                                       device float* state,
                                       device bfloat* out,
                                       uint M,
                                       uint H,
                                       uint vpk,
                                       threadgroup ST* Sb,   // [DIM, NB]
                                       threadgroup ST* Ut,   // [C, NB]
                                       threadgroup ST* Ut2,  // [C, NB]
                                       uint2 tg,
                                       device float* snapshot,
                                       uint capture_after) {
    using namespace mpp::tensor_ops;
    constexpr int C = GDN_CHUNK;

    const uint cb = tg.x;
    const uint h = tg.y;
    const uint HK = H / vpk;
    const uint hk = h / vpk;
    const uint col0 = cb * uint(NB);

    auto tSb = tensor(Sb, dextents<int32_t, 2>(NB, DIM));
    auto tUt = tensor(Ut, dextents<int32_t, 2>(NB, C));
    auto tUt2 = tensor(Ut2, dextents<int32_t, 2>(NB, C));
    const array<int, 2> qk_strides{1, int(2 * HK * uint(DIM))};
    const array<int, 2> wu_strides{1, int(H * uint(DIM))};
    const array<int, 2> p_strides{1, int(H * uint(C))};

    // [n x K] . [K x NB] accumulated: W S, Q S and P u~.
    constexpr auto row_desc = matmul2d_descriptor(
        C, NB, static_cast<int>(metal::dynamic_extent), false, false, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<row_desc, metal::execution_simdgroups<SG>> row_op;
    // [n x DIM]^T . [n x NB] accumulated onto the state block.
    constexpr auto ks_desc = matmul2d_descriptor(
        DIM, NB, static_cast<int>(metal::dynamic_extent), /*transpose_left=*/true,
        false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<ks_desc, metal::execution_simdgroups<SG>> ks_op;

    auto tK0 = tensor(qk + (HK + hk) * DIM, dextents<int32_t, 2>(DIM, int(min(uint(C), M))),
                      qk_strides);
    using RT = decltype(tK0);   // any chunk-row operand
    using SBT = decltype(tSb);  // any threadgroup operand
    auto S = ks_op.template get_destination_cooperative_tensor<RT, SBT, float>();
    device float* st = state + ((ulong)h * DIM) * DIM + col0;
    for (uint16_t i = 0; i < S.get_capacity(); ++i) {
        if (S.is_valid_element(i)) {
            const auto ix = S.get_multidimensional_index(i);
            const float sv = st[(ulong)uint(ix[1]) * DIM + uint(ix[0])];
            S[i] = sv;
            Sb[uint(ix[1]) * NB + uint(ix[0])] = ST(sv);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint t0 = 0; t0 < M; t0 += uint(C)) {
        const uint n = min(uint(C), M - t0);
        device const float* gc = g + (ulong)t0 * H + h;
        const float gC = gc[(ulong)(n - 1) * H];
        auto tW = tensor(w + ((ulong)t0 * H + h) * DIM, dextents<int32_t, 2>(DIM, int(n)),
                         wu_strides);
        auto tK = tensor(qk + (ulong)t0 * 2 * HK * DIM + (HK + hk) * DIM,
                         dextents<int32_t, 2>(DIM, int(n)), qk_strides);
        auto tQ = tensor(qk + (ulong)t0 * 2 * HK * DIM + hk * DIM,
                         dextents<int32_t, 2>(DIM, int(n)), qk_strides);
        auto tP = tensor(p + ((ulong)t0 * H + h) * C, dextents<int32_t, 2>(C, int(n)),
                         p_strides);

        // u~ = U - W S_0, plain and decayed to the chunk's end.
        auto acc = row_op.template get_destination_cooperative_tensor<RT, SBT, float>();
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                acc[i] = 0.0f;
            }
        }
        row_op.run(tW, tSb, acc);
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                const auto ix = acc.get_multidimensional_index(i);
                const uint col = uint(ix[0]);
                const uint r = uint(ix[1]);
                if (r < n) {
                    const float uv = float(u[((ulong)(t0 + r) * H + h) * DIM + col0 + col]) - acc[i];
                    Ut[r * NB + col] = ST(uv);
                    Ut2[r * NB + col] = ST(uv * exp(gC - gc[(ulong)r * H]));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // S = exp(G_C) S_0 + K^T u~'.
        {
            const float gamma = exp(gC);
            for (uint16_t i = 0; i < S.get_capacity(); ++i) {
                if (S.is_valid_element(i)) {
                    S[i] *= gamma;
                }
            }
            ks_op.run(tK, tUt2, S);
        }

        // o = exp(G_t) q_t S_0 + P u~.
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                acc[i] = 0.0f;
            }
        }
        row_op.run(tQ, tSb, acc);
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                const uint r = uint(acc.get_multidimensional_index(i)[1]);
                acc[i] *= r < n ? exp(gc[(ulong)r * H]) : 0.0f;
            }
        }
        row_op.run(tP, tUt, acc);
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                const auto ix = acc.get_multidimensional_index(i);
                const uint col = uint(ix[0]);
                const uint r = uint(ix[1]);
                if (r < n) {
                    out[((ulong)(t0 + r) * H + h) * DIM + col0 + col] = bfloat(acc[i]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // The next chunk reads the updated state.
        for (uint16_t i = 0; i < S.get_capacity(); ++i) {
            if (S.is_valid_element(i)) {
                const auto ix = S.get_multidimensional_index(i);
                Sb[uint(ix[1]) * NB + uint(ix[0])] = ST(S[i]);
                if (CAPTURE && t0 + n == capture_after) {
                    // Store the F32 state another scan would load at this
                    // boundary, before the BF16 staging used for its dot.
                    snapshot[((ulong)h * DIM + uint(ix[1])) * DIM + col0 + uint(ix[0])] = S[i];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint16_t i = 0; i < S.get_capacity(); ++i) {
        if (S.is_valid_element(i)) {
            const auto ix = S.get_multidimensional_index(i);
            st[(ulong)uint(ix[1]) * DIM + uint(ix[0])] = S[i];
        }
    }
}

#define GDN_CHUNK_SCAN_KERNEL(NAME, ST)                                        \
kernel void NAME(device bfloat*       qk    [[buffer(0)]],  /* [M, 2*HK*DIM] */     \
                 device bfloat*       w     [[buffer(1)]],  /* [M, H, DIM] */       \
                 device bfloat*       u     [[buffer(2)]],  /* [M, H, DIM] */       \
                 device bfloat*       p     [[buffer(3)]],  /* [M, H, GDN_CHUNK] */ \
                 device const float*  g     [[buffer(4)]],  /* [M, H] */            \
                 device float*        state [[buffer(5)]],  /* [H, DIM, DIM] */     \
                 device bfloat*       out   [[buffer(6)]],  /* [M, H, DIM] */       \
                 constant uint&       M     [[buffer(7)]],                          \
                 constant uint&       H     [[buffer(8)]],                          \
                 constant uint&       vpk   [[buffer(9)]],                          \
                 uint2 tg [[threadgroup_position_in_grid]]) {                       \
    threadgroup ST Sb[DIM * GDN_CHUNK_NB];                                         \
    threadgroup ST Ut[GDN_CHUNK * GDN_CHUNK_NB];                                   \
    threadgroup ST Ut2[GDN_CHUNK * GDN_CHUNK_NB];                                  \
    gdn_chunk_scan_body<GDN_CHUNK_NB, GDN_CHUNK_SG, ST, false>(qk, w, u, p, g, state, out, M, H, \
                                                               vpk, Sb, Ut, Ut2, tg, nullptr, 0); \
}
// The state and pseudo-value copies are bf16: fp16 copies measured the
// same speed with the state's error against the CPU reference 0.0011
// instead of 0.0013 (scale 0.27) and the same acceptance on real text,
// and would cap the state's range at 65 504.
GDN_CHUNK_SCAN_KERNEL(gdn_chunk_scan, bfloat)
#undef GDN_CHUNK_SCAN_KERNEL

kernel void stark_gdn_chunk_scan_capture(
        device bfloat* qk           [[buffer(0)]],
        device bfloat* w            [[buffer(1)]],
        device bfloat* u            [[buffer(2)]],
        device bfloat* p            [[buffer(3)]],
        device const float* g       [[buffer(4)]],
        device float* state         [[buffer(5)]],
        device bfloat* out          [[buffer(6)]],
        device float* snapshot      [[buffer(7)]],
        constant uint& M            [[buffer(8)]],
        constant uint& H            [[buffer(9)]],
        constant uint& vpk          [[buffer(10)]],
        constant uint& capture_after [[buffer(11)]],
        uint2 tg [[threadgroup_position_in_grid]]) {
    threadgroup bfloat Sb[DIM * GDN_CHUNK_NB];
    threadgroup bfloat Ut[GDN_CHUNK * GDN_CHUNK_NB];
    threadgroup bfloat Ut2[GDN_CHUNK * GDN_CHUNK_NB];
    gdn_chunk_scan_body<GDN_CHUNK_NB, GDN_CHUNK_SG, bfloat, true>(
        qk, w, u, p, g, state, out, M, H, vpk, Sb, Ut, Ut2, tg, snapshot, capture_after);
}
#endif  // __METAL_VERSION__ >= 400


// Official external MLX numerical contract, source revision 64ea011c /
// MLX-Serve 046b6476. Existing Lily kernels above are intentionally retained.
static inline bfloat official_gdn_sigmoid(bfloat x) {
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
    const bfloat e = bfloat(precise::exp(abs(float(x))));
    const bfloat d = bfloat(1.0f + float(e));
    const bfloat y = bfloat(1.0f / float(d));
    return float(x) < 0.0f ? y : bfloat(1.0f - float(y));
}

static inline bfloat official_gdn_silu(float acc) {
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
    const bfloat conv = bfloat(acc);
    const bfloat sig = official_gdn_sigmoid(conv);
    return bfloat(float(conv) * float(sig));
}

static inline bfloat official_gdn_scaled_rms(float value, float inv, bfloat scale) {
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
    const bfloat normalized = bfloat(value * inv);
    return bfloat(float(normalized) * float(scale));
}

static inline float official_gdn_log1p(float x) {
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
    const float xp1 = 1.0f + x;
    if (xp1 == metal::numeric_limits<float>::max()) return metal::numeric_limits<float>::max();
    if (xp1 == 1.0f) return x;
    return x * (log(xp1) / (xp1 - 1.0f));
}

static inline float official_gdn_decay(float a, float a_log, float dt) {
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
    // Official BF16 activations with F32 state use GT=F32: no BF16 add/store.
    const float apd = a + dt;
    const float sp = official_gdn_log1p(precise::exp(apd));
    const float ea = precise::exp(a_log);
    return precise::exp(-(ea * sp));
}

static inline bfloat official_gdn_normgate(float value, float inv, float weight,
                                         bfloat z, uint gate_act) {
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
    const bfloat normalized = bfloat(value * inv);
    const bfloat weighted = bfloat(weight * float(normalized));
    const bfloat sig = official_gdn_sigmoid(z);
    const bfloat act = gate_act == GDN_GATE_SIGMOID
        ? sig : bfloat(float(z) * float(sig));
    return bfloat(float(weighted) * float(act));
}
kernel void conv1d_step_bf16_mlx(device bfloat*       window [[buffer(0)]],  // [C, KD-1]
                             device const bfloat* x      [[buffer(1)]],  // [C]
                             device const bfloat* w      [[buffer(2)]],  // [KD, C]
                             device bfloat*       out    [[buffer(3)]],  // [C]
                             constant uint&       C      [[buffer(4)]],
                             constant uint&       KD     [[buffer(5)]],
                             uint c [[thread_position_in_grid]]) {
    uint taps = KD - 1;
    float acc = 0.0f;
    for (uint t = 0; t < taps; ++t) {
        acc += float(window[c * taps + t]) * float(w[t * C + c]);
    }
    float xc = float(x[c]);
    acc += xc * float(w[taps * C + c]);
    out[c] = official_gdn_silu(acc);
    for (uint t = 0; t + 1 < taps; ++t) {
        window[c * taps + t] = window[c * taps + t + 1];
    }
    window[c * taps + taps - 1] = bfloat(xc);
}

kernel void conv1d_prefill_bf16_mlx(device const bfloat* win_in  [[buffer(0)]],  // [C, KD-1]
                                device bfloat*       win_out [[buffer(1)]],  // [C, KD-1]
                                device const bfloat* x       [[buffer(2)]],  // [M, C]
                                device const bfloat* w       [[buffer(3)]],  // [KD, C]
                                device bfloat*       out     [[buffer(4)]],  // [M, C]
                                constant uint&       C       [[buffer(5)]],
                                constant uint&       KD      [[buffer(6)]],
                                constant uint&       M       [[buffer(7)]],
                                uint2 gid [[thread_position_in_grid]]) {
    uint c = gid.x;
    uint m0 = gid.y * CONV_TILE;
    uint m1 = min(m0 + CONV_TILE, M);
    uint taps = KD - 1;
    // Prime the register window with inputs preceding this tile.
    float win[8];  // supports KD <= 9; Qwen3.5 uses KD = 4
    for (uint t = 0; t < taps; ++t) {
        uint i = m0 + t;
        win[t] = i >= taps ? float(x[(ulong)(i - taps) * C + c])
                           : float(win_in[c * taps + i]);
    }
    for (uint m = m0; m < m1; ++m) {
        float acc = 0.0f;
        for (uint t = 0; t < taps; ++t) {
            acc += win[t] * float(w[t * C + c]);
        }
        float xc = float(x[(ulong)m * C + c]);
        acc += xc * float(w[taps * C + c]);
        out[(ulong)m * C + c] = official_gdn_silu(acc);
        for (uint t = 0; t + 1 < taps; ++t) {
            win[t] = win[t + 1];
        }
        win[taps - 1] = xc;
    }
    // The final tile writes the post-chunk window.
    if (m1 == M) {
        for (uint t = 0; t < taps; ++t) {
            win_out[c * taps + t] = bfloat(win[t]);
        }
    }
}

kernel void gdn_qk_rms_mlx(device const bfloat* qkv   [[buffer(0)]],  // [M, C]
                          device bfloat*       qk    [[buffer(1)]],  // [M, 2*HK*DIM]
                          constant float&      scale [[buffer(2)]],
                          constant uint&       HK    [[buffer(3)]],
                          constant uint&       H     [[buffer(4)]],
                          uint3 gid  [[thread_position_in_grid]],
                          uint  lane [[thread_index_in_simdgroup]]) {
    const uint hk = gid.y;
    const ulong row = (ulong)gid.z * (2 * HK + H) * DIM;
    const ulong out_row = (ulong)gid.z * 2 * HK * DIM;
    float qv[DIM / 32], kv[DIM / 32];
    float sq = 0.0f, sk = 0.0f;
    for (uint i = 0; i < DIM / 32; ++i) {
        uint d = lane + 32 * i;
        qv[i] = float(qkv[row + hk * DIM + d]);
        kv[i] = float(qkv[row + (HK + hk) * DIM + d]);
        sq += qv[i] * qv[i];
        sk += kv[i] * kv[i];
    }
    float inv_q = precise::rsqrt(simd_sum(sq) / float(DIM) + 1e-6f);
    float inv_k = precise::rsqrt(simd_sum(sk) / float(DIM) + 1e-6f);
    for (uint i = 0; i < DIM / 32; ++i) {
        uint d = lane + 32 * i;
        qk[out_row + hk * DIM + d] = official_gdn_scaled_rms(qv[i], inv_q, bfloat(1.0f / float(DIM)));
        qk[out_row + (HK + hk) * DIM + d] = official_gdn_scaled_rms(kv[i], inv_k, bfloat(scale));
    }
}

kernel void gdn_gates_mlx(device const bfloat* a       [[buffer(0)]],  // [M, H]
                      device const bfloat* b       [[buffer(1)]],  // [M, H]
                      device const float*  a_log   [[buffer(2)]],  // [H]
                      device const bfloat* dt_bias [[buffer(3)]],  // [H]
                      device float*        decay   [[buffer(4)]],  // [M, H]
                      device float*        beta    [[buffer(5)]],  // [M, H]
                      constant uint&       H       [[buffer(6)]],
                      uint gid [[thread_position_in_grid]]) {
    uint h = gid % H;
    decay[gid] = official_gdn_decay(float(a[gid]), a_log[h], float(dt_bias[h]));
    beta[gid] = float(official_gdn_sigmoid(b[gid]));
}

kernel void gated_rmsnorm_bf16_mlx(device const bfloat* x    [[buffer(0)]],  // [rows, D]
                               device const bfloat* gate [[buffer(1)]],  // [rows, D]
                               device const float*  w    [[buffer(2)]],  // [D]
                               device bfloat*       out  [[buffer(3)]],  // [rows, D]
                               constant uint&       D    [[buffer(4)]],
                               constant float&      eps  [[buffer(5)]],
                               constant uint&       gate_act [[buffer(6)]],
                               uint row  [[threadgroup_position_in_grid]],
                               uint tid  [[thread_index_in_threadgroup]],
                               uint sg   [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)

    threadgroup float partial[TG / 32];
    threadgroup float inv_rms;

    float acc = 0.0f;
    for (uint i = tid; i < D; i += TG) {
        float v = float(x[row * D + i]);
        acc += v * v;
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        partial[sg] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float total = 0.0f;
        for (uint i = 0; i < TG / 32; ++i) {
            total += partial[i];
        }
        inv_rms = precise::rsqrt(total / float(D) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < D; i += TG) {
        out[row * D + i] = official_gdn_normgate(
            float(x[row * D + i]), inv_rms, w[i], gate[row * D + i], gate_act);
    }
}

// Released Qwen4 normalizes with a BF16 square/reduction/rsqrt chain, then
// separately applies the query scale. Each MLX lane reads four adjacent keys.
static inline bfloat qwen4_gdn_inv_norm(device const bfloat* values, uint lane) {
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
    bfloat local = bfloat(0.0f);
    for (uint i = 0; i < DIM / 32; ++i) {
        const float x = float(values[lane * (DIM / 32) + i]);
        const bfloat square = bfloat(x * x);
        local = bfloat(float(local) + float(square));
    }
    const bfloat sum = bfloat(simd_sum(float(local)));
    const bfloat with_eps = bfloat(float(sum) + float(bfloat(1e-6f)));
    return bfloat(precise::rsqrt(float(with_eps)));
}

static inline float qwen4_gdn_decay(bfloat a, float a_log, bfloat dt) {
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
    const float x = float(bfloat(float(a) + float(dt)));
    const float exp_tail = float(bfloat(exp(-abs(x))));
    const float log_tail = float(bfloat(official_gdn_log1p(exp_tail)));
    const float softplus = float(bfloat(max(x, 0.0f) + log_tail));
    return precise::exp(-precise::exp(a_log) * softplus);
}

static inline bfloat qwen4_gdn_normgate(float value, float inv, float weight,
                                      bfloat z, uint gate_act) {
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
    // MLX v0.32.5 rms_single_row casts the normalized value before the gain.
    const bfloat normalized = bfloat(value * inv);
    const bfloat weighted = bfloat(float(normalized) * weight);
    const float gate = float(z);
    const float y = 1.0f / (1.0f + precise::exp(abs(gate)));
    const float sig = gate < 0.0f ? y : 1.0f - y;
    const float act = gate_act == GDN_GATE_SIGMOID ? sig : gate * sig;
    return bfloat(float(weighted) * act);
}

// State stays [head, key, value]. Each SIMD group reduces contiguous sets of
// four keys, as in MLX's [head, value, key] scan, and keeps four value columns.
kernel void qwen4_gdn_scan(device const bfloat* qkv [[buffer(0)]],
                           device const bfloat* a [[buffer(1)]],
                           device const bfloat* b [[buffer(2)]],
                           device const float* a_log [[buffer(3)]],
                           device const bfloat* dt_bias [[buffer(4)]],
                           device const float* state_in [[buffer(5)]],
                           device float* state_out [[buffer(6)]],
                           device bfloat* raw [[buffer(7)]],
                           device float* mid [[buffer(8)]],
                           constant uint& rows [[buffer(9)]],
                           constant uint& heads [[buffer(10)]],
                           constant uint& key_heads [[buffer(11)]],
                           constant float& scale [[buffer(12)]],
                           constant uint& mid_rows [[buffer(13)]],
                           constant uint& mid_start [[buffer(14)]],
                           uint2 group [[threadgroup_position_in_grid]],
                           uint simdgroup [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
#pragma METAL fp math_mode(safe)
    // Keep the source scan's default contraction in the F32 state update.
    constexpr uint columns = 4;
    constexpr uint keys_per_lane = DIM / 32;
    const uint head = group.x;
    const uint key_head = head / (heads / key_heads);
    const uint key_column = lane * keys_per_lane;
    const uint value_column = (group.y * 4 + simdgroup) * columns;
    const ulong state_offset = ((ulong)head * DIM + key_column) * DIM + value_column;
    const uint row_width = (2 * key_heads + heads) * DIM;
    float state[columns][keys_per_lane];
    for (uint c = 0; c < columns; ++c) {
        for (uint i = 0; i < keys_per_lane; ++i) {
            state[c][i] = state_in[state_offset + i * DIM + c];
        }
    }
    for (uint row = 0; row < rows; ++row) {
        device const bfloat* row_data = qkv + (ulong)row * row_width;
        device const bfloat* q = row_data + (ulong)key_head * DIM;
        device const bfloat* k = row_data + (ulong)(key_heads + key_head) * DIM;
        device const bfloat* v = row_data + (ulong)(2 * key_heads + head) * DIM + value_column;
        const float q_inv = float(qwen4_gdn_inv_norm(q, lane));
        const float k_inv = float(qwen4_gdn_inv_norm(k, lane));
        const ulong gate_index = (ulong)row * heads + head;
        float decay = 0.0f;
        float beta = 0.0f;
        if (lane == 0) {
            decay = qwen4_gdn_decay(a[gate_index], a_log[head], dt_bias[head]);
            beta = float(official_gdn_sigmoid(b[gate_index]));
        }
        decay = simd_broadcast(decay, 0);
        beta = simd_broadcast(beta, 0);

        float normalized_q[keys_per_lane], normalized_k[keys_per_lane];
        for (uint i = 0; i < keys_per_lane; ++i) {
            normalized_q[i] = float(official_gdn_scaled_rms(
                float(q[key_column + i]), q_inv, bfloat(scale)));
            normalized_k[i] = float(bfloat(float(k[key_column + i]) * k_inv));
        }
        for (uint c = 0; c < columns; ++c) {
            float prediction = 0.0f;
            for (uint i = 0; i < keys_per_lane; ++i) {
                state[c][i] *= decay;
                prediction += normalized_k[i] * state[c][i];
            }
            const float delta = (float(v[c]) - simd_sum(prediction)) * beta;
            float value = 0.0f;
            for (uint i = 0; i < keys_per_lane; ++i) {
                state[c][i] += normalized_k[i] * delta;
                value += normalized_q[i] * state[c][i];
            }
            value = simd_sum(value);
            if (lane == 0) {
                raw[gate_index * DIM + value_column + c] = bfloat(value);
            }
        }
        if (row >= mid_start && row - mid_start < mid_rows) {
            const ulong mid_offset = (ulong)(row - mid_start) * heads * DIM * DIM + state_offset;
            for (uint c = 0; c < columns; ++c) {
                for (uint i = 0; i < keys_per_lane; ++i) {
                    mid[mid_offset + i * DIM + c] = state[c][i];
                }
            }
        }
    }
    for (uint c = 0; c < columns; ++c) {
        for (uint i = 0; i < keys_per_lane; ++i) {
            state_out[state_offset + i * DIM + c] = state[c][i];
        }
    }
}

kernel void qwen4_gdn_norm_rows(device const bfloat* raw [[buffer(0)]],
                                device const bfloat* z [[buffer(1)]],
                                device const float* weight [[buffer(2)]],
                                device bfloat* out [[buffer(3)]],
                                constant float& eps [[buffer(4)]],
                                constant uint& gate_act [[buffer(5)]],
                                uint row [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]]) {
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
    constexpr uint items = DIM / 32;
    const ulong start = (ulong)row * DIM + lane * items;
    float squares = 0.0f;
    float values[items];
    for (uint i = 0; i < items; ++i) {
        values[i] = float(raw[start + i]);
        squares += values[i] * values[i];
    }
    const float inv = precise::rsqrt(simd_sum(squares) / float(DIM) + eps);
    for (uint i = 0; i < items; ++i) {
        out[start + i] = qwen4_gdn_normgate(values[i], inv, weight[lane * items + i],
                                             z[start + i], gate_act);
    }
}

template <typename StateT>
static inline float gdn_step_body_mlx(device const bfloat* q,
                                 device const bfloat* k,
                                 device const bfloat* v,
                                 device const bfloat* a,
                                 device const bfloat* b,
                                 device const float* a_log,
                                 device const bfloat* dt_bias,
                                 device StateT* state,
                                 float scale,
                                 uint vpk,
                                 uint h,
                                 uint tid,
                                 uint sg,
                                 uint lane,
                                 threadgroup float* q_norm,
                                 threadgroup float* k_norm,
                                 threadgroup float* part_q,
                                 threadgroup float* part_k,
                                 threadgroup float* gates) {
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)


    const uint hk = h / vpk;
    float qv = float(q[hk * DIM + tid]);
    float kv = float(k[hk * DIM + tid]);
    float sq = simd_sum(qv * qv);
    float sk = simd_sum(kv * kv);
    if (lane == 0) {
        part_q[sg] = sq;
        part_k[sg] = sk;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tq = 0.0f;
        float tk = 0.0f;
        for (uint i = 0; i < DIM / 32; ++i) {
            tq += part_q[i];
            tk += part_k[i];
        }
        // Keep zero rows finite.
        gates[0] = precise::rsqrt(tq / float(DIM) + 1e-6f);
        gates[1] = precise::rsqrt(tk / float(DIM) + 1e-6f);
        gates[2] = official_gdn_decay(float(a[h]), a_log[h], float(dt_bias[h]));
        gates[3] = float(official_gdn_sigmoid(b[h]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    q_norm[tid] = float(official_gdn_scaled_rms(qv, gates[0], bfloat(1.0f / float(DIM))));
    k_norm[tid] = float(official_gdn_scaled_rms(kv, gates[1], bfloat(scale)));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float decay = gates[2];
    float beta = gates[3];
    device StateT* st = state + (ulong)h * DIM * DIM;

    // Predict from the fully decayed state before applying the delta update.
    // Both walks take the column in register blocks of GDN_STEP_RB rows
    // (the loads of a block issued before its math) in the same
    // accumulation order as a plain loop: the plain loop left the compiler
    // pipelining one or two loads and ran the 48 heads' step at 19 us
    // per layer in the decode chain against 16 for the blocked one
    // (docs/performance.md); 16- and 32-row blocks measured within a
    // microsecond of 8 but moved the fast-math contraction, 8 is
    // bit-identical to the plain loop.
    float kv_pred = 0.0f;
    for (uint k0 = 0; k0 < DIM; k0 += GDN_STEP_RB) {
        float sv[GDN_STEP_RB];
        _Pragma("clang loop unroll(full)")
        for (uint j = 0; j < GDN_STEP_RB; ++j) {
            sv[j] = float(st[(k0 + j) * DIM + tid]);
        }
        _Pragma("clang loop unroll(full)")
        for (uint j = 0; j < GDN_STEP_RB; ++j) {
            const float decayed = sv[j] * decay;
            kv_pred += decayed * k_norm[k0 + j];
        }
    }
    const float v_new = (float(v[h * DIM + tid]) - kv_pred) * beta;
    float o = 0.0f;
    for (uint k0 = 0; k0 < DIM; k0 += GDN_STEP_RB) {
        float sv[GDN_STEP_RB];
        _Pragma("clang loop unroll(full)")
        for (uint j = 0; j < GDN_STEP_RB; ++j) {
            sv[j] = float(st[(k0 + j) * DIM + tid]);
        }
        _Pragma("clang loop unroll(full)")
        for (uint j = 0; j < GDN_STEP_RB; ++j) {
            const float updated = sv[j] * decay + k_norm[k0 + j] * v_new;
            st[(k0 + j) * DIM + tid] = StateT(updated);
            o += q_norm[k0 + j] * updated;
        }
    }
    return o;
}

#define OFFICIAL_GDN_STEP_GATED_WRAPPER(NAME, STATE_T)                                 \
kernel void NAME(device const bfloat* q       [[buffer(0)]],                  \
                 device const bfloat* k       [[buffer(1)]],                  \
                 device const bfloat* v       [[buffer(2)]],                  \
                 device const bfloat* a       [[buffer(3)]],                  \
                 device const bfloat* b       [[buffer(4)]],                  \
                 device const float*  a_log   [[buffer(5)]],                  \
                 device const bfloat* dt_bias [[buffer(6)]],                  \
                 device STATE_T*      state   [[buffer(7)]],                  \
                 device const bfloat* z       [[buffer(8)]],                  \
                 device const float*  norm_w  [[buffer(9)]],                  \
                 device bfloat*       out     [[buffer(10)]],                 \
                 constant float&      scale   [[buffer(11)]],                 \
                 constant uint&       vpk     [[buffer(12)]],                 \
                 constant float&      eps     [[buffer(13)]],                 \
                 constant uint&       gate_act [[buffer(14)]],                \
                 uint h    [[threadgroup_position_in_grid]],                  \
                 uint tid  [[thread_index_in_threadgroup]],                   \
                 uint sg   [[simdgroup_index_in_threadgroup]],                \
                 uint lane [[thread_index_in_simdgroup]]) {                   \
    _Pragma("METAL fp math_mode(safe)") \
    _Pragma("METAL fp contract(off)") \
    threadgroup float q_norm[DIM];                                            \
    threadgroup float k_norm[DIM];                                            \
    threadgroup float part_q[DIM / 32];                                       \
    threadgroup float part_k[DIM / 32];                                       \
    threadgroup float gates[4];                                               \
    threadgroup float norm_part[DIM / 32];                                    \
    threadgroup float inv_rms = 0.0f;                                         \
    const float o = gdn_step_body_mlx(q, k, v, a, b, a_log, dt_bias, state,      \
                                  scale, vpk, h, tid, sg, lane, q_norm,       \
                                  k_norm, part_q, part_k, gates);             \
    const float rv = float(bfloat(o));                                        \
    const float ss = simd_sum(rv * rv);                                       \
    if (lane == 0) {                                                          \
        norm_part[sg] = ss;                                                   \
    }                                                                         \
    threadgroup_barrier(mem_flags::mem_threadgroup);                          \
    if (tid == 0) {                                                           \
        float total = 0.0f;                                                   \
        for (uint i = 0; i < DIM / 32; ++i) {                                \
            total += norm_part[i];                                            \
        }                                                                     \
        inv_rms = precise::rsqrt(total / float(DIM) + eps);                            \
    }                                                                         \
    threadgroup_barrier(mem_flags::mem_threadgroup);                          \
    out[h * DIM + tid] = official_gdn_normgate(                              \
        rv, inv_rms, norm_w[tid], z[h * DIM + tid], gate_act);                \
}

OFFICIAL_GDN_STEP_GATED_WRAPPER(gdn_step_gated_mlx, float)
#undef OFFICIAL_GDN_STEP_GATED_WRAPPER

// MIT License
// Copyright (c) 2026 David Dalcu
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
//
// Source contract: mlx-serve 046b647686419df06c6c7132fb1d15d76185c3e5,
// gdn_decode.zig K1_SOURCE; inline BF16 sigmoid and SiLU. MLX BF16 wrappers
// round each arithmetic result. Stark port uses integer RNE barriers so native
// bfloat promotion/fast-math cannot erase intermediate BF16 boundaries.
// MODE0 keeps the literal non-precise metal::exp(float) intrinsic. MODE1/2
// are explicit diagnostic controls only; they do not select production policy.

#include <metal_stdlib>
using namespace metal;

static inline float official_gdn_k1_round_bf16(float x) {
    const uint bits = as_type<uint>(x);
    // Preserve infinities/NaNs. All oracle inputs are finite; exp can overflow.
    if ((bits & 0x7f800000u) == 0x7f800000u) return x;
    const uint rounded = bits + 0x7fffu + ((bits >> 16) & 1u);
    return as_type<float>(rounded & 0xffff0000u);
}

template <uint MODE>
static inline float official_gdn_k1_sigmoid_f32(float x) {
    float ex;
    if constexpr (MODE == 1) ex = metal::precise::exp(metal::abs(x));
    else if constexpr (MODE == 2) ex = metal::fast::exp(metal::abs(x));
    else ex = metal::exp(metal::abs(x));
    const float e = official_gdn_k1_round_bf16(ex);
    const float d = official_gdn_k1_round_bf16(1.0f + e);
    const float y = official_gdn_k1_round_bf16(1.0f / d);
    return x < 0.0f ? y : official_gdn_k1_round_bf16(1.0f - y);
}

template <uint MODE>
static inline float official_gdn_k1_silu_f32(float acc) {
    const float x = official_gdn_k1_round_bf16(acc);
    const float sig = official_gdn_k1_sigmoid_f32<MODE>(x);
    return official_gdn_k1_round_bf16(x * sig);
}

kernel void official_gdn_k1_helper_exhaustive(
    device const bfloat* x [[buffer(0)]],
    device bfloat* default_sig [[buffer(1)]],
    device bfloat* default_silu [[buffer(2)]],
    device bfloat* precise_sig [[buffer(3)]],
    device bfloat* precise_silu [[buffer(4)]],
    device bfloat* fast_sig [[buffer(5)]],
    device bfloat* fast_silu [[buffer(6)]],
    uint i [[thread_position_in_grid]]) {
    const float value = float(x[i]);
    default_sig[i] = bfloat(official_gdn_k1_sigmoid_f32<0>(value));
    default_silu[i] = bfloat(official_gdn_k1_silu_f32<0>(value));
    precise_sig[i] = bfloat(official_gdn_k1_sigmoid_f32<1>(value));
    precise_silu[i] = bfloat(official_gdn_k1_silu_f32<1>(value));
    fast_sig[i] = bfloat(official_gdn_k1_sigmoid_f32<2>(value));
    fast_silu[i] = bfloat(official_gdn_k1_silu_f32<2>(value));
}

// Retained native serial scan, physical state/mid indexing only.
template <typename StateT, int CS, bool PF>
static inline void gdn_prefill_regscan_value_key_cols_body(device const bfloat* qkv,
                                                 device const bfloat* qk,
                                                 device const float* decay,
                                                 device const float* beta,
                                                 device StateT* state,
                                                 device bfloat* out,
                                                 device StateT* mid,
                                                 uint M,
                                                 uint H,
                                                 uint vpk,
                                                 uint mid_count,
                                                 uint2 tg,
                                                 uint sg,
                                                 uint lane) {
    const uint NK = DIM / 32;
    const uint h = tg.x;
    const uint dv = (tg.y * 4 + sg) * uint(CS);
    const uint HK = H / vpk;
    const uint hk = h / vpk;
    const uint C = (2 * HK + H) * DIM;

    device StateT* st = state + ((ulong)h * DIM + dv) * DIM + NK * lane;
    float s[CS][DIM / 32];
    for (uint c = 0; c < uint(CS); ++c) {
        for (uint i = 0; i < NK; ++i) {
            s[c][i] = st[c * DIM + i];
        }
    }
    float kh[DIM / 32], qh[DIM / 32], g = 0.0f, b = 0.0f, v[CS];
    if (PF && M > 0) {
        gdn_scan_load(qk, decay, beta, 0u, H, HK, hk, h, NK * lane, kh, qh, g, b);
        for (uint c = 0; c < uint(CS); ++c) {
            v[c] = float(qkv[(2 * HK + h) * DIM + dv + c]);
        }
    }
    for (uint t = 0; t < M; ++t) {
        float kn[DIM / 32], qn[DIM / 32], gn = 0.0f, bn = 0.0f, vn[CS];
        if (PF) {
            if (t + 1 < M) {
                gdn_scan_load(qk, decay, beta, t + 1, H, HK, hk, h, NK * lane, kn, qn, gn, bn);
                for (uint c = 0; c < uint(CS); ++c) {
                    vn[c] = float(qkv[(ulong)(t + 1) * C + (2 * HK + h) * DIM + dv + c]);
                }
            }
        } else {
            gdn_scan_load(qk, decay, beta, t, H, HK, hk, h, NK * lane, kh, qh, g, b);
            for (uint c = 0; c < uint(CS); ++c) {
                v[c] = float(qkv[(ulong)t * C + (2 * HK + h) * DIM + dv + c]);
            }
        }
        float kv[CS];
        for (uint c = 0; c < uint(CS); ++c) {
            kv[c] = 0.0f;
        }
        for (uint i = 0; i < NK; ++i) {
            for (uint c = 0; c < uint(CS); ++c) {
                s[c][i] *= g;
                kv[c] += kh[i] * s[c][i];
            }
        }
        float vnew[CS];
        for (uint c = 0; c < uint(CS); ++c) {
            vnew[c] = (v[c] - simd_sum(kv[c])) * b;
        }
        float o[CS];
        for (uint c = 0; c < uint(CS); ++c) {
            o[c] = 0.0f;
        }
        for (uint i = 0; i < NK; ++i) {
            for (uint c = 0; c < uint(CS); ++c) {
                s[c][i] += kh[i] * vnew[c];
                o[c] += qh[i] * s[c][i];
            }
        }
        for (uint c = 0; c < uint(CS); ++c) {
            const float oc = simd_sum(o[c]);
            if (lane == 0) {
                out[((ulong)t * H + h) * DIM + dv + c] = bfloat(oc);
            }
        }
        if (t < mid_count) {
            device StateT* md = mid + (ulong)t * H * DIM * DIM
                + ((ulong)h * DIM + dv) * DIM + NK * lane;
            for (uint c = 0; c < uint(CS); ++c) {
                for (uint i = 0; i < NK; ++i) {
                    md[c * DIM + i] = StateT(s[c][i]);
                }
            }
        }
        if (PF) {
            for (uint i = 0; i < NK; ++i) {
                kh[i] = kn[i];
                qh[i] = qn[i];
            }
            g = gn;
            b = bn;
            for (uint c = 0; c < uint(CS); ++c) {
                v[c] = vn[c];
            }
        }
    }
    for (uint c = 0; c < uint(CS); ++c) {
        for (uint i = 0; i < NK; ++i) {
            st[c * DIM + i] = StateT(s[c][i]);
        }
    }
}


kernel void gdn_prefill_regscan_value_key_mlx(
    device const bfloat* qkv [[buffer(0)]],
    device const bfloat* qk [[buffer(1)]],
    device const float* decay [[buffer(2)]],
    device const float* beta [[buffer(3)]],
    device float* state [[buffer(4)]],
    device bfloat* out [[buffer(5)]],
    device float* mid [[buffer(6)]],
    constant uint& M [[buffer(7)]],
    constant uint& H [[buffer(8)]],
    constant uint& vpk [[buffer(9)]],
    constant uint& mid_count [[buffer(10)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    gdn_prefill_regscan_value_key_cols_body<float, 4, false>(
        qkv, qk, decay, beta, state, out, mid, M, H, vpk, mid_count, tg, sg, lane);
}

// Stock-served K1 arithmetic/tiling port; convolution is materialized separately.
// Source: mlx-serve 26.10.3, revision 046b647686419df06c6c7132fb1d15d76185c3e5,
// src/gdn_decode.zig K1_SOURCE, SHA-256
// fc49d3147ca3a99d616556464b42d1adada426540a7545985dd7c67baa4bf16c.
// Modifications by Stark: strict BF16/F32 Hk16/Hv48/D128 specialization;
// qkv is already convolved/SiLU-rounded; state updates in place at owned rows;
// A_log is widened losslessly from the original BF16 values by the loader.
// K1 raw readout is materialized for the existing separate norm-gate dispatch.
//
// MIT License
// Copyright (c) 2026 David Dalcu
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

// Keep the served header's F32 arithmetic and default log intrinsic policy.
// Do not inherit the older helper's function-local safe/contract-off policy.
inline float gdn_value_key_stock_log1p(float x) {
    float xp1 = 1.0f + x;
    if (xp1 == metal::numeric_limits<float>::max()) { return metal::numeric_limits<float>::max(); }
    if (xp1 == 1.0f) { return x; }
    return x * (metal::log(xp1) / (xp1 - 1.0f));
}

kernel void gdn_step_raw_value_key_mlx(
    device const bfloat* qkv [[buffer(0)]],
    device const bfloat* a_in [[buffer(1)]],
    device const bfloat* b_in [[buffer(2)]],
    device const float* A_log [[buffer(3)]],
    device const bfloat* dt_bias [[buffer(4)]],
    device float* state [[buffer(5)]],
    device bfloat* y [[buffer(6)]],
    constant float& k_scale_f32 [[buffer(7)]],
    uint tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    using T = bfloat;
    constexpr int HK = 16, HV = 48, DK = 128, DV = 128;
    constexpr int NT = 256, SPLIT = 4, NSG = NT / 32;
    constexpr int RB = DV / SPLIT, R = RB / NSG, GRP = HV / HK;
    const T q_scale = T(1.0f / float(DK));
    const T k_scale = T(k_scale_f32);
    uint hv = tg / SPLIT;
    uint part = tg % SPLIT;
    uint hk = hv / GRP;
    threadgroup float qs[DK], ks[DK], vs[DV];
    threadgroup float gb[2];
    uint row0 = part * RB + sg * R;
    float st[R][4];
    for (int j = 0; j < R; ++j) {
        uint base = (hv * DV + row0 + j) * DK + lane * 4;
        for (int i = 0; i < 4; ++i) st[j][i] = state[base + i];
    }
    // The native qualified convolution produces exactly the BF16 act[i]
    // boundary from stock K1. Never update convolution history in V tiles.
    if (sg < 3) {
        uint cb = sg == 0 ? hk * DK : (sg == 1 ? HK * DK + hk * DK : 2 * HK * DK + hv * DV);
        T act[4];
        float sumsq = 0.0f;
        for (int i = 0; i < 4; ++i) {
            act[i] = qkv[cb + lane * 4 + i];
            float v = float(act[i]);
            sumsq += v * v;
        }
        if (sg < 2) {
            sumsq = simd_sum(sumsq);
            float inv = metal::precise::rsqrt(sumsq / float(DK) + 1e-6f);
            const T scale = sg == 0 ? q_scale : k_scale;
            threadgroup float* dst = sg == 0 ? qs : ks;
            // Materialize the normalized BF16 row and separate BF16 scalar
            // product, retaining the source's measured rounding boundaries.
            for (int i = 0; i < 4; ++i) dst[lane * 4 + i] = float(official_gdn_scaled_rms(float(act[i]), inv, scale));
        } else {
            for (int i = 0; i < 4; ++i) vs[lane * 4 + i] = float(act[i]);
        }
    }
    if (sg == (NSG > 3 ? 3 : 0) && lane == 31) {
        const T bv = b_in[hv];
        gb[1] = official_gdn_k1_sigmoid_f32<0>(float(bv));
        const float apd = float(a_in[hv]) + float(dt_bias[hv]);
        float sp = gdn_value_key_stock_log1p(metal::precise::exp(apd));
        float ea = metal::precise::exp(A_log[hv]);
        gb[0] = metal::precise::exp(-(ea * sp));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float kk[4], qq[4];
    for (int i = 0; i < 4; ++i) { kk[i] = ks[lane * 4 + i]; qq[i] = qs[lane * 4 + i]; }
    const float g = gb[0], beta = gb[1];
    for (int j = 0; j < R; ++j) {
        uint dv = row0 + j;
        float kv_mem = 0.0f;
        for (int i = 0; i < 4; ++i) { st[j][i] = st[j][i] * g; kv_mem += st[j][i] * kk[i]; }
        kv_mem = simd_sum(kv_mem);
        float delta = (vs[dv] - kv_mem) * beta;
        float out = 0.0f;
        for (int i = 0; i < 4; ++i) { st[j][i] = st[j][i] + kk[i] * delta; out += st[j][i] * qq[i]; }
        out = simd_sum(out);
        uint base = (hv * DV + dv) * DK + lane * 4;
        for (int i = 0; i < 4; ++i) state[base + i] = st[j][i];
        if (lane == 0) y[hv * DV + dv] = static_cast<T>(out);
    }
}

// Keep the native channel-major history and tap-major weights; only the
// admitted VK decode path uses the actual custom-K1 BF16 SiLU contract.
kernel void conv1d_step_value_key_mlx(
    device bfloat* window [[buffer(0)]],
    device const bfloat* x [[buffer(1)]],
    device const bfloat* w [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant uint& C [[buffer(4)]],
    constant uint& KD [[buffer(5)]],
    uint c [[thread_position_in_grid]]) {
    const uint taps = KD - 1;
    float acc = 0.0f;
    for (uint tap = 0; tap < taps; ++tap) acc += float(window[c * taps + tap]) * float(w[tap * C + c]);
    acc += float(x[c]) * float(w[taps * C + c]);
    out[c] = bfloat(official_gdn_k1_silu_f32<0>(acc));
    for (uint tap = 0; tap + 1 < taps; ++tap) window[c * taps + tap] = window[c * taps + tap + 1];
    window[c * taps + taps - 1] = x[c];
}

// transformer.zig GDN_NORMGATE_SOURCE, admitted non-Hadamard decode S1:
// TAB=0, SWISH=0, 32 lanes x four contiguous DV values, one group/head.
kernel void gdn_normgate_value_key_mlx(
    device const bfloat* y [[buffer(0)]],
    device const bfloat* z [[buffer(1)]],
    device const float* norm_w [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    uint head [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
    const uint base = head * 128 + lane * 4;
    float xs[4];
    float sumsq = 0.0f;
    for (uint i = 0; i < 4; ++i) { xs[i] = float(y[base + i]); sumsq += xs[i] * xs[i]; }
    sumsq = simd_sum(sumsq);
    const float inv = metal::precise::rsqrt(sumsq / 128.0f + eps);
    for (uint i = 0; i < 4; ++i) {
        const float normed = official_gdn_k1_round_bf16(norm_w[lane * 4 + i] * official_gdn_k1_round_bf16(xs[i] * inv));
        const float sig = official_gdn_k1_sigmoid_f32<0>(float(z[base + i]));
        out[base + i] = bfloat(official_gdn_k1_round_bf16(normed * sig));
    }
}

// Stark short-row verification adaptation of the qualified stock K1 above.
// Each thread keeps the same physical F32 state cells and the same SIMD
// reductions. Only the outer token loop is added. The state is read from
// `state_in` and the final row's state written to `state_out` (which may
// alias it: every thread reads its cells before writing them); rollback
// reruns this kernel from the retained pre-verify state over the accepted
// rows.
kernel void gdn_verify_raw_value_key_exact(
    device const bfloat* qkv [[buffer(0)]],
    device const bfloat* a_in [[buffer(1)]],
    device const bfloat* b_in [[buffer(2)]],
    device const float* A_log [[buffer(3)]],
    device const bfloat* dt_bias [[buffer(4)]],
    device const float* state [[buffer(5)]],
    device bfloat* y [[buffer(6)]],
    device float* state_out [[buffer(7)]],
    constant float& k_scale_f32 [[buffer(8)]],
    constant uint& rows [[buffer(9)]],
    uint tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    using T = bfloat;
    constexpr int HK = 16, HV = 48, DK = 128, DV = 128;
    constexpr int NT = 256, SPLIT = 4, NSG = NT / 32;
    constexpr int RB = DV / SPLIT, R = RB / NSG, GRP = HV / HK;
    const T q_scale = T(1.0f / float(DK));
    const T k_scale = T(k_scale_f32);
    uint hv = tg / SPLIT;
    uint part = tg % SPLIT;
    uint hk = hv / GRP;
    threadgroup float qs[DK], ks[DK], vs[DV];
    threadgroup float gb[2];
    uint row0 = part * RB + sg * R;
    float st[R][4];
    for (int j = 0; j < R; ++j) {
        uint base = (hv * DV + row0 + j) * DK + lane * 4;
        for (int i = 0; i < 4; ++i) st[j][i] = state[base + i];
    }
    for (uint token = 0; token < rows; ++token) {
        if (sg < 3) {
            uint cb = token * (2 * HK * DK + HV * DV) +
                (sg == 0 ? hk * DK : (sg == 1 ? HK * DK + hk * DK : 2 * HK * DK + hv * DV));
            T act[4];
            float sumsq = 0.0f;
            for (int i = 0; i < 4; ++i) {
                act[i] = qkv[cb + lane * 4 + i];
                float v = float(act[i]);
                sumsq += v * v;
            }
            if (sg < 2) {
                sumsq = simd_sum(sumsq);
                float inv = metal::precise::rsqrt(sumsq / float(DK) + 1e-6f);
                const T scale = sg == 0 ? q_scale : k_scale;
                threadgroup float* dst = sg == 0 ? qs : ks;
                for (int i = 0; i < 4; ++i) dst[lane * 4 + i] = float(official_gdn_scaled_rms(float(act[i]), inv, scale));
            } else {
                for (int i = 0; i < 4; ++i) vs[lane * 4 + i] = float(act[i]);
            }
        }
        if (sg == (NSG > 3 ? 3 : 0) && lane == 31) {
            const T bv = b_in[token * HV + hv];
            gb[1] = official_gdn_k1_sigmoid_f32<0>(float(bv));
            const float apd = float(a_in[token * HV + hv]) + float(dt_bias[hv]);
            float sp = gdn_value_key_stock_log1p(metal::precise::exp(apd));
            float ea = metal::precise::exp(A_log[hv]);
            gb[0] = metal::precise::exp(-(ea * sp));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float kk[4], qq[4];
        for (int i = 0; i < 4; ++i) { kk[i] = ks[lane * 4 + i]; qq[i] = qs[lane * 4 + i]; }
        const float g = gb[0], beta = gb[1];
        for (int j = 0; j < R; ++j) {
            uint dv = row0 + j;
            float kv_mem = 0.0f;
            for (int i = 0; i < 4; ++i) { st[j][i] = st[j][i] * g; kv_mem += st[j][i] * kk[i]; }
            kv_mem = simd_sum(kv_mem);
            float delta = (vs[dv] - kv_mem) * beta;
            float out = 0.0f;
            for (int i = 0; i < 4; ++i) { st[j][i] = st[j][i] + kk[i] * delta; out += st[j][i] * qq[i]; }
            out = simd_sum(out);
            uint base = (hv * DV + dv) * DK + lane * 4;
            if (token + 1 == rows) {
                for (int i = 0; i < 4; ++i) state_out[base + i] = st[j][i];
            }
            if (lane == 0) y[token * HV * DV + hv * DV + dv] = static_cast<T>(out);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void conv1d_verify_value_key_exact(
    device const bfloat* window_in [[buffer(0)]],
    device bfloat* window_out [[buffer(1)]],
    device const bfloat* x [[buffer(2)]],
    device const bfloat* w [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant uint& rows [[buffer(5)]],
    uint c [[thread_position_in_grid]]) {
    constexpr uint C = 10240;
    bfloat history[3] = {window_in[c * 3], window_in[c * 3 + 1], window_in[c * 3 + 2]};
    for (uint token = 0; token < rows; ++token) {
        float acc = 0.0f;
        for (uint tap = 0; tap < 3; ++tap) acc += float(history[tap]) * float(w[tap * C + c]);
        const bfloat current = x[token * C + c];
        acc += float(current) * float(w[3 * C + c]);
        out[token * C + c] = bfloat(official_gdn_k1_silu_f32<0>(acc));
        history[0] = history[1];
        history[1] = history[2];
        history[2] = current;
    }
    for (uint tap = 0; tap < 3; ++tap) window_out[c * 3 + tap] = history[tap];
}

kernel void gdn_verify_normgate_value_key_exact(
    device const bfloat* y [[buffer(0)]],
    device const bfloat* z [[buffer(1)]],
    device const float* norm_w [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    uint head [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
    const uint base = head * 128 + lane * 4;
    float xs[4];
    float sumsq = 0.0f;
    for (uint i = 0; i < 4; ++i) { xs[i] = float(y[base + i]); sumsq += xs[i] * xs[i]; }
    sumsq = simd_sum(sumsq);
    const float inv = metal::precise::rsqrt(sumsq / 128.0f + eps);
    for (uint i = 0; i < 4; ++i) {
        const float normed = official_gdn_k1_round_bf16(norm_w[lane * 4 + i] * official_gdn_k1_round_bf16(xs[i] * inv));
        const float sig = official_gdn_k1_sigmoid_f32<0>(float(z[base + i]));
        out[base + i] = bfloat(official_gdn_k1_round_bf16(normed * sig));
    }
}
