// SPDX-License-Identifier: Apache-2.0
// NEUROMANCE native Volta (sm_70) fused kernels for Muse-Glimmer-1.5-30B + DFlash2:
//   1. sm70_grouped_attn_d128: Unified Split-K Grouped Multi-Query Paged Attention
//      (D=128, FP8 E4M3FN & FP16 KV, causal verify & non-causal DFlash2 draft, SWA & Full).
//   2. sm70_gemma_rmsnorm: Native SM70 Gemma (1+w) / standard / weightless RMSNorm (FP32 accum).
//   3. sm70_tp4_sandwich_h6656 & sm70_local_sandwich_h6656: Fused TP4 NVLink P2P All-Reduce
//      + post_norm(1+w) + residual_add + pre_norm(1+w or w) in ONE 832-thread kernel (M<=64).
//   4. sm70_muse_qk_rope: Fused weightless FP32 QK-RMSNorm + scale_query_by + optional NEOX RoPE
//      reading directly from fused qkvg [M, q+2kv+q].
//   5. sm70_sigmoid_mul_qkvg: Fused sigmoid(gate) * attn_output reading gate directly from qkvg.
//   6. sm70_dflash_context_kv_insert: Single-launch multi-layer K-RMSNorm + NEOX RoPE +
//      planar FP8 E4M3FN / FP16 paged KV scatter for all DFlash/DFlash2 draft layers.

#include "sm70_volta_check.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <pybind11/pybind11.h>
#include <torch/extension.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace py = pybind11;

namespace {

// ===========================================================================
// 0. Exact IEEE FP8 E4M3FN <-> FP32 Software Converters for Volta SM70
// ===========================================================================
__device__ __forceinline__ float e4m3fn_to_f32(uint8_t x) {
  const uint32_t s = static_cast<uint32_t>(x & 0x80u) << 24;
  const uint32_t e = (x >> 3) & 0xFu;
  const uint32_t m = x & 0x7u;
  if (e == 0u) {
    const float val = static_cast<float>(m) * (1.0f / 512.0f);
    return s ? -val : val;
  }
  if (e == 15u && m == 7u) {
    return __uint_as_float(s | 0x7FC00000u);
  }
  return __uint_as_float(s | ((e + 120u) << 23) | (m << 20));
}

__device__ __forceinline__ uint8_t f32_to_e4m3fn(float x) {
  const uint32_t u = __float_as_uint(x);
  const uint8_t sign = static_cast<uint8_t>((u >> 24) & 0x80u);
  const float ax = fabsf(x);
  if (!(ax == ax)) {
    return static_cast<uint8_t>(sign | 0x7Fu);  // NaN
  }
  if (ax >= 448.0f) {
    return static_cast<uint8_t>(sign | 0x7Eu);  // saturate finite max (448.0)
  }
  if (ax < (1.0f / 1024.0f)) {
    return sign;  // flush underflow to signed zero
  }
  if (ax < (1.0f / 64.0f)) {
    // Subnormal range: multiple of 2^-9 with round-to-nearest-even.
    const float scaled = ax * 512.0f;
    const uint32_t m = static_cast<uint32_t>(__float2int_rn(scaled));
    if (m >= 8u) {
      return static_cast<uint8_t>(sign | (1u << 3));  // rounds up to smallest normal
    }
    return static_cast<uint8_t>(sign | (m & 0x7u));
  }
  // Normal range: exponent in [1, 15], mantissa 3 bits with round-to-nearest-even.
  const uint32_t abs_u = u & 0x7FFFFFFFu;
  const int exp_f32 = static_cast<int>(abs_u >> 23);
  int exp_e4 = exp_f32 - 120;  // 1..15
  const uint32_t mant23 = abs_u & 0x7FFFFFu;
  // Round mant23 (23 bits) to top 3 bits (drop lower 20 bits) using RNE.
  uint32_t m3 = mant23 >> 20;
  const uint32_t rem = mant23 & 0xFFFFFu;
  const uint32_t half_bit = 0x80000u;
  if (rem > half_bit || (rem == half_bit && (m3 & 1u))) {
    ++m3;
    if (m3 == 8u) {
      m3 = 0u;
      ++exp_e4;
    }
  }
  if (exp_e4 > 15 || (exp_e4 == 15 && m3 >= 7u)) {
    return static_cast<uint8_t>(sign | 0x7Eu);
  }
  return static_cast<uint8_t>(sign | (static_cast<uint32_t>(exp_e4) << 3) | m3);
}

__device__ __forceinline__ void unpack8_h2(const uint4& u, float (&f)[8]) {
  const __half2* h = reinterpret_cast<const __half2*>(&u);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 t = __half22float2(h[i]);
    f[2 * i] = t.x;
    f[2 * i + 1] = t.y;
  }
}

__device__ __forceinline__ uint4 pack8_h2(const float (&f)[8]) {
  uint4 u;
  __half2* h = reinterpret_cast<__half2*>(&u);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    h[i] = __floats2half2_rn(f[2 * i], f[2 * i + 1]);
  }
  return u;
}

__device__ __forceinline__ float hw16_sum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 8);
  v += __shfl_xor_sync(0xffffffffu, v, 4);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  return v;
}

__device__ __forceinline__ float hw16_max(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
  return v;
}

#include "sm70_attn_mq_d128.cuh"

// ===========================================================================
// 1. Unified Split-K Grouped Multi-Query Paged Attention (D = 128)
//    - FP8 E4M3FN or FP16 paged KV cache (arbitrary strided 4D/5D views)
//    - Causal (Muse-Glimmer target verify) OR Non-Causal (DFlash2 draft)
//    - Sliding window (window_left >= 0) OR Full attention (window_left < 0)
//    - 256 threads = 16 half-warps; 16 lanes/half-warp = 16 KV tokens/tile
// ===========================================================================
template <bool kIsFp8, bool kCausal, int kRPerHw>
__global__ void __launch_bounds__(256, 2)
k_sm70_grouped_attn_d128(
    const __half* __restrict__ Q,       // [num_reqs * q_per_req, num_q_heads, 128]
    const void* __restrict__ K_cache,   // [num_blocks, block_size, num_kv_heads, 128]
    const void* __restrict__ V_cache,   // [num_blocks, block_size, num_kv_heads, 128]
    const int32_t* __restrict__ block_table,  // [num_reqs, max_blocks]
    const int32_t* __restrict__ seq_lens,     // [num_reqs]
    __half* __restrict__ Out,           // [num_reqs * q_per_req, num_q_heads, 128] (used when num_splits==1)
    float* __restrict__ PartO,          // [num_reqs * q_per_req * num_q_heads, num_splits, 128]
    float* __restrict__ PartM,          // [num_reqs * q_per_req * num_q_heads, num_splits]
    float* __restrict__ PartL,          // [num_reqs * q_per_req * num_q_heads, num_splits]
    int num_reqs,
    int q_per_req,
    int num_q_heads,
    int num_kv_heads,
    int G,
    int block_size,
    int max_blocks,
    int num_splits,
    int window_left,
    int64_t kb_s0,
    int64_t kb_s1,
    int64_t kb_s2,
    float scale_qk,
    float v_scale) {
  __shared__ float s_k[16][128];
  __shared__ float s_v[16][128];

  const int split_id = blockIdx.x;
  const int q_tile = blockIdx.y;
  const int rh = blockIdx.z;
  const int req = rh / num_kv_heads;
  const int kv_head = rh % num_kv_heads;
  if (req >= num_reqs) return;

  const int tid = threadIdx.x;
  const int hw = tid >> 4;       // 0..15 half-warp index
  const int lane16 = tid & 15;   // 0..15 dim-group (8 dims/lane) & token slot
  const int Q_TOT = q_per_req * G;
  const int BQ = 16 * kRPerHw;

  const int sl = seq_lens[req];
  const int32_t* bt_req = block_table + static_cast<int64_t>(req) * max_blocks;

  // Load this half-warp's kRPerHw query rows into FP16 registers (8 dims = 4 half2s/row).
  __half2 q_reg[kRPerHw][4];
  int q_row_idx[kRPerHw];
  int q_head_idx[kRPerHw];
  int q_start[kRPerHw];
  int q_end[kRPerHw];
  bool q_valid[kRPerHw];

  float m_acc[kRPerHw];
  float l_acc[kRPerHw];
  float o_acc[kRPerHw][8];

#pragma unroll
  for (int r = 0; r < kRPerHw; ++r) {
    const int ql = q_tile * BQ + hw * kRPerHw + r;
    m_acc[r] = -INFINITY;
    l_acc[r] = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) o_acc[r][i] = 0.0f;

    if (ql < Q_TOT && sl > 0) {
      q_valid[r] = true;
      const int q_pos = ql / G;
      const int g_idx = ql % G;
      const int qh = kv_head * G + g_idx;
      const int grow = req * q_per_req + q_pos;
      q_row_idx[r] = grow;
      q_head_idx[r] = qh;
      const int qe = kCausal ? (sl - (q_per_req - 1 - q_pos)) : sl;
      q_end[r] = (qe > 0) ? qe : 0;
      q_start[r] = (window_left >= 0) ? max(0, q_end[r] - 1 - window_left) : 0;

      const __half* qp = Q + (static_cast<int64_t>(grow) * num_q_heads + qh) * 128 + lane16 * 8;
      const uint4 qv = *reinterpret_cast<const uint4*>(qp);
      const __half2* qh2 = reinterpret_cast<const __half2*>(&qv);
      q_reg[r][0] = qh2[0];
      q_reg[r][1] = qh2[1];
      q_reg[r][2] = qh2[2];
      q_reg[r][3] = qh2[3];
    } else {
      q_valid[r] = false;
      q_row_idx[r] = 0;
      q_head_idx[r] = 0;
      q_start[r] = 0;
      q_end[r] = 0;
      q_reg[r][0] = __float2half2_rn(0.0f);
      q_reg[r][1] = __float2half2_rn(0.0f);
      q_reg[r][2] = __float2half2_rn(0.0f);
      q_reg[r][3] = __float2half2_rn(0.0f);
    }
  }

  // Union KV span across all queries in this request.
  const int earliest_end = kCausal ? max(0, sl - (q_per_req - 1)) : max(0, sl);
  const int union_start =
      (window_left >= 0) ? max(0, earliest_end - 1 - window_left) : 0;
  const int union_end = max(0, sl);
  const int union_len = max(0, union_end - union_start);

  // Split union_len across num_splits in multiples of 16 tokens.
  const int n_tiles_total = (union_len + 15) >> 4;
  const int tiles_per_split = (n_tiles_total + num_splits - 1) / num_splits;
  const int cta_t0 = union_start + split_id * tiles_per_split * 16;
  const int cta_t1 = min(union_end, cta_t0 + tiles_per_split * 16);

  if (cta_t0 < cta_t1) {
    const int tok_i = hw;     // 0..15 token inside 16-token KV tile
    const int d_blk = lane16; // 0..15 dim group (8 dims)
    const int64_t h_off = static_cast<int64_t>(kv_head) * kb_s2 + d_blk * 8;

    for (int t_base = cta_t0; t_base < cta_t1; t_base += 16) {
      const int n_valid = min(16, cta_t1 - t_base);
      const int t = t_base + tok_i;

      // Collaborative coalesced load of 16 K & V tokens (256 threads = 16 toks x 16 dim-groups).
      if (t < cta_t1) {
        const int blk_idx = t / block_size;
        const int blk_off = t - blk_idx * block_size;
        const int phys_blk = __ldg(bt_req + blk_idx);
        const int64_t elem_off =
            static_cast<int64_t>(phys_blk) * kb_s0 +
            static_cast<int64_t>(blk_off) * kb_s1 + h_off;
        if constexpr (kIsFp8) {
          const uint8_t* kp = reinterpret_cast<const uint8_t*>(K_cache) + elem_off;
          const uint8_t* vp = reinterpret_cast<const uint8_t*>(V_cache) + elem_off;
          const uint2 k_u2 = *reinterpret_cast<const uint2*>(kp);
          const uint2 v_u2 = *reinterpret_cast<const uint2*>(vp);
          const uint8_t* kb = reinterpret_cast<const uint8_t*>(&k_u2);
          const uint8_t* vb = reinterpret_cast<const uint8_t*>(&v_u2);
          float4 kf0 = make_float4(e4m3fn_to_f32(kb[0]), e4m3fn_to_f32(kb[1]),
                                   e4m3fn_to_f32(kb[2]), e4m3fn_to_f32(kb[3]));
          float4 kf1 = make_float4(e4m3fn_to_f32(kb[4]), e4m3fn_to_f32(kb[5]),
                                   e4m3fn_to_f32(kb[6]), e4m3fn_to_f32(kb[7]));
          float4 vf0 = make_float4(e4m3fn_to_f32(vb[0]), e4m3fn_to_f32(vb[1]),
                                   e4m3fn_to_f32(vb[2]), e4m3fn_to_f32(vb[3]));
          float4 vf1 = make_float4(e4m3fn_to_f32(vb[4]), e4m3fn_to_f32(vb[5]),
                                   e4m3fn_to_f32(vb[6]), e4m3fn_to_f32(vb[7]));
          *reinterpret_cast<float4*>(&s_k[tok_i][d_blk * 8]) = kf0;
          *reinterpret_cast<float4*>(&s_k[tok_i][d_blk * 8 + 4]) = kf1;
          *reinterpret_cast<float4*>(&s_v[tok_i][d_blk * 8]) = vf0;
          *reinterpret_cast<float4*>(&s_v[tok_i][d_blk * 8 + 4]) = vf1;
        } else {
          const __half* kp = reinterpret_cast<const __half*>(K_cache) + elem_off;
          const __half* vp = reinterpret_cast<const __half*>(V_cache) + elem_off;
          float kf[8], vf[8];
          unpack8_h2(*reinterpret_cast<const uint4*>(kp), kf);
          unpack8_h2(*reinterpret_cast<const uint4*>(vp), vf);
          *reinterpret_cast<float4*>(&s_k[tok_i][d_blk * 8]) =
              make_float4(kf[0], kf[1], kf[2], kf[3]);
          *reinterpret_cast<float4*>(&s_k[tok_i][d_blk * 8 + 4]) =
              make_float4(kf[4], kf[5], kf[6], kf[7]);
          *reinterpret_cast<float4*>(&s_v[tok_i][d_blk * 8]) =
              make_float4(vf[0], vf[1], vf[2], vf[3]);
          *reinterpret_cast<float4*>(&s_v[tok_i][d_blk * 8 + 4]) =
              make_float4(vf[4], vf[5], vf[6], vf[7]);
        }
      }
      __syncthreads();

      // Phase A: Compute QK scores; lane16 stores score for KV token k == lane16.
      float s_my[kRPerHw];
#pragma unroll
      for (int r = 0; r < kRPerHw; ++r) s_my[r] = -INFINITY;

      for (int k = 0; k < n_valid; ++k) {
        const float4 kv0 = *reinterpret_cast<const float4*>(&s_k[k][lane16 * 8]);
        const float4 kv1 = *reinterpret_cast<const float4*>(&s_k[k][lane16 * 8 + 4]);
        const int tk = t_base + k;
#pragma unroll
        for (int r = 0; r < kRPerHw; ++r) {
          const float2 q0 = __half22float2(q_reg[r][0]);
          const float2 q1 = __half22float2(q_reg[r][1]);
          const float2 q2 = __half22float2(q_reg[r][2]);
          const float2 q3 = __half22float2(q_reg[r][3]);
          float dot = fmaf(q0.x, kv0.x, fmaf(q0.y, kv0.y, fmaf(q1.x, kv0.z, q1.y * kv0.w)));
          dot = fmaf(q2.x, kv1.x, fmaf(q2.y, kv1.y, fmaf(q3.x, kv1.z, fmaf(q3.y, kv1.w, dot))));
          dot = hw16_sum(dot) * scale_qk;
          if (lane16 == k) {
            if (q_valid[r] && tk >= q_start[r] && tk < q_end[r]) {
              s_my[r] = dot;
            }
          }
        }
      }

      // Phase B: Online softmax update once per 16 KV tokens (16x fewer rescales).
      float p_my[kRPerHw];
      bool any_active = false;
#pragma unroll
      for (int r = 0; r < kRPerHw; ++r) {
        const float m_tile = hw16_max(s_my[r]);
        if (m_tile > -1e30f) {
          any_active = true;
          const float m_new = fmaxf(m_acc[r], m_tile);
          const float alpha = (l_acc[r] > 0.0f) ? expf(m_acc[r] - m_new) : 0.0f;
          const float p = (s_my[r] > -1e30f) ? expf(s_my[r] - m_new) : 0.0f;
          p_my[r] = p;
          const float l_tile = hw16_sum(p);
          l_acc[r] = l_acc[r] * alpha + l_tile;
          m_acc[r] = m_new;
#pragma unroll
          for (int i = 0; i < 8; ++i) o_acc[r][i] *= alpha;
        } else {
          p_my[r] = 0.0f;
        }
      }

      // Phase C: V accumulation sharing s_v[k] load across all kRPerHw Q rows.
      if (any_active) {
        for (int k = 0; k < n_valid; ++k) {
          const float4 vv0 = *reinterpret_cast<const float4*>(&s_v[k][lane16 * 8]);
          const float4 vv1 = *reinterpret_cast<const float4*>(&s_v[k][lane16 * 8 + 4]);
#pragma unroll
          for (int r = 0; r < kRPerHw; ++r) {
            const float pk = __shfl_sync(0xffffffffu, p_my[r], k, 16);
            o_acc[r][0] = fmaf(pk, vv0.x, o_acc[r][0]);
            o_acc[r][1] = fmaf(pk, vv0.y, o_acc[r][1]);
            o_acc[r][2] = fmaf(pk, vv0.z, o_acc[r][2]);
            o_acc[r][3] = fmaf(pk, vv0.w, o_acc[r][3]);
            o_acc[r][4] = fmaf(pk, vv1.x, o_acc[r][4]);
            o_acc[r][5] = fmaf(pk, vv1.y, o_acc[r][5]);
            o_acc[r][6] = fmaf(pk, vv1.z, o_acc[r][6]);
            o_acc[r][7] = fmaf(pk, vv1.w, o_acc[r][7]);
          }
        }
      }
      __syncthreads();
    }
  }

  // Epilogue: direct write when num_splits==1, else partial split-K store.
#pragma unroll
  for (int r = 0; r < kRPerHw; ++r) {
    const int ql = q_tile * BQ + hw * kRPerHw + r;
    if (ql >= Q_TOT) continue;
    const int q_pos = ql / G;
    const int g_idx = ql % G;
    const int qh = kv_head * G + g_idx;
    const int grow = req * q_per_req + q_pos;
    const int64_t row_head = static_cast<int64_t>(grow) * num_q_heads + qh;

    if (num_splits == 1) {
      const float inv_l = (l_acc[r] > 0.0f) ? (v_scale / l_acc[r]) : 0.0f;
      float out_f[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) out_f[i] = o_acc[r][i] * inv_l;
      __half* op = Out + row_head * 128 + lane16 * 8;
      *reinterpret_cast<uint4*>(op) = pack8_h2(out_f);
    } else {
      const int64_t sp_idx = row_head * num_splits + split_id;
      if (lane16 == 0) {
        PartM[sp_idx] = m_acc[r];
        PartL[sp_idx] = l_acc[r];
      }
      float* pop = PartO + sp_idx * 128 + lane16 * 8;
      *reinterpret_cast<float4*>(pop) = make_float4(
          o_acc[r][0] * v_scale, o_acc[r][1] * v_scale,
          o_acc[r][2] * v_scale, o_acc[r][3] * v_scale);
      *reinterpret_cast<float4*>(pop + 4) = make_float4(
          o_acc[r][4] * v_scale, o_acc[r][5] * v_scale,
          o_acc[r][6] * v_scale, o_acc[r][7] * v_scale);
    }
  }
}

__global__ void __launch_bounds__(128, 4)
k_sm70_splitk_reduce_d128(
    const float* __restrict__ PartO,  // [total_row_heads, num_splits, 128]
    const float* __restrict__ PartM,  // [total_row_heads, num_splits]
    const float* __restrict__ PartL,  // [total_row_heads, num_splits]
    __half* __restrict__ Out,         // [total_row_heads, 128]
    int num_splits) {
  const int64_t rh = blockIdx.x;
  const int d = threadIdx.x;  // 0..127

  const float* pm = PartM + rh * num_splits;
  const float* pl = PartL + rh * num_splits;
  const float* po = PartO + rh * num_splits * 128 + d;

  float m_max = -INFINITY;
  for (int s = 0; s < num_splits; ++s) {
    const float ls = pl[s];
    if (ls > 0.0f) {
      m_max = fmaxf(m_max, pm[s]);
    }
  }
  if (!(m_max > -1e30f)) {
    Out[rh * 128 + d] = __float2half_rn(0.0f);
    return;
  }

  float l_tot = 0.0f;
  float o_tot = 0.0f;
  for (int s = 0; s < num_splits; ++s) {
    const float ls = pl[s];
    if (ls > 0.0f) {
      const float w = expf(pm[s] - m_max);
      l_tot = fmaf(ls, w, l_tot);
      o_tot = fmaf(po[static_cast<int64_t>(s) * 128], w, o_tot);
    }
  }
  const float val = (l_tot > 0.0f) ? (o_tot / l_tot) : 0.0f;
  Out[rh * 128 + d] = __float2half_rn(val);
}

void sm70_grouped_attn_d128_op(
    const torch::Tensor& q,             // [num_reqs * q_per_req, num_q_heads, 128] fp16
    const torch::Tensor& k_cache,       // [num_blocks, block_size, num_kv_heads, 128] u8 or fp16
    const torch::Tensor& v_cache,       // [num_blocks, block_size, num_kv_heads, 128] u8 or fp16
    const torch::Tensor& block_table,   // [num_reqs, max_blocks] int32
    const torch::Tensor& seq_lens,      // [num_reqs] int32
    torch::Tensor& out,                 // [num_reqs * q_per_req, num_q_heads, 128] fp16
    torch::Tensor& part_o,              // workspace fp32
    torch::Tensor& part_m,              // workspace fp32
    torch::Tensor& part_l,              // workspace fp32
    int64_t q_per_req,
    int64_t window_left,
    bool causal,
    double softmax_scale,
    double k_scale,
    double v_scale,
    int64_t num_splits) {
  TORCH_CHECK(q.is_cuda() && q.dtype() == torch::kFloat16 && q.is_contiguous() && q.dim() == 3);
  TORCH_CHECK(q.size(2) == 128, "sm70_grouped_attn_d128 requires head_dim == 128");
  TORCH_CHECK(out.is_cuda() && out.dtype() == torch::kFloat16 && out.is_contiguous() && out.sizes() == q.sizes());
  TORCH_CHECK(k_cache.is_cuda() && v_cache.is_cuda() && k_cache.dim() == 4 && v_cache.dim() == 4);
  TORCH_CHECK(k_cache.stride(3) == 1 && v_cache.stride(3) == 1, "KV cache last dim must be contiguous");
  TORCH_CHECK(block_table.is_cuda() && block_table.dtype() == torch::kInt32 && block_table.is_contiguous());
  TORCH_CHECK(seq_lens.is_cuda() && seq_lens.dtype() == torch::kInt32 && seq_lens.is_contiguous());

  const int num_reqs = static_cast<int>(seq_lens.size(0));
  const int num_q_heads = static_cast<int>(q.size(1));
  const int num_kv_heads = static_cast<int>(k_cache.size(2));
  const int block_size = static_cast<int>(k_cache.size(1));
  const int max_blocks = static_cast<int>(block_table.size(1));
  TORCH_CHECK(q.size(0) == num_reqs * q_per_req);
  TORCH_CHECK(num_q_heads % num_kv_heads == 0);
  const int G = num_q_heads / num_kv_heads;
  if (num_reqs == 0 || q_per_req == 0) return;

  const bool is_fp8 = (k_cache.dtype() == torch::kUInt8 || k_cache.dtype() == torch::kFloat8_e4m3fn);
  TORCH_CHECK(is_fp8 || k_cache.dtype() == torch::kFloat16, "Unsupported KV cache dtype");
  const int splits = std::max<int>(1, static_cast<int>(num_splits));
  const int64_t total_rh = static_cast<int64_t>(num_reqs) * q_per_req * num_q_heads;
  if (splits > 1) {
    TORCH_CHECK(part_o.numel() >= total_rh * splits * 128, "part_o workspace too small");
    TORCH_CHECK(part_m.numel() >= total_rh * splits, "part_m workspace too small");
    TORCH_CHECK(part_l.numel() >= total_rh * splits, "part_l workspace too small");
  }

  const at::cuda::OptionalCUDAGuard guard(q.device());
  cudaStream_t st = at::cuda::getCurrentCUDAStream();

  const __half* Qp = reinterpret_cast<const __half*>(q.data_ptr<at::Half>());
  const void* Kp = k_cache.data_ptr();
  const void* Vp = v_cache.data_ptr();
  __half* Op = reinterpret_cast<__half*>(out.data_ptr<at::Half>());
  float* POp = (splits > 1) ? part_o.data_ptr<float>() : nullptr;
  float* PMp = (splits > 1) ? part_m.data_ptr<float>() : nullptr;
  float* PLp = (splits > 1) ? part_l.data_ptr<float>() : nullptr;

  const float scale_qk = static_cast<float>(softmax_scale * (is_fp8 ? k_scale : 1.0));
  const float v_sc = static_cast<float>(is_fp8 ? v_scale : 1.0);
  const int Q_TOT = static_cast<int>(q_per_req) * G;
  const int64_t kb_s0 = k_cache.stride(0);
  const int64_t kb_s1 = k_cache.stride(1);
  const int64_t kb_s2 = k_cache.stride(2);

  // Fast Volta Tensor-Core HMMA.884 FP8 E4M3FN attention (ported from Q27B attn_mq.cu)!
  if (is_fp8 && block_size >= 16) {
    const float sl2 = static_cast<float>(softmax_scale * k_scale * 256.0 * attnmq128::kLog2E);
    const float vsc_mq = static_cast<float>(v_scale * 256.0);
    const uint8_t* Kpu = reinterpret_cast<const uint8_t*>(Kp);
    const uint8_t* Vpu = reinterpret_cast<const uint8_t*>(Vp);
    auto launch_mq = [&](auto causal_tag) {
      constexpr bool C = decltype(causal_tag)::value;
      if (Q_TOT <= 8) {
        dim3 grid(splits, 1, num_reqs * num_kv_heads);
        attnmq128::k_sm70_attn_mq_fp8_d128<1, C><<<grid, attnmq128::NT, 0, st>>>(
            Qp, Kpu, Vpu, block_table.data_ptr<int32_t>(), seq_lens.data_ptr<int32_t>(),
            Op, POp, PMp, PLp, num_reqs, (int)q_per_req, num_q_heads, num_kv_heads, G,
            block_size, max_blocks, splits, (int)window_left, kb_s0, kb_s1, kb_s2, sl2, vsc_mq);
      } else if (Q_TOT <= 16) {
        dim3 grid(splits, 1, num_reqs * num_kv_heads);
        attnmq128::k_sm70_attn_mq_fp8_d128<2, C><<<grid, attnmq128::NT, 0, st>>>(
            Qp, Kpu, Vpu, block_table.data_ptr<int32_t>(), seq_lens.data_ptr<int32_t>(),
            Op, POp, PMp, PLp, num_reqs, (int)q_per_req, num_q_heads, num_kv_heads, G,
            block_size, max_blocks, splits, (int)window_left, kb_s0, kb_s1, kb_s2, sl2, vsc_mq);
      } else {
        const int n_qtiles = (Q_TOT + 31) / 32;
        dim3 grid(splits, n_qtiles, num_reqs * num_kv_heads);
        attnmq128::k_sm70_attn_mq_fp8_d128<4, C><<<grid, attnmq128::NT, 0, st>>>(
            Qp, Kpu, Vpu, block_table.data_ptr<int32_t>(), seq_lens.data_ptr<int32_t>(),
            Op, POp, PMp, PLp, num_reqs, (int)q_per_req, num_q_heads, num_kv_heads, G,
            block_size, max_blocks, splits, (int)window_left, kb_s0, kb_s1, kb_s2, sl2, vsc_mq);
      }
    };
    if (causal) launch_mq(std::true_type{});
    else launch_mq(std::false_type{});

    if (splits > 1) {
      k_sm70_splitk_reduce_d128<<<static_cast<unsigned>(total_rh), 128, 0, st>>>(
          POp, PMp, PLp, Op, splits);
    }
    return;
  }

  auto launch = [&](auto fp8_tag, auto causal_tag) {
    constexpr bool F = decltype(fp8_tag)::value;
    constexpr bool C = decltype(causal_tag)::value;
    if (Q_TOT <= 16) {
      dim3 grid(splits, 1, num_reqs * num_kv_heads);
      k_sm70_grouped_attn_d128<F, C, 1><<<grid, 256, 0, st>>>(
          Qp, Kp, Vp, block_table.data_ptr<int32_t>(), seq_lens.data_ptr<int32_t>(),
          Op, POp, PMp, PLp, num_reqs, (int)q_per_req, num_q_heads, num_kv_heads, G,
          block_size, max_blocks, splits, (int)window_left, kb_s0, kb_s1, kb_s2, scale_qk, v_sc);
    } else if (Q_TOT <= 32) {
      dim3 grid(splits, 1, num_reqs * num_kv_heads);
      k_sm70_grouped_attn_d128<F, C, 2><<<grid, 256, 0, st>>>(
          Qp, Kp, Vp, block_table.data_ptr<int32_t>(), seq_lens.data_ptr<int32_t>(),
          Op, POp, PMp, PLp, num_reqs, (int)q_per_req, num_q_heads, num_kv_heads, G,
          block_size, max_blocks, splits, (int)window_left, kb_s0, kb_s1, kb_s2, scale_qk, v_sc);
    } else {
      const int n_qtiles = (Q_TOT + 63) / 64;
      dim3 grid(splits, n_qtiles, num_reqs * num_kv_heads);
      k_sm70_grouped_attn_d128<F, C, 4><<<grid, 256, 0, st>>>(
          Qp, Kp, Vp, block_table.data_ptr<int32_t>(), seq_lens.data_ptr<int32_t>(),
          Op, POp, PMp, PLp, num_reqs, (int)q_per_req, num_q_heads, num_kv_heads, G,
          block_size, max_blocks, splits, (int)window_left, kb_s0, kb_s1, kb_s2, scale_qk, v_sc);
    }
  };

  if (is_fp8 && causal) {
    launch(std::true_type{}, std::true_type{});
  } else if (is_fp8 && !causal) {
    launch(std::true_type{}, std::false_type{});
  } else if (!is_fp8 && causal) {
    launch(std::false_type{}, std::true_type{});
  } else {
    launch(std::false_type{}, std::false_type{});
  }

  if (splits > 1) {
    k_sm70_splitk_reduce_d128<<<static_cast<unsigned>(total_rh), 128, 0, st>>>(
        POp, PMp, PLp, Op, splits);
  }
}

// ===========================================================================
// 2. Native SM70 GemmaRMSNorm / Standard / Weightless RMSNorm (FP32 accum)
// ===========================================================================
__device__ __forceinline__ float bsum_warps(float v, float* sm, int n_warps) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
#pragma unroll
  for (int o = 16; o >= 1; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  if (lane == 0) sm[warp] = v;
  __syncthreads();
  if (warp == 0) {
    float tot = (lane < n_warps) ? sm[lane] : 0.0f;
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, o);
    if (lane == 0) sm[0] = tot;
  }
  __syncthreads();
  return sm[0];
}

template <typename WeightT, bool kHasWeight, bool kAddOne>
__global__ void __launch_bounds__(832, 1)
k_sm70_rmsnorm_h6656(
    const __half* __restrict__ X,
    const WeightT* __restrict__ W,
    __half* __restrict__ Y,
    float eps) {
  constexpr int kNV = 6656 / 8;  // 832 threads = 26 warps
  __shared__ float sm[32];
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const size_t pack = static_cast<size_t>(row) * kNV + tid;

  float xf[8];
  unpack8_h2(reinterpret_cast<const uint4*>(X)[pack], xf);
  float ss = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) ss = fmaf(xf[i], xf[i], ss);
  const float inv = rsqrtf(bsum_warps(ss, sm, 26) * (1.0f / 6656.0f) + eps);

  float yf[8];
  if constexpr (kHasWeight) {
    float wf[8];
    if constexpr (std::is_same_v<WeightT, float>) {
      const float4 w0 = __ldg(reinterpret_cast<const float4*>(W) + tid * 2);
      const float4 w1 = __ldg(reinterpret_cast<const float4*>(W) + tid * 2 + 1);
      wf[0] = w0.x; wf[1] = w0.y; wf[2] = w0.z; wf[3] = w0.w;
      wf[4] = w1.x; wf[5] = w1.y; wf[6] = w1.z; wf[7] = w1.w;
    } else {
      unpack8_h2(__ldg(reinterpret_cast<const uint4*>(W) + tid), wf);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float scale = kAddOne ? (1.0f + wf[i]) : wf[i];
      yf[i] = (xf[i] * inv) * scale;
    }
  } else {
#pragma unroll
    for (int i = 0; i < 8; ++i) yf[i] = xf[i] * inv;
  }
  reinterpret_cast<uint4*>(Y)[pack] = pack8_h2(yf);
}

template <typename WeightT, bool kHasWeight, bool kAddOne>
__global__ void __launch_bounds__(256, 4)
k_sm70_rmsnorm_generic(
    const __half* __restrict__ X,
    const WeightT* __restrict__ W,
    __half* __restrict__ Y,
    int H,
    float eps) {
  __shared__ float sm[32];
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int n_vec = H >> 3;
  const uint4* x_row = reinterpret_cast<const uint4*>(X) + static_cast<size_t>(row) * n_vec;
  uint4* y_row = reinterpret_cast<uint4*>(Y) + static_cast<size_t>(row) * n_vec;

  float ss = 0.0f;
  for (int v = tid; v < n_vec; v += 256) {
    float xf[8];
    unpack8_h2(x_row[v], xf);
#pragma unroll
    for (int i = 0; i < 8; ++i) ss = fmaf(xf[i], xf[i], ss);
  }
  const float inv = rsqrtf(bsum_warps(ss, sm, 8) / static_cast<float>(H) + eps);

  for (int v = tid; v < n_vec; v += 256) {
    float xf[8];
    unpack8_h2(x_row[v], xf);
    float yf[8];
    if constexpr (kHasWeight) {
      float wf[8];
      if constexpr (std::is_same_v<WeightT, float>) {
        const float4 w0 = __ldg(reinterpret_cast<const float4*>(W) + v * 2);
        const float4 w1 = __ldg(reinterpret_cast<const float4*>(W) + v * 2 + 1);
        wf[0] = w0.x; wf[1] = w0.y; wf[2] = w0.z; wf[3] = w0.w;
        wf[4] = w1.x; wf[5] = w1.y; wf[6] = w1.z; wf[7] = w1.w;
      } else {
        unpack8_h2(__ldg(reinterpret_cast<const uint4*>(W) + v), wf);
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float scale = kAddOne ? (1.0f + wf[i]) : wf[i];
        yf[i] = (xf[i] * inv) * scale;
      }
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) yf[i] = xf[i] * inv;
    }
    y_row[v] = pack8_h2(yf);
  }
}

void sm70_gemma_rmsnorm_op(
    const torch::Tensor& x,
    const c10::optional<torch::Tensor>& weight_opt,
    torch::Tensor& out,
    double eps,
    bool add_one) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kFloat16 && x.is_contiguous());
  TORCH_CHECK(out.is_cuda() && out.dtype() == torch::kFloat16 && out.is_contiguous());
  const int64_t H = x.size(-1);
  const int64_t M = x.numel() / H;
  TORCH_CHECK((H % 8) == 0 && out.numel() == x.numel());
  if (M == 0) return;

  const at::cuda::OptionalCUDAGuard guard(x.device());
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const __half* Xp = reinterpret_cast<const __half*>(x.data_ptr<at::Half>());
  __half* Yp = reinterpret_cast<__half*>(out.data_ptr<at::Half>());
  const float epsf = static_cast<float>(eps);

  if (!weight_opt.has_value() || !weight_opt->defined()) {
    if (H == 6656) {
      k_sm70_rmsnorm_h6656<float, false, false><<<(unsigned)M, 832, 0, st>>>(Xp, nullptr, Yp, epsf);
    } else {
      k_sm70_rmsnorm_generic<float, false, false><<<(unsigned)M, 256, 0, st>>>(Xp, nullptr, Yp, (int)H, epsf);
    }
    return;
  }
  const torch::Tensor& w = *weight_opt;
  TORCH_CHECK(w.is_cuda() && w.is_contiguous() && w.numel() == H);
  if (w.dtype() == torch::kFloat32) {
    const float* Wp = w.data_ptr<float>();
    if (H == 6656) {
      if (add_one) k_sm70_rmsnorm_h6656<float, true, true><<<(unsigned)M, 832, 0, st>>>(Xp, Wp, Yp, epsf);
      else         k_sm70_rmsnorm_h6656<float, true, false><<<(unsigned)M, 832, 0, st>>>(Xp, Wp, Yp, epsf);
    } else {
      if (add_one) k_sm70_rmsnorm_generic<float, true, true><<<(unsigned)M, 256, 0, st>>>(Xp, Wp, Yp, (int)H, epsf);
      else         k_sm70_rmsnorm_generic<float, true, false><<<(unsigned)M, 256, 0, st>>>(Xp, Wp, Yp, (int)H, epsf);
    }
  } else {
    TORCH_CHECK(w.dtype() == torch::kFloat16);
    const __half* Wp = reinterpret_cast<const __half*>(w.data_ptr<at::Half>());
    if (H == 6656) {
      if (add_one) k_sm70_rmsnorm_h6656<__half, true, true><<<(unsigned)M, 832, 0, st>>>(Xp, Wp, Yp, epsf);
      else         k_sm70_rmsnorm_h6656<__half, true, false><<<(unsigned)M, 832, 0, st>>>(Xp, Wp, Yp, epsf);
    } else {
      if (add_one) k_sm70_rmsnorm_generic<__half, true, true><<<(unsigned)M, 256, 0, st>>>(Xp, Wp, Yp, (int)H, epsf);
      else         k_sm70_rmsnorm_generic<__half, true, false><<<(unsigned)M, 256, 0, st>>>(Xp, Wp, Yp, (int)H, epsf);
    }
  }
}

// ===========================================================================
// 3. Fused TP4 DirectPush All-Reduce + Gemma2 Sandwich Norm (H = 6656, M<=64)
//    + Local Sandwich Norm (H = 6656, arbitrary M)
//    1 kernel replaces: NCCL AllReduce + post_norm(1+w) + res_add + pre_norm!
// ===========================================================================
constexpr int kSwNRank = 4;
constexpr int kSwHidden = 6656;
constexpr int kSwMaxM = 64;
constexpr int kSwNV = kSwHidden / 8;                              // 832 threads (26 warps)
constexpr int kSwQuarter = kSwNV / 4;                             // 208 uint4s/quarter
constexpr int kSwNWarps = 26;
constexpr size_t kSwStrideV4 = static_cast<size_t>(kSwMaxM) * kSwNV;
constexpr size_t kSwChanBytes = kSwStrideV4 * sizeof(uint4);      // 851,968 B
constexpr size_t kSwSlotBytes = static_cast<size_t>(kSwNRank) * kSwChanBytes;
constexpr size_t kSwBufBytes = 2 * kSwSlotBytes;                  // 6,815,744 B (6.5 MiB)
constexpr uint32_t kSwSent16 = 0x7F7Fu;
constexpr uint32_t kSwSent32 = 0x7F7F7F7Fu;
constexpr uint32_t kSwSanit16 = 0x7E00u;
constexpr unsigned long long kSwTrapNs = 5000000000ull;

struct SwDevState {
  uint64_t epoch;
  uint32_t done;
};

struct SwContext {
  uint64_t peers[kSwNRank];
  SwDevState* state;
  int rank;
};

static SwContext g_sw_ctx = {{0, 0, 0, 0}, nullptr, -1};
static void* g_sw_local_buf = nullptr;
static bool g_sw_ready = false;

__device__ __forceinline__ unsigned long long sw_gtime() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

__device__ __forceinline__ uint64_t sw_ld_epoch(const SwDevState* st) {
  uint64_t v;
  asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(&st->epoch) : "memory");
  return v;
}

__device__ __forceinline__ void sw_advance_epoch_last_cta(
    SwDevState* st, uint64_t ep, uint32_t n_ctas) {
  unsigned old;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
               : "=r"(old) : "l"(&st->done), "r"(1u) : "memory");
  if (old == n_ctas - 1u) {
    asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(&st->done), "r"(0u) : "memory");
    asm volatile("st.release.gpu.global.u64 [%0], %1;" :: "l"(&st->epoch), "l"(ep + 1ull) : "memory");
  }
}

__device__ __forceinline__ uint32_t sw_sanitize_h2(uint32_t u) {
  if ((u & 0xFFFFu) == kSwSent16) u = (u & 0xFFFF0000u) | kSwSanit16;
  if ((u >> 16) == kSwSent16) u = (u & 0x0000FFFFu) | (kSwSanit16 << 16);
  return u;
}

__device__ __forceinline__ uint4 sw_sanitize_u4(uint4 v) {
  v.x = sw_sanitize_h2(v.x);
  v.y = sw_sanitize_h2(v.y);
  v.z = sw_sanitize_h2(v.z);
  v.w = sw_sanitize_h2(v.w);
  return v;
}

__device__ __forceinline__ bool sw_has_sent_h2(uint32_t u) {
  return ((u & 0xFFFFu) == kSwSent16) || ((u >> 16) == kSwSent16);
}

__device__ __forceinline__ bool sw_has_sent_u4(const uint4& v) {
  return sw_has_sent_h2(v.x) || sw_has_sent_h2(v.y) ||
         sw_has_sent_h2(v.z) || sw_has_sent_h2(v.w);
}

__device__ __forceinline__ void sw_st_vol_v4(void* p, const uint4& v) {
  asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};"
               :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

__device__ __forceinline__ uint4 sw_ld_vol_v4(const void* p) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
  return v;
}

template <typename WPostT, typename WPreT, bool kPreAddOne, int kRank>
__global__ void __launch_bounds__(kSwNV, 1)
k_sm70_tp4_sandwich_h6656(
    SwContext ctx,
    const __half* __restrict__ partial,
    const __half* __restrict__ res_in,
    const WPostT* __restrict__ w_post,
    const WPreT* __restrict__ w_pre,
    __half* __restrict__ res_out,
    __half* __restrict__ norm_out,
    float eps_post,
    float eps_pre,
    int M) {
  __shared__ uint64_t s_ep;
  __shared__ float sm[32];
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const size_t pack = static_cast<size_t>(row) * kSwNV + tid;
  const int owner = tid / kSwQuarter;  // 0..3 (208 uint4s each)

  if (tid == 0) s_ep = sw_ld_epoch(ctx.state);
  __syncthreads();
  const uint64_t ep = s_ep;
  const size_t slot_off = static_cast<size_t>(ep & 1ull) * kSwSlotBytes;

  uint4 own = sw_sanitize_u4(reinterpret_cast<const uint4*>(partial)[pack]);

  // Phase 1: push partial to quarter owner over NVLink.
  if (owner != kRank) {
    char* dst = reinterpret_cast<char*>(static_cast<uintptr_t>(ctx.peers[owner])) +
                slot_off + static_cast<size_t>(kRank) * kSwChanBytes;
    sw_st_vol_v4(dst + pack * sizeof(uint4), own);
  }

  // Overlap local HBM reads (residual + w_post + w_pre) with NVLink transit.
  float rf[8], wp[8], wq[8];
  unpack8_h2(reinterpret_cast<const uint4*>(res_in)[pack], rf);
  if constexpr (std::is_same_v<WPostT, float>) {
    const float4 a = __ldg(reinterpret_cast<const float4*>(w_post) + tid * 2);
    const float4 b = __ldg(reinterpret_cast<const float4*>(w_post) + tid * 2 + 1);
    wp[0] = a.x; wp[1] = a.y; wp[2] = a.z; wp[3] = a.w;
    wp[4] = b.x; wp[5] = b.y; wp[6] = b.z; wp[7] = b.w;
  } else {
    unpack8_h2(__ldg(reinterpret_cast<const uint4*>(w_post) + tid), wp);
  }
  if constexpr (std::is_same_v<WPreT, float>) {
    const float4 a = __ldg(reinterpret_cast<const float4*>(w_pre) + tid * 2);
    const float4 b = __ldg(reinterpret_cast<const float4*>(w_pre) + tid * 2 + 1);
    wq[0] = a.x; wq[1] = a.y; wq[2] = a.z; wq[3] = a.w;
    wq[4] = b.x; wq[5] = b.y; wq[6] = b.z; wq[7] = b.w;
  } else {
    unpack8_h2(__ldg(reinterpret_cast<const uint4*>(w_pre) + tid), wq);
  }

  char* local = reinterpret_cast<char*>(static_cast<uintptr_t>(ctx.peers[kRank])) + slot_off;
  const uint4 sent = make_uint4(kSwSent32, kSwSent32, kSwSent32, kSwSent32);

  float sumf[8];
  if (owner == kRank) {
    uint4 pvs[kSwNRank];
    pvs[kRank] = own;
    uint32_t arrived = (1u << kRank);
    const unsigned long long t0 = sw_gtime();
    while (arrived != 0xFu) {
      if (sw_gtime() - t0 > kSwTrapNs) __trap();
#pragma unroll
      for (int p = 0; p < kSwNRank; ++p) {
        if (p != kRank && !(arrived & (1u << p))) {
          uint4 v = sw_ld_vol_v4(
              local + static_cast<size_t>(p) * kSwChanBytes + pack * sizeof(uint4));
          if (!sw_has_sent_u4(v)) {
            pvs[p] = v;
            arrived |= (1u << p);
          }
        }
      }
    }
    // Exact rank-ordered FP32 reduction + FP16 broadcast so all 4 ranks stay bit-identical.
    float pf[8];
    unpack8_h2(pvs[0], sumf);
#pragma unroll
    for (int p = 1; p < kSwNRank; ++p) {
      unpack8_h2(pvs[p], pf);
#pragma unroll
      for (int i = 0; i < 8; ++i) sumf[i] += pf[i];
    }
    const uint4 pub = sw_sanitize_u4(pack8_h2(sumf));
    unpack8_h2(pub, sumf);
#pragma unroll
    for (int p = 0; p < kSwNRank; ++p) {
      if (p != kRank) {
        char* dst = reinterpret_cast<char*>(static_cast<uintptr_t>(ctx.peers[p])) +
                    slot_off + static_cast<size_t>(p) * kSwChanBytes;
        sw_st_vol_v4(dst + pack * sizeof(uint4), pub);
      }
    }
#pragma unroll
    for (int p = 0; p < kSwNRank; ++p) {
      if (p != kRank) {
        sw_st_vol_v4(local + static_cast<size_t>(p) * kSwChanBytes + pack * sizeof(uint4), sent);
      }
    }
  } else {
    void* src_p = local + static_cast<size_t>(kRank) * kSwChanBytes + pack * sizeof(uint4);
    uint4 pub = sw_ld_vol_v4(src_p);
    if (sw_has_sent_u4(pub)) {
      const unsigned long long t0 = sw_gtime();
      do {
        if (sw_gtime() - t0 > kSwTrapNs) __trap();
        pub = sw_ld_vol_v4(src_p);
      } while (sw_has_sent_u4(pub));
    }
    sw_st_vol_v4(src_p, sent);
    unpack8_h2(pub, sumf);
  }

  // Stage 1: post_norm(AR_sum) using Gemma (1 + w_post) in FP32.
  float ss1 = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) ss1 = fmaf(sumf[i], sumf[i], ss1);
  const float inv1 = rsqrtf(bsum_warps(ss1, sm, kSwNWarps) * (1.0f / 6656.0f) + eps_post);

  // Add post-normed branch to residual (round post-normed to FP16 to match exact HF/vLLM order).
  float post_f[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) post_f[i] = (sumf[i] * inv1) * (1.0f + wp[i]);
  const uint4 post_h = pack8_h2(post_f);
  unpack8_h2(post_h, post_f);

  float new_res[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) new_res[i] = rf[i] + post_f[i];
  const uint4 res_h = pack8_h2(new_res);
  reinterpret_cast<uint4*>(res_out)[pack] = res_h;
  unpack8_h2(res_h, new_res);

  // Stage 2: pre_norm(new_res) using (1 + w_pre) or w_pre (final norm).
  float ss2 = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) ss2 = fmaf(new_res[i], new_res[i], ss2);
  const float inv2 = rsqrtf(bsum_warps(ss2, sm, kSwNWarps) * (1.0f / 6656.0f) + eps_pre);

  float out_f[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float sc = kPreAddOne ? (1.0f + wq[i]) : wq[i];
    out_f[i] = (new_res[i] * inv2) * sc;
  }
  reinterpret_cast<uint4*>(norm_out)[pack] = pack8_h2(out_f);

  __syncthreads();
  if (tid == 0) sw_advance_epoch_last_cta(ctx.state, ep, static_cast<uint32_t>(M));
}

template <typename WPostT, typename WPreT, bool kPreAddOne>
__global__ void __launch_bounds__(kSwNV, 1)
k_sm70_local_sandwich_h6656(
    const __half* __restrict__ branch_in,
    const __half* __restrict__ res_in,
    const WPostT* __restrict__ w_post,
    const WPreT* __restrict__ w_pre,
    __half* __restrict__ res_out,
    __half* __restrict__ norm_out,
    float eps_post,
    float eps_pre) {
  __shared__ float sm[32];
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const size_t pack = static_cast<size_t>(row) * kSwNV + tid;

  float bf[8], rf[8], wp[8], wq[8];
  unpack8_h2(reinterpret_cast<const uint4*>(branch_in)[pack], bf);
  unpack8_h2(reinterpret_cast<const uint4*>(res_in)[pack], rf);
  if constexpr (std::is_same_v<WPostT, float>) {
    const float4 a = __ldg(reinterpret_cast<const float4*>(w_post) + tid * 2);
    const float4 b = __ldg(reinterpret_cast<const float4*>(w_post) + tid * 2 + 1);
    wp[0] = a.x; wp[1] = a.y; wp[2] = a.z; wp[3] = a.w;
    wp[4] = b.x; wp[5] = b.y; wp[6] = b.z; wp[7] = b.w;
  } else {
    unpack8_h2(__ldg(reinterpret_cast<const uint4*>(w_post) + tid), wp);
  }
  if constexpr (std::is_same_v<WPreT, float>) {
    const float4 a = __ldg(reinterpret_cast<const float4*>(w_pre) + tid * 2);
    const float4 b = __ldg(reinterpret_cast<const float4*>(w_pre) + tid * 2 + 1);
    wq[0] = a.x; wq[1] = a.y; wq[2] = a.z; wq[3] = a.w;
    wq[4] = b.x; wq[5] = b.y; wq[6] = b.z; wq[7] = b.w;
  } else {
    unpack8_h2(__ldg(reinterpret_cast<const uint4*>(w_pre) + tid), wq);
  }

  float ss1 = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) ss1 = fmaf(bf[i], bf[i], ss1);
  const float inv1 = rsqrtf(bsum_warps(ss1, sm, kSwNWarps) * (1.0f / 6656.0f) + eps_post);

  float post_f[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) post_f[i] = (bf[i] * inv1) * (1.0f + wp[i]);
  const uint4 post_h = pack8_h2(post_f);
  unpack8_h2(post_h, post_f);

  float new_res[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) new_res[i] = rf[i] + post_f[i];
  const uint4 res_h = pack8_h2(new_res);
  reinterpret_cast<uint4*>(res_out)[pack] = res_h;
  unpack8_h2(res_h, new_res);

  float ss2 = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) ss2 = fmaf(new_res[i], new_res[i], ss2);
  const float inv2 = rsqrtf(bsum_warps(ss2, sm, kSwNWarps) * (1.0f / 6656.0f) + eps_pre);

  float out_f[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float sc = kPreAddOne ? (1.0f + wq[i]) : wq[i];
    out_f[i] = (new_res[i] * inv2) * sc;
  }
  reinterpret_cast<uint4*>(norm_out)[pack] = pack8_h2(out_f);
}

py::bytes tp4_sandwich_alloc_handle_op(int device_idx) {
  const at::cuda::CUDAGuard guard(device_idx);
  if (g_sw_local_buf == nullptr) {
    TORCH_CHECK(cudaMalloc(&g_sw_local_buf, kSwBufBytes) == cudaSuccess,
                "cudaMalloc failed for sm70_tp4_sandwich mailbox");
    // Fill entire 2-slot buffer with 0x7F sentinel byte (0x7F7F per fp16).
    TORCH_CHECK(cudaMemset(g_sw_local_buf, 0x7F, kSwBufBytes) == cudaSuccess);
  }
  if (g_sw_ctx.state == nullptr) {
    TORCH_CHECK(cudaMalloc(&g_sw_ctx.state, sizeof(SwDevState)) == cudaSuccess);
    TORCH_CHECK(cudaMemset(g_sw_ctx.state, 0, sizeof(SwDevState)) == cudaSuccess);
  }
  cudaIpcMemHandle_t handle;
  TORCH_CHECK(cudaIpcGetMemHandle(&handle, g_sw_local_buf) == cudaSuccess,
              "cudaIpcGetMemHandle failed for sm70_tp4_sandwich");
  return py::bytes(reinterpret_cast<const char*>(&handle), sizeof(handle));
}

bool tp4_sandwich_init_op(int rank, const std::vector<std::string>& peer_handles, int device_idx) {
  TORCH_CHECK(rank >= 0 && rank < kSwNRank && peer_handles.size() == kSwNRank);
  const at::cuda::CUDAGuard guard(device_idx);
  TORCH_CHECK(g_sw_local_buf != nullptr && g_sw_ctx.state != nullptr);
  g_sw_ctx.rank = rank;
  for (int p = 0; p < kSwNRank; ++p) {
    if (p == rank) {
      g_sw_ctx.peers[p] = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(g_sw_local_buf));
    } else {
      TORCH_CHECK(peer_handles[p].size() == sizeof(cudaIpcMemHandle_t));
      cudaIpcMemHandle_t h;
      std::memcpy(&h, peer_handles[p].data(), sizeof(h));
      void* ptr = nullptr;
      cudaError_t err = cudaIpcOpenMemHandle(&ptr, h, cudaIpcMemLazyEnablePeerAccess);
      if (err != cudaSuccess) {
        cudaGetLastError();
        g_sw_ready = false;
        return false;
      }
      g_sw_ctx.peers[p] = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr));
    }
  }
  g_sw_ready = true;
  return true;
}

bool tp4_sandwich_is_ready_op() { return g_sw_ready; }

#include "sm70_tp4_arn_h6656.cuh"

std::vector<int64_t> tp4_dp_args_op() {
  TORCH_CHECK(g_sw_ready, "tp4_dp_args: sm70_tp4_sandwich not initialized");
  return {
      static_cast<int64_t>(g_sw_ctx.peers[0]),
      static_cast<int64_t>(g_sw_ctx.peers[1]),
      static_cast<int64_t>(g_sw_ctx.peers[2]),
      static_cast<int64_t>(g_sw_ctx.peers[3]),
      static_cast<int64_t>(reinterpret_cast<uintptr_t>(g_sw_ctx.state)),
      static_cast<int64_t>(g_sw_ctx.rank),
  };
}

void sm70_tp4_dp_sandwich_h6656_op(
    const torch::Tensor& res_in,
    const torch::Tensor& w_post,
    const torch::Tensor& w_pre,
    torch::Tensor& res_out,
    torch::Tensor& norm_out,
    double eps_post,
    double eps_pre,
    bool pre_add_one) {
  TORCH_CHECK(g_sw_ready, "sm70_tp4_dp_sandwich_h6656 not initialized");
  TORCH_CHECK(res_in.is_cuda() && res_in.dtype() == torch::kFloat16 && res_in.is_contiguous());
  TORCH_CHECK(res_out.is_cuda() && res_out.dtype() == torch::kFloat16 && res_out.is_contiguous());
  TORCH_CHECK(norm_out.is_cuda() && norm_out.dtype() == torch::kFloat16 && norm_out.is_contiguous());
  const int M = static_cast<int>(res_in.numel() / sm70dp6656::kHidden);
  TORCH_CHECK(M > 0 && M <= sm70dp6656::kMaxM && res_in.numel() == M * sm70dp6656::kHidden);

  const at::cuda::OptionalCUDAGuard guard(res_in.device());
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  sm70dp6656::DpArgs dp = {
      {g_sw_ctx.peers[0], g_sw_ctx.peers[1], g_sw_ctx.peers[2], g_sw_ctx.peers[3]},
      static_cast<uint64_t>(reinterpret_cast<uintptr_t>(g_sw_ctx.state)),
      g_sw_ctx.rank};
  const __half* Rp = reinterpret_cast<const __half*>(res_in.data_ptr<at::Half>());
  __half* ROp = reinterpret_cast<__half*>(res_out.data_ptr<at::Half>());
  __half* NOp = reinterpret_cast<__half*>(norm_out.data_ptr<at::Half>());
  const float ep1 = static_cast<float>(eps_post);
  const float ep2 = static_cast<float>(eps_pre);
  const bool post_f32 = (w_post.dtype() == torch::kFloat32);
  const bool pre_f32 = (w_pre.dtype() == torch::kFloat32);

#define LAUNCH_DP_SW(WPOST_T, WPRE_T, ADD1) \
  k_sm70_tp4_dp_sandwich_h6656<WPOST_T, WPRE_T, ADD1><<<M, sm70dp6656::kNV, 0, st>>>( \
      dp, Rp, reinterpret_cast<const WPOST_T*>(w_post.data_ptr()), \
      reinterpret_cast<const WPRE_T*>(w_pre.data_ptr()), ROp, NOp, ep1, ep2, M)

  if (post_f32 && pre_f32) {
    if (pre_add_one) LAUNCH_DP_SW(float, float, true);
    else             LAUNCH_DP_SW(float, float, false);
  } else if (!post_f32 && pre_f32) {
    if (pre_add_one) LAUNCH_DP_SW(__half, float, true);
    else             LAUNCH_DP_SW(__half, float, false);
  } else if (post_f32 && !pre_f32) {
    if (pre_add_one) LAUNCH_DP_SW(float, __half, true);
    else             LAUNCH_DP_SW(float, __half, false);
  } else {
    if (pre_add_one) LAUNCH_DP_SW(__half, __half, true);
    else             LAUNCH_DP_SW(__half, __half, false);
  }
#undef LAUNCH_DP_SW
}

py::bytes tp4_arn_alloc_handle_op(int device_idx) {
  const at::cuda::CUDAGuard guard(device_idx);
  if (arn6656::g_local_buf == nullptr) {
    TORCH_CHECK(cudaMalloc(&arn6656::g_local_buf, arn6656::BUF_BYTES) == cudaSuccess,
                "cudaMalloc failed for arn6656 IPC buffer");
    TORCH_CHECK(cudaMemset(arn6656::g_local_buf, 0, arn6656::BUF_BYTES) == cudaSuccess);
  }
  if (arn6656::g_dev_state == nullptr) {
    TORCH_CHECK(cudaMalloc(&arn6656::g_dev_state, sizeof(arn6656::DevState)) == cudaSuccess);
    const arn6656::DevState init_st{1ull, 0u};
    TORCH_CHECK(cudaMemcpy(arn6656::g_dev_state, &init_st, sizeof(arn6656::DevState), cudaMemcpyHostToDevice) == cudaSuccess);
  }
  cudaIpcMemHandle_t handle;
  TORCH_CHECK(cudaIpcGetMemHandle(&handle, arn6656::g_local_buf) == cudaSuccess,
              "cudaIpcGetMemHandle failed for arn6656");
  return py::bytes(reinterpret_cast<const char*>(&handle), sizeof(handle));
}

bool tp4_arn_init_op(int rank, const std::vector<std::string>& peer_handles, int device_idx) {
  TORCH_CHECK(rank >= 0 && rank < arn6656::NRK && peer_handles.size() == arn6656::NRK);
  const at::cuda::CUDAGuard guard(device_idx);
  TORCH_CHECK(arn6656::g_local_buf != nullptr && arn6656::g_dev_state != nullptr);
  arn6656::g_comm.rank = rank;
  for (int p = 0; p < arn6656::NRK; ++p) {
    if (p == rank) {
      arn6656::g_comm.base[p] = reinterpret_cast<char*>(arn6656::g_local_buf);
    } else {
      TORCH_CHECK(peer_handles[p].size() == sizeof(cudaIpcMemHandle_t));
      cudaIpcMemHandle_t h;
      std::memcpy(&h, peer_handles[p].data(), sizeof(h));
      void* ptr = nullptr;
      cudaError_t err = cudaIpcOpenMemHandle(&ptr, h, cudaIpcMemLazyEnablePeerAccess);
      if (err != cudaSuccess) {
        cudaGetLastError();
        arn6656::g_ready = false;
        return false;
      }
      arn6656::g_comm.base[p] = reinterpret_cast<char*>(ptr);
    }
  }
  // Verify occupancy guarantees >= 80 co-resident CTAs on this GPU!
  int num_sms = 0, occ = 0;
  cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, device_idx);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &occ, arn6656::k_arn_sandwich_h6656<__half, __half, true>, arn6656::NV, 0);
  if (occ * num_sms < 80) {
    arn6656::g_ready = false;
    return false;
  }
  arn6656::g_ready = true;
  return true;
}

bool tp4_arn_is_ready_op() { return arn6656::g_ready; }

void sm70_tp4_arn_sandwich_h6656_op(
    const torch::Tensor& partial,
    const torch::Tensor& res_in,
    const torch::Tensor& w_post,
    const torch::Tensor& w_pre,
    torch::Tensor& res_out,
    torch::Tensor& norm_out,
    double eps_post,
    double eps_pre,
    bool pre_add_one,
    int64_t cfg) {
  TORCH_CHECK(arn6656::g_ready, "sm70_tp4_arn_sandwich_h6656 not initialized");
  TORCH_CHECK(partial.is_cuda() && partial.dtype() == torch::kFloat16 && partial.is_contiguous());
  TORCH_CHECK(res_in.is_cuda() && res_in.dtype() == torch::kFloat16 && res_in.is_contiguous());
  TORCH_CHECK(res_out.is_cuda() && res_out.dtype() == torch::kFloat16 && res_out.is_contiguous());
  TORCH_CHECK(norm_out.is_cuda() && norm_out.dtype() == torch::kFloat16 && norm_out.is_contiguous());
  const int M_tot = static_cast<int>(partial.numel() / arn6656::H);
  TORCH_CHECK(M_tot >= 4 && partial.numel() == static_cast<int64_t>(M_tot) * arn6656::H);

  const at::cuda::OptionalCUDAGuard guard(partial.device());
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const __half* Pp_base = reinterpret_cast<const __half*>(partial.data_ptr<at::Half>());
  const __half* Rp_base = reinterpret_cast<const __half*>(res_in.data_ptr<at::Half>());
  __half* ROp_base = reinterpret_cast<__half*>(res_out.data_ptr<at::Half>());
  __half* NOp_base = reinterpret_cast<__half*>(norm_out.data_ptr<at::Half>());
  const bool post_f32 = (w_post.dtype() == torch::kFloat32);
  const bool pre_f32 = (w_pre.dtype() == torch::kFloat32);

  for (int m0 = 0; m0 < M_tot; m0 += arn6656::MAXM) {
    int mc = std::min(arn6656::MAXM, M_tot - m0);
    // Avoid tail < 4 rows by balancing final two chunks when M_tot > MAXM.
    if (M_tot - (m0 + mc) > 0 && M_tot - (m0 + mc) < 4) {
      mc -= 4;
    }
    const int sel_cfg = (cfg < 0) ? arn6656::auto_cfg(mc) : static_cast<int>(cfg);
    arn6656::Args a{};
    a.c = arn6656::g_comm;
    a.dev_state = arn6656::g_dev_state;
    a.x = Pp_base + static_cast<size_t>(m0) * arn6656::H;
    a.res_in = Rp_base + static_cast<size_t>(m0) * arn6656::H;
    a.w_post = w_post.data_ptr();
    a.w_pre = w_pre.data_ptr();
    a.res_out = ROp_base + static_cast<size_t>(m0) * arn6656::H;
    a.norm_out = NOp_base + static_cast<size_t>(m0) * arn6656::H;
    a.eps_post = static_cast<float>(eps_post);
    a.eps_pre = static_cast<float>(eps_pre);
    arn6656::fill_geometry(a, mc, sel_cfg);
    const int grid = a.GP + a.GR + a.GA;

    if (post_f32 && pre_f32) {
      if (pre_add_one) arn6656::k_arn_sandwich_h6656<float, float, true><<<grid, arn6656::NV, 0, st>>>(a);
      else             arn6656::k_arn_sandwich_h6656<float, float, false><<<grid, arn6656::NV, 0, st>>>(a);
    } else if (!post_f32 && pre_f32) {
      if (pre_add_one) arn6656::k_arn_sandwich_h6656<__half, float, true><<<grid, arn6656::NV, 0, st>>>(a);
      else             arn6656::k_arn_sandwich_h6656<__half, float, false><<<grid, arn6656::NV, 0, st>>>(a);
    } else if (post_f32 && !pre_f32) {
      if (pre_add_one) arn6656::k_arn_sandwich_h6656<float, __half, true><<<grid, arn6656::NV, 0, st>>>(a);
      else             arn6656::k_arn_sandwich_h6656<float, __half, false><<<grid, arn6656::NV, 0, st>>>(a);
    } else {
      if (pre_add_one) arn6656::k_arn_sandwich_h6656<__half, __half, true><<<grid, arn6656::NV, 0, st>>>(a);
      else             arn6656::k_arn_sandwich_h6656<__half, __half, false><<<grid, arn6656::NV, 0, st>>>(a);
    }
  }
}

void sm70_tp4_sandwich_h6656_op(
    const torch::Tensor& partial,
    const torch::Tensor& res_in,
    const torch::Tensor& w_post,
    const torch::Tensor& w_pre,
    torch::Tensor& res_out,
    torch::Tensor& norm_out,
    double eps_post,
    double eps_pre,
    bool pre_add_one) {
  TORCH_CHECK(g_sw_ready, "sm70_tp4_sandwich_h6656 not initialized");
  TORCH_CHECK(partial.is_cuda() && partial.dtype() == torch::kFloat16 && partial.is_contiguous());
  TORCH_CHECK(res_in.is_cuda() && res_in.dtype() == torch::kFloat16 && res_in.is_contiguous());
  TORCH_CHECK(res_out.is_cuda() && res_out.dtype() == torch::kFloat16 && res_out.is_contiguous());
  TORCH_CHECK(norm_out.is_cuda() && norm_out.dtype() == torch::kFloat16 && norm_out.is_contiguous());
  const int M = static_cast<int>(partial.numel() / kSwHidden);
  TORCH_CHECK(M > 0 && M <= kSwMaxM && partial.numel() == M * kSwHidden);

  const at::cuda::OptionalCUDAGuard guard(partial.device());
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const __half* Pp = reinterpret_cast<const __half*>(partial.data_ptr<at::Half>());
  const __half* Rp = reinterpret_cast<const __half*>(res_in.data_ptr<at::Half>());
  __half* ROp = reinterpret_cast<__half*>(res_out.data_ptr<at::Half>());
  __half* NOp = reinterpret_cast<__half*>(norm_out.data_ptr<at::Half>());
  const float ep1 = static_cast<float>(eps_post);
  const float ep2 = static_cast<float>(eps_pre);
  const bool post_f32 = (w_post.dtype() == torch::kFloat32);
  const bool pre_f32 = (w_pre.dtype() == torch::kFloat32);

#define LAUNCH_SW_RANK(WPOST_T, WPRE_T, ADD1, R) \
  k_sm70_tp4_sandwich_h6656<WPOST_T, WPRE_T, ADD1, R><<<M, kSwNV, 0, st>>>( \
      g_sw_ctx, Pp, Rp, \
      reinterpret_cast<const WPOST_T*>(w_post.data_ptr()), \
      reinterpret_cast<const WPRE_T*>(w_pre.data_ptr()), \
      ROp, NOp, ep1, ep2, M)

#define DISPATCH_SW_RANK(WPOST_T, WPRE_T, ADD1) \
  switch (g_sw_ctx.rank) { \
    case 0: LAUNCH_SW_RANK(WPOST_T, WPRE_T, ADD1, 0); break; \
    case 1: LAUNCH_SW_RANK(WPOST_T, WPRE_T, ADD1, 1); break; \
    case 2: LAUNCH_SW_RANK(WPOST_T, WPRE_T, ADD1, 2); break; \
    case 3: LAUNCH_SW_RANK(WPOST_T, WPRE_T, ADD1, 3); break; \
  }

  if (post_f32 && pre_f32) {
    if (pre_add_one) { DISPATCH_SW_RANK(float, float, true); }
    else             { DISPATCH_SW_RANK(float, float, false); }
  } else if (!post_f32 && pre_f32) {
    if (pre_add_one) { DISPATCH_SW_RANK(__half, float, true); }
    else             { DISPATCH_SW_RANK(__half, float, false); }
  } else if (post_f32 && !pre_f32) {
    if (pre_add_one) { DISPATCH_SW_RANK(float, __half, true); }
    else             { DISPATCH_SW_RANK(float, __half, false); }
  } else {
    if (pre_add_one) { DISPATCH_SW_RANK(__half, __half, true); }
    else             { DISPATCH_SW_RANK(__half, __half, false); }
  }
#undef DISPATCH_SW_RANK
#undef LAUNCH_SW_RANK
}

void sm70_local_sandwich_h6656_op(
    const torch::Tensor& branch_in,
    const torch::Tensor& res_in,
    const torch::Tensor& w_post,
    const torch::Tensor& w_pre,
    torch::Tensor& res_out,
    torch::Tensor& norm_out,
    double eps_post,
    double eps_pre,
    bool pre_add_one) {
  TORCH_CHECK(branch_in.is_cuda() && branch_in.dtype() == torch::kFloat16 && branch_in.is_contiguous());
  const int M = static_cast<int>(branch_in.numel() / kSwHidden);
  if (M == 0) return;

  const at::cuda::OptionalCUDAGuard guard(branch_in.device());
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const __half* Bp = reinterpret_cast<const __half*>(branch_in.data_ptr<at::Half>());
  const __half* Rp = reinterpret_cast<const __half*>(res_in.data_ptr<at::Half>());
  __half* ROp = reinterpret_cast<__half*>(res_out.data_ptr<at::Half>());
  __half* NOp = reinterpret_cast<__half*>(norm_out.data_ptr<at::Half>());
  const float ep1 = static_cast<float>(eps_post);
  const float ep2 = static_cast<float>(eps_pre);
  const bool post_f32 = (w_post.dtype() == torch::kFloat32);
  const bool pre_f32 = (w_pre.dtype() == torch::kFloat32);

#define LAUNCH_LOC(WPOST_T, WPRE_T, ADD1) \
  k_sm70_local_sandwich_h6656<WPOST_T, WPRE_T, ADD1><<<M, kSwNV, 0, st>>>( \
      Bp, Rp, \
      reinterpret_cast<const WPOST_T*>(w_post.data_ptr()), \
      reinterpret_cast<const WPRE_T*>(w_pre.data_ptr()), \
      ROp, NOp, ep1, ep2)

  if (post_f32 && pre_f32) {
    if (pre_add_one) LAUNCH_LOC(float, float, true);
    else             LAUNCH_LOC(float, float, false);
  } else if (!post_f32 && pre_f32) {
    if (pre_add_one) LAUNCH_LOC(__half, float, true);
    else             LAUNCH_LOC(__half, float, false);
  } else if (post_f32 && !pre_f32) {
    if (pre_add_one) LAUNCH_LOC(float, __half, true);
    else             LAUNCH_LOC(float, __half, false);
  } else {
    if (pre_add_one) LAUNCH_LOC(__half, __half, true);
    else             LAUNCH_LOC(__half, __half, false);
  }
#undef LAUNCH_LOC
}

// ===========================================================================
// 4. Fused Muse-Glimmer Weightless QK-Norm + Pre-Scale + Optional NEOX RoPE
//    Reads directly from qkvg [M, stride_row] without intermediate copies!
// ===========================================================================
template <bool kUseRope, typename RopeT>
__global__ void __launch_bounds__(128, 4)
k_sm70_muse_qk_rope_d128(
    const __half* __restrict__ qkvg,     // [M, stride_row]
    const int64_t* __restrict__ pos,     // [M] (only read when kUseRope)
    const RopeT* __restrict__ cos_sin,   // [max_pos, 128] (cos: 0..63, sin: 64..127)
    __half* __restrict__ q_out,          // [M, num_q_heads * 128]
    __half* __restrict__ k_out,          // [M, num_kv_heads * 128]
    int64_t stride_row,
    int num_q_heads,
    int num_kv_heads,
    float eps,
    float scale_query_by) {
  __shared__ float s_x[128];
  __shared__ float sm[4];

  const int m = blockIdx.x;
  const int h = blockIdx.y;  // 0 .. num_q_heads + num_kv_heads - 1
  const int d = threadIdx.x; // 0 .. 127
  const bool is_q = (h < num_q_heads);
  const int col = h * 128 + d;  // K starts right after Q in qkvg!

  const float x = __half2float(qkvg[static_cast<int64_t>(m) * stride_row + col]);
  float ss = x * x;
  const int lane = d & 31;
  const int warp = d >> 5;
#pragma unroll
  for (int o = 16; o >= 1; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  if (lane == 0) sm[warp] = ss;
  __syncthreads();
  const float tot = sm[0] + sm[1] + sm[2] + sm[3];
  const float inv = rsqrtf(tot * (1.0f / 128.0f) + eps);
  float val = x * inv;
  if (is_q) val *= scale_query_by;

  if constexpr (kUseRope) {
    // Match exact FP16 cast before RoPE (vLLM MuseGlimmerAttention does q = q.to(v.dtype) before rotary_emb).
    const float val_h = __half2float(__float2half_rn(val));
    s_x[d] = val_h;
    __syncthreads();
    const int64_t p = pos[m];
    const int half_d = d & 63;
    float c, s;
    if constexpr (std::is_same_v<RopeT, float>) {
      c = __ldg(cos_sin + p * 128 + half_d);
      s = __ldg(cos_sin + p * 128 + 64 + half_d);
    } else {
      c = __half2float(__ldg(cos_sin + p * 128 + half_d));
      s = __half2float(__ldg(cos_sin + p * 128 + 64 + half_d));
    }
    const float partner = s_x[d ^ 64];
    val = (d < 64) ? (val_h * c - partner * s) : (val_h * c + partner * s);
  }

  if (is_q) {
    q_out[static_cast<int64_t>(m) * (num_q_heads * 128) + h * 128 + d] = __float2half_rn(val);
  } else {
    const int kh = h - num_q_heads;
    k_out[static_cast<int64_t>(m) * (num_kv_heads * 128) + kh * 128 + d] = __float2half_rn(val);
  }
}

void sm70_muse_qk_rope_op(
    const torch::Tensor& qkvg,
    const torch::Tensor& positions,
    const c10::optional<torch::Tensor>& cos_sin_opt,
    torch::Tensor& q_out,
    torch::Tensor& k_out,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    double eps,
    double scale_query_by,
    bool use_rope) {
  TORCH_CHECK(qkvg.is_cuda() && qkvg.dtype() == torch::kFloat16 && qkvg.dim() == 2);
  const int64_t M = qkvg.size(0);
  if (M == 0) return;

  const at::cuda::OptionalCUDAGuard guard(qkvg.device());
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const __half* qkvg_p = reinterpret_cast<const __half*>(qkvg.data_ptr<at::Half>());
  __half* qp = reinterpret_cast<__half*>(q_out.data_ptr<at::Half>());
  __half* kp = reinterpret_cast<__half*>(k_out.data_ptr<at::Half>());
  dim3 grid(static_cast<unsigned>(M), static_cast<unsigned>(num_q_heads + num_kv_heads));

  if (!use_rope) {
    k_sm70_muse_qk_rope_d128<false, float><<<grid, 128, 0, st>>>(
        qkvg_p, nullptr, nullptr, qp, kp, qkvg.stride(0),
        (int)num_q_heads, (int)num_kv_heads, (float)eps, (float)scale_query_by);
    return;
  }
  TORCH_CHECK(cos_sin_opt.has_value() && cos_sin_opt->defined());
  const torch::Tensor& cs = *cos_sin_opt;
  const torch::Tensor pos_i64 = (positions.dtype() == torch::kInt64) ? positions.contiguous() : positions.to(torch::kInt64).contiguous();
  if (cs.dtype() == torch::kFloat32) {
    k_sm70_muse_qk_rope_d128<true, float><<<grid, 128, 0, st>>>(
        qkvg_p, pos_i64.data_ptr<int64_t>(), cs.data_ptr<float>(), qp, kp, qkvg.stride(0),
        (int)num_q_heads, (int)num_kv_heads, (float)eps, (float)scale_query_by);
  } else {
    TORCH_CHECK(cs.dtype() == torch::kFloat16);
    k_sm70_muse_qk_rope_d128<true, __half><<<grid, 128, 0, st>>>(
        qkvg_p, pos_i64.data_ptr<int64_t>(), reinterpret_cast<const __half*>(cs.data_ptr<at::Half>()),
        qp, kp, qkvg.stride(0), (int)num_q_heads, (int)num_kv_heads, (float)eps, (float)scale_query_by);
  }
}

// ===========================================================================
// 4B. Fused Weightless QK-Norm + Pre-Scale + Optional NEOX RoPE + Paged KV Scatter!
//     Eliminates 52 reshape_and_cache_flash launches (+ volta-forever emulation)
//     and 52 K/V HBM round-trips per forward pass!
// ===========================================================================
template <bool kUseRope, typename RopeT, bool kIsFp8>
__global__ void __launch_bounds__(128, 4)
k_sm70_muse_qk_rope_cache_d128(
    const __half* __restrict__ qkvg,         // [M, stride_row]
    const int64_t* __restrict__ pos,         // [M]
    const RopeT* __restrict__ cos_sin,       // [max_pos, 128]
    __half* __restrict__ q_out,              // [M, num_q_heads * 128]
    __half* __restrict__ k_out,              // [M, num_kv_heads * 128]
    const int64_t* __restrict__ slots,       // [num_slots]
    int64_t num_slots,
    void* __restrict__ k_cache,              // [num_blocks, block_size, num_kv_heads, 128]
    void* __restrict__ v_cache,              // [num_blocks, block_size, num_kv_heads, 128]
    const float* __restrict__ k_scale_ptr,   // [1] device scalar (used when kIsFp8)
    const float* __restrict__ v_scale_ptr,   // [1] device scalar (used when kIsFp8)
    int block_size,
    int64_t kb_s0,
    int64_t kb_s1,
    int64_t kb_s2,
    int64_t stride_row,
    int num_q_heads,
    int num_kv_heads,
    float eps,
    float scale_query_by) {
  __shared__ float s_x[128];
  __shared__ float sm[4];

  const int m = blockIdx.x;
  const int h = blockIdx.y;  // 0 .. num_q_heads + 2*num_kv_heads - 1
  const int d = threadIdx.x; // 0 .. 127

  // Value-cache direct scatter (no norm/RoPE needed for V!)
  if (h >= num_q_heads + num_kv_heads) {
    if (m >= num_slots) return;
    const int64_t slot = slots[m];
    if (slot < 0) return;
    const int vh = h - num_q_heads - num_kv_heads;
    const int v_col = (num_q_heads + num_kv_heads + vh) * 128 + d;
    const __half v_h = qkvg[static_cast<int64_t>(m) * stride_row + v_col];
    const int64_t blk = slot / block_size;
    const int64_t off = slot - blk * block_size;
    const int64_t dst_idx = blk * kb_s0 + off * kb_s1 + static_cast<int64_t>(vh) * kb_s2 + d;
    if constexpr (kIsFp8) {
      const float vs = __ldg(v_scale_ptr);
      const float inv_vs = (vs != 0.0f) ? (1.0f / vs) : 1.0f;
      reinterpret_cast<uint8_t*>(v_cache)[dst_idx] = f32_to_e4m3fn(__half2float(v_h) * inv_vs);
    } else {
      reinterpret_cast<__half*>(v_cache)[dst_idx] = v_h;
    }
    return;
  }

  const bool is_q = (h < num_q_heads);
  const int col = h * 128 + d;
  const float x = __half2float(qkvg[static_cast<int64_t>(m) * stride_row + col]);
  float ss = x * x;
  const int lane = d & 31;
  const int warp = d >> 5;
#pragma unroll
  for (int o = 16; o >= 1; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  if (lane == 0) sm[warp] = ss;
  __syncthreads();
  const float tot = sm[0] + sm[1] + sm[2] + sm[3];
  const float inv = rsqrtf(tot * (1.0f / 128.0f) + eps);
  float val = x * inv;
  if (is_q) val *= scale_query_by;

  if constexpr (kUseRope) {
    const float val_h = __half2float(__float2half_rn(val));
    s_x[d] = val_h;
    __syncthreads();
    const int64_t p = pos[m];
    const int half_d = d & 63;
    float c, s;
    if constexpr (std::is_same_v<RopeT, float>) {
      c = __ldg(cos_sin + p * 128 + half_d);
      s = __ldg(cos_sin + p * 128 + 64 + half_d);
    } else {
      c = __half2float(__ldg(cos_sin + p * 128 + half_d));
      s = __half2float(__ldg(cos_sin + p * 128 + 64 + half_d));
    }
    const float partner = s_x[d ^ 64];
    val = (d < 64) ? (val_h * c - partner * s) : (val_h * c + partner * s);
  }

  const __half out_h = __float2half_rn(val);
  if (is_q) {
    q_out[static_cast<int64_t>(m) * (num_q_heads * 128) + h * 128 + d] = out_h;
  } else {
    const int kh = h - num_q_heads;
    k_out[static_cast<int64_t>(m) * (num_kv_heads * 128) + kh * 128 + d] = out_h;
    if (m < num_slots) {
      const int64_t slot = slots[m];
      if (slot >= 0) {
        const int64_t blk = slot / block_size;
        const int64_t off = slot - blk * block_size;
        const int64_t dst_idx = blk * kb_s0 + off * kb_s1 + static_cast<int64_t>(kh) * kb_s2 + d;
        if constexpr (kIsFp8) {
          const float ks = __ldg(k_scale_ptr);
          const float inv_ks = (ks != 0.0f) ? (1.0f / ks) : 1.0f;
          reinterpret_cast<uint8_t*>(k_cache)[dst_idx] = f32_to_e4m3fn(__half2float(out_h) * inv_ks);
        } else {
          reinterpret_cast<__half*>(k_cache)[dst_idx] = out_h;
        }
      }
    }
  }
}

void sm70_muse_qk_rope_cache_op(
    const torch::Tensor& qkvg,
    const torch::Tensor& positions,
    const c10::optional<torch::Tensor>& cos_sin_opt,
    torch::Tensor& q_out,
    torch::Tensor& k_out,
    const torch::Tensor& slots,
    torch::Tensor& k_cache,
    torch::Tensor& v_cache,
    const torch::Tensor& k_scale,
    const torch::Tensor& v_scale,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    double eps,
    double scale_query_by,
    bool use_rope,
    bool is_fp8) {
  TORCH_CHECK(qkvg.is_cuda() && qkvg.dtype() == torch::kFloat16 && qkvg.dim() == 2);
  const int64_t M = qkvg.size(0);
  if (M == 0) return;

  const at::cuda::OptionalCUDAGuard guard(qkvg.device());
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const __half* qkvg_p = reinterpret_cast<const __half*>(qkvg.data_ptr<at::Half>());
  __half* qp = reinterpret_cast<__half*>(q_out.data_ptr<at::Half>());
  __half* kp = reinterpret_cast<__half*>(k_out.data_ptr<at::Half>());
  const torch::Tensor sm_i64 =
      (slots.dtype() == torch::kInt64) ? slots.contiguous() : slots.to(torch::kInt64).contiguous();
  const int block_size = static_cast<int>(k_cache.size(1));
  const int64_t kb_s0 = k_cache.stride(0);
  const int64_t kb_s1 = k_cache.stride(1);
  const int64_t kb_s2 = k_cache.stride(2);
  const float* ks_p = is_fp8 ? k_scale.data_ptr<float>() : nullptr;
  const float* vs_p = is_fp8 ? v_scale.data_ptr<float>() : nullptr;
  dim3 grid(static_cast<unsigned>(M), static_cast<unsigned>(num_q_heads + 2 * num_kv_heads));

  auto launch = [&](auto fp8_tag) {
    constexpr bool F = decltype(fp8_tag)::value;
    if (!use_rope) {
      k_sm70_muse_qk_rope_cache_d128<false, float, F><<<grid, 128, 0, st>>>(
          qkvg_p, nullptr, nullptr, qp, kp, sm_i64.data_ptr<int64_t>(), sm_i64.numel(),
          k_cache.data_ptr(), v_cache.data_ptr(), ks_p, vs_p,
          block_size, kb_s0, kb_s1, kb_s2, qkvg.stride(0),
          (int)num_q_heads, (int)num_kv_heads, (float)eps, (float)scale_query_by);
      return;
    }
    TORCH_CHECK(cos_sin_opt.has_value() && cos_sin_opt->defined());
    const torch::Tensor& cs = *cos_sin_opt;
    const torch::Tensor pos_i64 =
        (positions.dtype() == torch::kInt64) ? positions.contiguous() : positions.to(torch::kInt64).contiguous();
    if (cs.dtype() == torch::kFloat32) {
      k_sm70_muse_qk_rope_cache_d128<true, float, F><<<grid, 128, 0, st>>>(
          qkvg_p, pos_i64.data_ptr<int64_t>(), cs.data_ptr<float>(), qp, kp,
          sm_i64.data_ptr<int64_t>(), sm_i64.numel(),
          k_cache.data_ptr(), v_cache.data_ptr(), ks_p, vs_p,
          block_size, kb_s0, kb_s1, kb_s2, qkvg.stride(0),
          (int)num_q_heads, (int)num_kv_heads, (float)eps, (float)scale_query_by);
    } else {
      TORCH_CHECK(cs.dtype() == torch::kFloat16);
      k_sm70_muse_qk_rope_cache_d128<true, __half, F><<<grid, 128, 0, st>>>(
          qkvg_p, pos_i64.data_ptr<int64_t>(),
          reinterpret_cast<const __half*>(cs.data_ptr<at::Half>()), qp, kp,
          sm_i64.data_ptr<int64_t>(), sm_i64.numel(),
          k_cache.data_ptr(), v_cache.data_ptr(), ks_p, vs_p,
          block_size, kb_s0, kb_s1, kb_s2, qkvg.stride(0),
          (int)num_q_heads, (int)num_kv_heads, (float)eps, (float)scale_query_by);
    }
  };
  if (is_fp8) launch(std::true_type{});
  else launch(std::false_type{});
}

// ===========================================================================
// 5. Fused sigmoid(gate) * attn_output reading gate directly from qkvg
// ===========================================================================
__global__ void __launch_bounds__(256, 4)
k_sm70_sigmoid_mul_qkvg(
    const __half* __restrict__ qkvg,
    const __half* __restrict__ attn_out,
    __half* __restrict__ out,
    int64_t M,
    int64_t q_size,
    int64_t qkvg_stride,
    int64_t gate_offset) {
  const int64_t vec_per_row = q_size >> 3;  // 8 halves per uint4
  const int64_t total_vec = M * vec_per_row;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_vec) return;
  const int64_t row = idx / vec_per_row;
  const int64_t col8 = (idx - row * vec_per_row) << 3;

  float gf[8], af[8], of[8];
  unpack8_h2(*reinterpret_cast<const uint4*>(qkvg + row * qkvg_stride + gate_offset + col8), gf);
  unpack8_h2(*reinterpret_cast<const uint4*>(attn_out + row * q_size + col8), af);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float sig = 1.0f / (1.0f + expf(-gf[i]));
    of[i] = sig * af[i];
  }
  *reinterpret_cast<uint4*>(out + row * q_size + col8) = pack8_h2(of);
}

void sm70_sigmoid_mul_qkvg_op(
    const torch::Tensor& qkvg,
    const torch::Tensor& attn_out,
    torch::Tensor& out,
    int64_t gate_offset) {
  TORCH_CHECK(qkvg.is_cuda() && qkvg.dtype() == torch::kFloat16 && qkvg.dim() == 2);
  TORCH_CHECK(attn_out.is_cuda() && attn_out.dtype() == torch::kFloat16 && attn_out.is_contiguous());
  TORCH_CHECK(out.is_cuda() && out.dtype() == torch::kFloat16 && out.is_contiguous());
  const int64_t M = qkvg.size(0);
  const int64_t q_size = attn_out.numel() / std::max<int64_t>(1, M);
  TORCH_CHECK((q_size % 8) == 0 && (gate_offset % 8) == 0);
  if (M == 0) return;

  const at::cuda::OptionalCUDAGuard guard(qkvg.device());
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const int64_t total_vec = M * (q_size >> 3);
  const unsigned grid = static_cast<unsigned>((total_vec + 255) / 256);
  k_sm70_sigmoid_mul_qkvg<<<grid, 256, 0, st>>>(
      reinterpret_cast<const __half*>(qkvg.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(attn_out.data_ptr<at::Half>()),
      reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
      M, q_size, qkvg.stride(0), gate_offset);
}

// ===========================================================================
// 6. Single-Launch DFlash/DFlash2 Multi-Layer Context KV Insert
//    Replaces permute + contiguous + L x RMSNorm + RoPE + L x reshape_and_cache
//    Writes directly into planar split_paged_kv_cache (FP8 E4M3FN or FP16)!
// ===========================================================================
template <bool kIsFp8, typename RopeT>
__global__ void __launch_bounds__(128, 4)
k_sm70_dflash_context_kv_insert_d128(
    const __half* __restrict__ all_kv,        // [num_ctx, L, 2, num_kv_heads, 128] contiguous
    const __half* __restrict__ k_norm_w,      // [L, 128] fp16
    const int64_t* __restrict__ positions,    // [num_ctx]
    const RopeT* __restrict__ cos_sin,        // [max_pos, 128]
    const int64_t* __restrict__ slot_mapping, // [num_ctx]
    const int64_t* __restrict__ k_ptrs,       // [L] device ptrs to k_cache
    const int64_t* __restrict__ v_ptrs,       // [L] device ptrs to v_cache
    const float* __restrict__ inv_k_scales,   // [L] (1.0f / k_scale)
    const float* __restrict__ inv_v_scales,   // [L] (1.0f / v_scale)
    int num_layers,
    int num_kv_heads,
    int block_size,
    int64_t kb_s0,
    int64_t kb_s1,
    int64_t kb_s2,
    float eps) {
  __shared__ float s_k[128];
  __shared__ float sm[4];

  const int m = blockIdx.x;
  const int lh = blockIdx.y;  // 0 .. L * num_kv_heads - 1
  const int d = threadIdx.x;  // 0 .. 127

  const int64_t slot = slot_mapping[m];
  if (slot < 0) return;

  const int l = lh / num_kv_heads;
  const int h = lh % num_kv_heads;

  const int64_t kv_base =
      (static_cast<int64_t>(m) * num_layers + l) * (2 * num_kv_heads * 128);
  const float kx = __half2float(all_kv[kv_base + h * 128 + d]);
  const float vx = __half2float(all_kv[kv_base + (num_kv_heads + h) * 128 + d]);

  // Per-head K RMSNorm with learned weight k_norm_w[l, d].
  float ss = kx * kx;
  const int lane = d & 31;
  const int warp = d >> 5;
#pragma unroll
  for (int o = 16; o >= 1; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  if (lane == 0) sm[warp] = ss;
  __syncthreads();
  const float inv = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) * (1.0f / 128.0f) + eps);
  const float kw = __half2float(__ldg(k_norm_w + l * 128 + d));
  const float kn = __half2float(__float2half_rn((kx * inv) * kw));

  // NEOX RoPE over D=128.
  s_k[d] = kn;
  __syncthreads();
  const int64_t p = positions[m];
  const int half_d = d & 63;
  float c, s;
  if constexpr (std::is_same_v<RopeT, float>) {
    c = __ldg(cos_sin + p * 128 + half_d);
    s = __ldg(cos_sin + p * 128 + 64 + half_d);
  } else {
    c = __half2float(__ldg(cos_sin + p * 128 + half_d));
    s = __half2float(__ldg(cos_sin + p * 128 + 64 + half_d));
  }
  const float partner = s_k[d ^ 64];
  const float kr = (d < 64) ? (kn * c - partner * s) : (kn * c + partner * s);

  // Scatter into planar split_paged_kv_cache[blk, off, h, d].
  const int64_t blk = slot / block_size;
  const int64_t off = slot - blk * block_size;
  const int64_t dst_idx = blk * kb_s0 + off * kb_s1 + static_cast<int64_t>(h) * kb_s2 + d;

  if constexpr (kIsFp8) {
    uint8_t* kp = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(k_ptrs[l]));
    uint8_t* vp = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(v_ptrs[l]));
    kp[dst_idx] = f32_to_e4m3fn(kr * inv_k_scales[l]);
    vp[dst_idx] = f32_to_e4m3fn(vx * inv_v_scales[l]);
  } else {
    __half* kp = reinterpret_cast<__half*>(static_cast<uintptr_t>(k_ptrs[l]));
    __half* vp = reinterpret_cast<__half*>(static_cast<uintptr_t>(v_ptrs[l]));
    kp[dst_idx] = __float2half_rn(kr);
    vp[dst_idx] = __float2half_rn(vx);
  }
}

void sm70_dflash_context_kv_insert_op(
    const torch::Tensor& all_kv,
    const torch::Tensor& k_norm_w,
    const torch::Tensor& positions,
    const torch::Tensor& cos_sin,
    const torch::Tensor& slot_mapping,
    const torch::Tensor& k_ptrs,
    const torch::Tensor& v_ptrs,
    const torch::Tensor& inv_k_scales,
    const torch::Tensor& inv_v_scales,
    int64_t block_size,
    int64_t kb_s0,
    int64_t kb_s1,
    int64_t kb_s2,
    double eps,
    bool is_fp8) {
  TORCH_CHECK(all_kv.is_cuda() && all_kv.dtype() == torch::kFloat16 && all_kv.is_contiguous() && all_kv.dim() == 5);
  TORCH_CHECK(all_kv.size(4) == 128 && all_kv.size(2) == 2);
  const int64_t num_ctx = all_kv.size(0);
  const int num_layers = static_cast<int>(all_kv.size(1));
  const int num_kv_heads = static_cast<int>(all_kv.size(3));
  if (num_ctx == 0) return;

  const at::cuda::OptionalCUDAGuard guard(all_kv.device());
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const torch::Tensor pos_i64 = (positions.dtype() == torch::kInt64) ? positions.contiguous() : positions.to(torch::kInt64).contiguous();
  const torch::Tensor sm_i64 = (slot_mapping.dtype() == torch::kInt64) ? slot_mapping.contiguous() : slot_mapping.to(torch::kInt64).contiguous();
  const torch::Tensor knw_f16 = (k_norm_w.dtype() == torch::kFloat16) ? k_norm_w.contiguous() : k_norm_w.to(torch::kFloat16).contiguous();

  dim3 grid(static_cast<unsigned>(num_ctx), static_cast<unsigned>(num_layers * num_kv_heads));
  const __half* kvp = reinterpret_cast<const __half*>(all_kv.data_ptr<at::Half>());
  const __half* knwp = reinterpret_cast<const __half*>(knw_f16.data_ptr<at::Half>());

  if (cos_sin.dtype() == torch::kFloat32) {
    if (is_fp8) {
      k_sm70_dflash_context_kv_insert_d128<true, float><<<grid, 128, 0, st>>>(
          kvp, knwp, pos_i64.data_ptr<int64_t>(), cos_sin.data_ptr<float>(),
          sm_i64.data_ptr<int64_t>(), k_ptrs.data_ptr<int64_t>(), v_ptrs.data_ptr<int64_t>(),
          inv_k_scales.data_ptr<float>(), inv_v_scales.data_ptr<float>(),
          num_layers, num_kv_heads, (int)block_size, kb_s0, kb_s1, kb_s2, (float)eps);
    } else {
      k_sm70_dflash_context_kv_insert_d128<false, float><<<grid, 128, 0, st>>>(
          kvp, knwp, pos_i64.data_ptr<int64_t>(), cos_sin.data_ptr<float>(),
          sm_i64.data_ptr<int64_t>(), k_ptrs.data_ptr<int64_t>(), v_ptrs.data_ptr<int64_t>(),
          inv_k_scales.data_ptr<float>(), inv_v_scales.data_ptr<float>(),
          num_layers, num_kv_heads, (int)block_size, kb_s0, kb_s1, kb_s2, (float)eps);
    }
  } else {
    TORCH_CHECK(cos_sin.dtype() == torch::kFloat16);
    const __half* csp = reinterpret_cast<const __half*>(cos_sin.data_ptr<at::Half>());
    if (is_fp8) {
      k_sm70_dflash_context_kv_insert_d128<true, __half><<<grid, 128, 0, st>>>(
          kvp, knwp, pos_i64.data_ptr<int64_t>(), csp,
          sm_i64.data_ptr<int64_t>(), k_ptrs.data_ptr<int64_t>(), v_ptrs.data_ptr<int64_t>(),
          inv_k_scales.data_ptr<float>(), inv_v_scales.data_ptr<float>(),
          num_layers, num_kv_heads, (int)block_size, kb_s0, kb_s1, kb_s2, (float)eps);
    } else {
      k_sm70_dflash_context_kv_insert_d128<false, __half><<<grid, 128, 0, st>>>(
          kvp, knwp, pos_i64.data_ptr<int64_t>(), csp,
          sm_i64.data_ptr<int64_t>(), k_ptrs.data_ptr<int64_t>(), v_ptrs.data_ptr<int64_t>(),
          inv_k_scales.data_ptr<float>(), inv_v_scales.data_ptr<float>(),
          num_layers, num_kv_heads, (int)block_size, kb_s0, kb_s1, kb_s2, (float)eps);
    }
  }
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("sm70_grouped_attn_d128", &sm70_grouped_attn_d128_op,
        "Unified Split-K Grouped Multi-Query Paged Attention (D=128, FP8/FP16, causal/non-causal, SWA/full)");
  m.def("sm70_gemma_rmsnorm", &sm70_gemma_rmsnorm_op,
        "Native SM70 Gemma (1+w) / standard / weightless RMSNorm");
  m.def("tp4_sandwich_alloc_handle", &tp4_sandwich_alloc_handle_op,
        "Allocate 6.5 MiB cudaMalloc IPC mailbox for H=6656 TP4 DirectPush Sandwich Norm");
  m.def("tp4_sandwich_init", &tp4_sandwich_init_op,
        "Open peer IPC handles for H=6656 TP4 DirectPush Sandwich Norm");
  m.def("tp4_sandwich_is_ready", &tp4_sandwich_is_ready_op,
        "Return whether H=6656 TP4 DirectPush Sandwich Norm is ready");
  m.def("tp4_dp_args", &tp4_dp_args_op,
        "Return [p0, p1, p2, p3, state_ptr, rank] for H=6656 TP4 producer DirectPush");
  m.def("sm70_tp4_dp_sandwich_h6656", &sm70_tp4_dp_sandwich_h6656_op,
        "1-hop TP4 DirectPush consumer + Gemma2 Sandwich Norm (H=6656, M<=64)");
  m.def("tp4_arn_alloc_handle", &tp4_arn_alloc_handle_op,
        "Allocate 52 MiB IPC pool for 80-SM persistent H=6656 TP4 ARN Sandwich Norm");
  m.def("tp4_arn_init", &tp4_arn_init_op,
        "Open peer IPC handles for 80-SM persistent H=6656 TP4 ARN Sandwich Norm");
  m.def("tp4_arn_is_ready", &tp4_arn_is_ready_op,
        "Return whether 80-SM persistent H=6656 TP4 ARN is ready");
  m.def("sm70_tp4_arn_sandwich_h6656", &sm70_tp4_arn_sandwich_h6656_op,
        "80-SM persistent role-split TP4 ARN + Gemma2 Sandwich Norm (H=6656, M=4..inf)",
        py::arg("partial"), py::arg("res_in"), py::arg("w_post"), py::arg("w_pre"),
        py::arg("res_out"), py::arg("norm_out"), py::arg("eps_post"), py::arg("eps_pre"),
        py::arg("pre_add_one"), py::arg("cfg") = -1);
  m.def("sm70_tp4_sandwich_h6656", &sm70_tp4_sandwich_h6656_op,
        "Fused TP4 NVLink P2P All-Reduce + post_norm(1+w) + res_add + pre_norm (H=6656, M<=64)");
  m.def("sm70_local_sandwich_h6656", &sm70_local_sandwich_h6656_op,
        "Fused local post_norm(1+w) + res_add + pre_norm (H=6656, any M)");
  m.def("sm70_muse_qk_rope", &sm70_muse_qk_rope_op,
        "Fused weightless FP32 QK-RMSNorm + scale_query_by + optional NEOX RoPE from qkvg");
  m.def("sm70_muse_qk_rope_cache", &sm70_muse_qk_rope_cache_op,
        "Fused QK-RMSNorm + scale_query_by + optional NEOX RoPE + FP8/FP16 paged KV scatter");
  m.def("sm70_sigmoid_mul_qkvg", &sm70_sigmoid_mul_qkvg_op,
        "Fused sigmoid(gate) * attn_output reading gate directly from qkvg");
  m.def("sm70_dflash_context_kv_insert", &sm70_dflash_context_kv_insert_op,
        "Single-launch multi-layer K-RMSNorm + NEOX RoPE + FP8/FP16 paged KV scatter");
}
