// SPDX-License-Identifier: Apache-2.0
// sm70_vq_fused_ext.cuh - Extended Volta (sm_70) VoltaQ68 kernels:
//   1. 100%-coalesced BK=128 VQ6 HMMA.884 Split-K (BM=8,16,32) and 2D (BM=48,64)
//      with zero-bank-conflict stride-34 SMEM & M-inner/N-outer L2 swizzle.
//   2. Fused VQ6 gate_up + SiLU-and-Mul across ALL regimes (GEMV, BK=128 HMMA, native SM70 SiLU).
//   3. WK=8 VQ8 HMMA Split-K (eliminates low-CTA occupancy cliff on N=2304 qkvg).
//   4. Producer 1-hop TP4 DirectPush (H=6656, M<=64) epilogues for o_proj & down_proj
//      (VQ8 & VQ6 GEMV + HMMA) and fused sigmoid(gate)*attn_out prologue for o_proj!
//
// Included inside anonymous namespace of sm70_vq_dense.cu after low-level primitives.
#pragma once

#include "sm70_tp4_dp_h6656.cuh"

// ===========================================================================
// Helper: Sigmoid-gated input loaders & zero-bank-conflict stride-34 HMMA core
// ===========================================================================
__device__ __forceinline__ float4 load_h4_siggate_as_f4(
    const __half* __restrict__ xp, const __half* __restrict__ gp) {
  const uint2 xv = ldg8nc(xp);
  const uint2 gv = ldg8nc(gp);
  const float2 x0 = __half22float2(*reinterpret_cast<const __half2*>(&xv.x));
  const float2 x1 = __half22float2(*reinterpret_cast<const __half2*>(&xv.y));
  const float2 g0 = __half22float2(*reinterpret_cast<const __half2*>(&gv.x));
  const float2 g1 = __half22float2(*reinterpret_cast<const __half2*>(&gv.y));
  return make_float4(
      x0.x / (1.0f + __expf(-g0.x)),
      x0.y / (1.0f + __expf(-g0.y)),
      x1.x / (1.0f + __expf(-g1.x)),
      x1.y / (1.0f + __expf(-g1.y)));
}

__device__ __forceinline__ uint4 apply_siggate_u4(const uint4& xv, const uint4& gv) {
  const __half2* xh = reinterpret_cast<const __half2*>(&xv);
  const __half2* gh = reinterpret_cast<const __half2*>(&gv);
  uint4 out;
  __half2* oh = reinterpret_cast<__half2*>(&out);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 xf = __half22float2(xh[i]);
    const float2 gf = __half22float2(gh[i]);
    oh[i] = __floats2half2_rn(
        xf.x / (1.0f + __expf(-gf.x)),
        xf.y / (1.0f + __expf(-gf.y)));
  }
  return out;
}

template <int RB, int BM_STRIDE>
__device__ __forceinline__ void warp_mma_tile_s34(
    const uint4* __restrict__ sm_a_base,
    int m_warp_off,
    const uint4* __restrict__ sm_b_base,
    int rin,
    int lc,
    float (&acc)[RB][8]) {
#pragma unroll
  for (int jj = 0; jj < 4; ++jj) {
    const uint4 b = sm_b_base[jj * 34 + swiz_b(lc, jj)];
    uint4 a_cur = sm_a_base[jj * BM_STRIDE + swiz_a(m_warp_off + rin, jj)];
#pragma unroll
    for (int rb = 0; rb < RB; ++rb) {
      uint4 a_nxt;
      if (rb + 1 < RB) {
        a_nxt = sm_a_base[jj * BM_STRIDE + swiz_a(m_warp_off + (rb + 1) * 8 + rin, jj)];
      }
      mma884(acc[rb], a_cur.x, a_cur.y, b.x, b.y);
      mma884(acc[rb], a_cur.z, a_cur.w, b.z, b.w);
      if (rb + 1 < RB) a_cur = a_nxt;
    }
  }
}

// ===========================================================================
// 1. Coalesced BK=128 VQ6 Tile Loader + Zero-Conflict Shuffle Unpacker
//    4 consecutive lanes load 64 B contiguous Q4 + 32 B contiguous Q2 per row
//    (100% HBM 32B-sector utilization, eliminating the 2.4x BK=32 waste!).
// ===========================================================================
template <int G_SHIFT>
__device__ __forceinline__ void warp_load_vq6_tile32x128_regs(
    const uint8_t* __restrict__ Q4,
    const uint8_t* __restrict__ Q2,
    const __half2* __restrict__ DM,
    int n0,
    int bk128,
    int N,
    int K,
    int NG,
    int lane,
    uint4 (&q4_reg)[4],
    uint2 (&q2_reg)[4],
    __half2 (&dm_reg)[4]) {
  const int lane_r = lane >> 2;  // 0..7
  const int lane_k = lane & 3;   // 0..3 (k_sub 0..3)
  const int k0_4 = (bk128 << 6) + (lane_k << 4);
  const int k0_2 = (bk128 << 5) + (lane_k << 3);
  const int gk = ((bk128 << 2) + lane_k) >> (G_SHIFT - 5);
  const size_t s4 = static_cast<size_t>(K >> 1);
  const size_t s2 = static_cast<size_t>(K >> 2);
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const int g_row = min(n0 + p * 8 + lane_r, N - 1);
    q4_reg[p] = ldg16na(Q4 + static_cast<size_t>(g_row) * s4 + k0_4);
    q2_reg[p] = ldg8na(Q2 + static_cast<size_t>(g_row) * s2 + k0_2);
    dm_reg[p] = __ldg(DM + static_cast<size_t>(g_row) * NG + gk);
  }
}

__device__ __forceinline__ void warp_unpack_vq6_ks_s34(
    const uint4 (&q4_reg)[4],
    const uint2 (&q2_reg)[4],
    const __half2 (&dm_reg)[4],
    int ks,
    int lane,
    uint4* __restrict__ sm_b_base) {
  const int lane_r = lane >> 2;  // 0..7
  const int jj = lane & 3;       // 0..3 (which 8-weight chunk of the 32-weight k_sub)
  const int src = (lane & ~3) | ks;
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const uint32_t w0 = __shfl_sync(0xffffffffu, q4_reg[p].x, src);
    const uint32_t w1 = __shfl_sync(0xffffffffu, q4_reg[p].y, src);
    const uint32_t w2 = __shfl_sync(0xffffffffu, q4_reg[p].z, src);
    const uint32_t w3 = __shfl_sync(0xffffffffu, q4_reg[p].w, src);
    const uint32_t ql4 = (jj == 0) ? w0 : (jj == 1) ? w1 : (jj == 2) ? w2 : w3;
    const uint32_t q2x = __shfl_sync(0xffffffffu, q2_reg[p].x, src);
    const uint32_t q2y = __shfl_sync(0xffffffffu, q2_reg[p].y, src);
    const uint32_t qh2 = (jj == 0) ? (q2x & 0xFFFFu) : (jj == 1) ? (q2x >> 16) :
                         (jj == 2) ? (q2y & 0xFFFFu) : (q2y >> 16);
    const uint32_t dmu = __shfl_sync(
        0xffffffffu, *reinterpret_cast<const uint32_t*>(&dm_reg[p]), src);
    const __half2 dmh = *reinterpret_cast<const __half2*>(&dmu);
    const uint4 h = unpack_vq6x8_to_h8(ql4, qh2, __low2half2(dmh), __high2half2(dmh));
    const int r = p * 8 + lane_r;
    sm_b_base[jj * 34 + swiz_b(r, jj)] = h;
  }
}

// ===========================================================================
// 2. Coalesced BK=128 VQ6 HMMA Split-K (Plain, Gated SiLU*Up, or DirectPush)
//    BM in {8, 16, 32}, BN_OUT = 32, WK = 4 (128 threads), K % 128 == 0.
// ===========================================================================
template <int G_SHIFT, int BM, int WK, int GATED, int DP, int MIN_BLOCKS>
__global__ void __launch_bounds__(WK * 32, MIN_BLOCKS)
k_vq6_hmma_bk128_splitk(
    const __half* __restrict__ X,
    const uint8_t* __restrict__ Q4,
    const uint8_t* __restrict__ Q2,
    const __half2* __restrict__ DM,
    __half* __restrict__ Y,
    int M,
    int N_out,  // N when !GATED, I = N/2 when GATED
    int K,
    sm70dp6656::DpArgs dp) {
  static_assert(!(GATED && DP), "GATED and DP are mutually exclusive");
  constexpr int RB = BM / 8;
  constexpr int N_A_LOADS = (BM * 4) / 32;
  constexpr int A_SLICES = GATED ? 4 : 1;

  union SharedBuf {
    struct {
      uint4 a[WK][A_SLICES][4 * BM];
      uint4 b[WK][4 * 34];
    } stg;
    float red[GATED ? 2 : 1][WK][BM][32];
  };
  __shared__ SharedBuf sm;

  const int m0 = static_cast<int>(blockIdx.y) * BM;
  const int n0 = static_cast<int>(blockIdx.x) * 32;
  if (m0 >= M || n0 >= N_out) return;

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int rin = (lane & 3) + 4 * (lane >> 4);
  const int lc = 8 * ((lane >> 2) & 3) + rin;
  const int NB128 = K >> 7;
  const int NG = K >> G_SHIFT;
  const int N_tot = GATED ? (N_out * 2) : N_out;

  float acc[RB][8];
  float acc_u[GATED ? RB : 1][8];
#pragma unroll
  for (int rb = 0; rb < RB; ++rb) {
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      acc[rb][e] = 0.0f;
      if constexpr (GATED) acc_u[rb][e] = 0.0f;
    }
  }

  uint4* sm_b = sm.stg.b[warp];

  if (warp < NB128) {
    uint4 q4_reg[4];
    uint2 q2_reg[4];
    __half2 dm_reg[4];

    auto load_a_slice = [&](int bk32, uint4* dst_a) {
      const int k0 = bk32 << 5;
#pragma unroll
      for (int p = 0; p < N_A_LOADS; ++p) {
        const int u = p * 32 + lane;
        const int r = u >> 2;
        const int jj = u & 3;
        const int g_m = min(m0 + r, M - 1);
        dst_a[jj * BM + swiz_a(r, jj)] = ldg16nc(X + static_cast<size_t>(g_m) * K + k0 + (jj << 3));
      }
    };

    warp_load_vq6_tile32x128_regs<G_SHIFT>(
        Q4, Q2, DM, n0, warp, N_tot, K, NG, lane, q4_reg, q2_reg, dm_reg);

    for (int bk128 = warp; bk128 < NB128; bk128 += WK) {
      const int next_bk128 = bk128 + WK;
      if constexpr (!GATED) {
        uint4* sm_a = sm.stg.a[warp][0];
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          load_a_slice((bk128 << 2) + ks, sm_a);
          warp_unpack_vq6_ks_s34(q4_reg, q2_reg, dm_reg, ks, lane, sm_b);
          __syncwarp();
          if (ks == 3 && next_bk128 < NB128) {
            warp_load_vq6_tile32x128_regs<G_SHIFT>(
                Q4, Q2, DM, n0, next_bk128, N_tot, K, NG, lane, q4_reg, q2_reg, dm_reg);
          }
          warp_mma_tile_s34<RB, BM>(sm_a, 0, sm_b, rin, lc, acc);
          __syncwarp();
        }
      } else {
        // GATED: load sm_a[0..3] ONCE per BK=128 and reuse across BOTH gate and up!
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          load_a_slice((bk128 << 2) + ks, sm.stg.a[warp][ks]);
        }
        // Pass 1: gate (n0)
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          warp_unpack_vq6_ks_s34(q4_reg, q2_reg, dm_reg, ks, lane, sm_b);
          __syncwarp();
          if (ks == 3) {
            warp_load_vq6_tile32x128_regs<G_SHIFT>(
                Q4, Q2, DM, n0 + N_out, bk128, N_tot, K, NG, lane, q4_reg, q2_reg, dm_reg);
          }
          warp_mma_tile_s34<RB, BM>(sm.stg.a[warp][ks], 0, sm_b, rin, lc, acc);
          __syncwarp();
        }
        // Pass 2: up (n0 + N_out)
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          warp_unpack_vq6_ks_s34(q4_reg, q2_reg, dm_reg, ks, lane, sm_b);
          __syncwarp();
          if (ks == 3 && next_bk128 < NB128) {
            warp_load_vq6_tile32x128_regs<G_SHIFT>(
                Q4, Q2, DM, n0, next_bk128, N_tot, K, NG, lane, q4_reg, q2_reg, dm_reg);
          }
          warp_mma_tile_s34<RB, BM>(sm.stg.a[warp][ks], 0, sm_b, rin, lc, acc_u);
          __syncwarp();
        }
      }
    }
  }

  __syncthreads();
  const int q_grp = (lane >> 2) & 3;
  const int r_base = (lane & 1) | ((lane >> 4) << 2);
  const int c_base = (q_grp << 3) | (lane & 2);
#pragma unroll
  for (int rb = 0; rb < RB; ++rb) {
    const int r0 = rb * 8 + r_base;
    const int r2 = r0 + 2;
    sm.red[0][warp][r0][c_base + 0] = acc[rb][0];
    sm.red[0][warp][r0][c_base + 1] = acc[rb][1];
    sm.red[0][warp][r2][c_base + 0] = acc[rb][2];
    sm.red[0][warp][r2][c_base + 1] = acc[rb][3];
    sm.red[0][warp][r0][c_base + 4] = acc[rb][4];
    sm.red[0][warp][r0][c_base + 5] = acc[rb][5];
    sm.red[0][warp][r2][c_base + 4] = acc[rb][6];
    sm.red[0][warp][r2][c_base + 5] = acc[rb][7];
    if constexpr (GATED) {
      sm.red[1][warp][r0][c_base + 0] = acc_u[rb][0];
      sm.red[1][warp][r0][c_base + 1] = acc_u[rb][1];
      sm.red[1][warp][r2][c_base + 0] = acc_u[rb][2];
      sm.red[1][warp][r2][c_base + 1] = acc_u[rb][3];
      sm.red[1][warp][r0][c_base + 4] = acc_u[rb][4];
      sm.red[1][warp][r0][c_base + 5] = acc_u[rb][5];
      sm.red[1][warp][r2][c_base + 4] = acc_u[rb][6];
      sm.red[1][warp][r2][c_base + 5] = acc_u[rb][7];
    }
  }
  __syncthreads();

  const int m_rem = min(BM, M - m0);
  if constexpr (DP) {
    __shared__ int s_slot;
    if (threadIdx.x == 0) s_slot = static_cast<int>(sm70dp6656::ld_epoch(dp.state) & 1ull);
    __syncthreads();
    const int sl = s_slot;
    const int total_v4 = m_rem * 4;
    for (int idx = threadIdx.x; idx < total_v4; idx += WK * 32) {
      const int r = idx >> 2;
      const int c = (idx & 3) << 3;
      const int gn = n0 + c;
      if (gn >= N_out) continue;
      float v[8];
#pragma unroll
      for (int e = 0; e < 8; ++e) v[e] = sm.red[0][0][r][c + e];
#pragma unroll
      for (int w = 1; w < WK; ++w) {
#pragma unroll
        for (int e = 0; e < 8; ++e) v[e] += sm.red[0][w][r][c + e];
      }
      sm70dp6656::push_u4(
          dp, sl, static_cast<size_t>(m0 + r) * N_out + gn, sm70dp6656::pack8(v));
    }
    return;
  }

  const int total_pairs = m_rem * 16;
  for (int idx = threadIdx.x; idx < total_pairs; idx += WK * 32) {
    const int r = idx >> 4;
    const int c = (idx & 15) << 1;
    const int gn = n0 + c;
    if (gn >= N_out) continue;
    float g0 = sm.red[0][0][r][c];
    float g1 = sm.red[0][0][r][c + 1];
#pragma unroll
    for (int w = 1; w < WK; ++w) {
      g0 += sm.red[0][w][r][c];
      g1 += sm.red[0][w][r][c + 1];
    }
    float out0 = g0;
    float out1 = g1;
    if constexpr (GATED) {
      float u0 = sm.red[1][0][r][c];
      float u1 = sm.red[1][0][r][c + 1];
#pragma unroll
      for (int w = 1; w < WK; ++w) {
        u0 += sm.red[1][w][r][c];
        u1 += sm.red[1][w][r][c + 1];
      }
      out0 = (g0 / (1.0f + __expf(-g0))) * u0;
      out1 = (g1 / (1.0f + __expf(-g1))) * u1;
    }
    __half* yp = Y + static_cast<size_t>(m0 + r) * N_out + gn;
    if (gn + 1 < N_out) {
      *reinterpret_cast<__half2*>(yp) = __floats2half2_rn(out0, out1);
    } else {
      yp[0] = __float2half_rn(out0);
    }
  }
}

// ===========================================================================
// 3. Coalesced BK=128 VQ6 HMMA 2D (BM in {48, 64}, BN_OUT = 64, 128 threads)
//    M-inner, N-outer CTA swizzle for L2 weight reuse across M tiles!
//    Supports plain (!GATED), fused SiLU*Up (GATED=1), and DirectPush (DP=1).
// ===========================================================================
template <int G_SHIFT, int BM, int GATED, int DP, int MIN_BLOCKS>
__global__ void __launch_bounds__(128, MIN_BLOCKS)
k_vq6_hmma_bk128_2d_64(
    const __half* __restrict__ X,
    const uint8_t* __restrict__ Q4,
    const uint8_t* __restrict__ Q2,
    const __half2* __restrict__ DM,
    __half* __restrict__ Y,
    int M,
    int N_out,
    int K,
    int gridM,
    sm70dp6656::DpArgs dp) {
  static_assert(!(GATED && DP), "GATED and DP are mutually exclusive");
  constexpr int BN = 64;
  constexpr int WM = 2;
  constexpr int WN = 2;
  constexpr int NTH = 128;
  constexpr int RB = (BM / WM) / 8;  // 3 for BM=48, 4 for BM=64
  constexpr int N_A_LOADS = (BM * 4 + NTH - 1) / NTH;  // 2 for both BM=48 and BM=64
  constexpr int A_SLICES = GATED ? 4 : 2;

  union SharedBuf {
    struct {
      uint4 a[A_SLICES][4 * BM];
      uint4 b[2][WN][4 * 34];
    } stg;
    __half epi[4][8][32];  // 2048 B for coalesced DP=1 uint4 epilogue
  };
  __shared__ SharedBuf sm;

  // M-inner, N-outer CTA swizzle: all gridM CTAs sharing weight slab hit L2 together!
  const int bm = static_cast<int>(blockIdx.x) % gridM;
  const int bn = static_cast<int>(blockIdx.x) / gridM;
  const int m0 = bm * BM;
  const int n0 = bn * BN;
  if (m0 >= M || n0 >= N_out) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 1;
  const int wn = warp & 1;
  const int m_warp_off = wm * (BM / WM);
  const int rin = (lane & 3) + 4 * (lane >> 4);
  const int lc = 8 * ((lane >> 2) & 3) + rin;
  const int NB128 = K >> 7;
  const int NG = K >> G_SHIFT;
  const int N_tot = GATED ? (N_out * 2) : N_out;
  const size_t s4 = static_cast<size_t>(K >> 1);
  const size_t s2 = static_cast<size_t>(K >> 2);

  // Thread mapping for [64 rows x 128 K] coalesced loads:
  // tid >> 2 = r32 in 0..31, tid & 3 = lane_k in 0..3; 2 rows/thread (p=0 -> wn=0, p=1 -> wn=1)!
  const int r32 = tid >> 2;
  const int lane_k = tid & 3;

  float acc[RB][8];
  float acc_u[GATED ? RB : 1][8];
#pragma unroll
  for (int rb = 0; rb < RB; ++rb) {
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      acc[rb][e] = 0.0f;
      if constexpr (GATED) acc_u[rb][e] = 0.0f;
    }
  }

  uint4 q4_reg[2];
  uint2 q2_reg[2];
  __half2 dm_reg[2];

  auto load_w = [&](int base_n, int bk128) {
    const int k0_4 = (bk128 << 6) + (lane_k << 4);
    const int k0_2 = (bk128 << 5) + (lane_k << 3);
    const int gk = ((bk128 << 2) + lane_k) >> (G_SHIFT - 5);
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int g_row = min(base_n + p * 32 + r32, N_tot - 1);
      q4_reg[p] = ldg16na(Q4 + static_cast<size_t>(g_row) * s4 + k0_4);
      q2_reg[p] = ldg8na(Q2 + static_cast<size_t>(g_row) * s2 + k0_2);
      dm_reg[p] = __ldg(DM + static_cast<size_t>(g_row) * NG + gk);
    }
  };

  auto unpack_w_ks = [&](int ks, int b_stg) {
    const int jj = lane_k;  // 0..3
    const int src = (lane & ~3) | ks;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const uint32_t w0 = __shfl_sync(0xffffffffu, q4_reg[p].x, src);
      const uint32_t w1 = __shfl_sync(0xffffffffu, q4_reg[p].y, src);
      const uint32_t w2 = __shfl_sync(0xffffffffu, q4_reg[p].z, src);
      const uint32_t w3 = __shfl_sync(0xffffffffu, q4_reg[p].w, src);
      const uint32_t ql4 = (jj == 0) ? w0 : (jj == 1) ? w1 : (jj == 2) ? w2 : w3;
      const uint32_t q2x = __shfl_sync(0xffffffffu, q2_reg[p].x, src);
      const uint32_t q2y = __shfl_sync(0xffffffffu, q2_reg[p].y, src);
      const uint32_t qh2 = (jj == 0) ? (q2x & 0xFFFFu) : (jj == 1) ? (q2x >> 16) :
                           (jj == 2) ? (q2y & 0xFFFFu) : (q2y >> 16);
      const uint32_t dmu = __shfl_sync(
          0xffffffffu, *reinterpret_cast<const uint32_t*>(&dm_reg[p]), src);
      const __half2 dmh = *reinterpret_cast<const __half2*>(&dmu);
      const uint4 h = unpack_vq6x8_to_h8(ql4, qh2, __low2half2(dmh), __high2half2(dmh));
      sm.stg.b[b_stg][p][jj * 34 + swiz_b(r32, jj)] = h;
    }
  };

  auto load_a_slice = [&](int bk32, uint4* dst_a) {
    const int k0 = bk32 << 5;
#pragma unroll
    for (int p = 0; p < N_A_LOADS; ++p) {
      const int u = p * NTH + tid;
      if (u < BM * 4) {
        const int r = u >> 2;
        const int jj = u & 3;
        const int g_m = min(m0 + r, M - 1);
        dst_a[jj * BM + swiz_a(r, jj)] = ldg16nc(X + static_cast<size_t>(g_m) * K + k0 + (jj << 3));
      }
    }
  };

  if (NB128 > 0) {
    load_w(n0, 0);
    if constexpr (!GATED) {
      load_a_slice(0, sm.stg.a[0]);
      unpack_w_ks(0, 0);
      __syncthreads();

      for (int bk128 = 0; bk128 < NB128; ++bk128) {
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          const int cur = ks & 1;
          const int nxt = cur ^ 1;
          if (ks < 3) {
            load_a_slice((bk128 << 2) + ks + 1, sm.stg.a[nxt]);
            unpack_w_ks(ks + 1, nxt);
          } else if (bk128 + 1 < NB128) {
            load_w(n0, bk128 + 1);
            load_a_slice(((bk128 + 1) << 2), sm.stg.a[nxt]);
          }
          warp_mma_tile_s34<RB, BM>(sm.stg.a[cur], m_warp_off, sm.stg.b[cur][wn], rin, lc, acc);
          if (ks < 3) {
            __syncthreads();
          } else if (bk128 + 1 < NB128) {
            unpack_w_ks(0, nxt);
            __syncthreads();
          }
        }
      }
    } else {
      // GATED: load sm_a[0..3] ONCE per BK=128 and reuse across gate & up!
      for (int bk128 = 0; bk128 < NB128; ++bk128) {
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          load_a_slice((bk128 << 2) + ks, sm.stg.a[ks]);
        }
        unpack_w_ks(0, 0);
        __syncthreads();

        // Pass 1: gate (n0)
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          const int cur = ks & 1;
          const int nxt = cur ^ 1;
          if (ks < 3) {
            unpack_w_ks(ks + 1, nxt);
          } else {
            load_w(n0 + N_out, bk128);
          }
          warp_mma_tile_s34<RB, BM>(sm.stg.a[ks], m_warp_off, sm.stg.b[cur][wn], rin, lc, acc);
          if (ks < 3) {
            __syncthreads();
          } else {
            unpack_w_ks(0, nxt);
            __syncthreads();
          }
        }

        // Pass 2: up (n0 + N_out)
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          const int cur = ks & 1;
          const int nxt = cur ^ 1;
          if (ks < 3) {
            unpack_w_ks(ks + 1, nxt);
          } else if (bk128 + 1 < NB128) {
            load_w(n0, bk128 + 1);
          }
          warp_mma_tile_s34<RB, BM>(sm.stg.a[ks], m_warp_off, sm.stg.b[cur][wn], rin, lc, acc_u);
          if (ks < 3 || bk128 + 1 < NB128) {
            __syncthreads();
          }
        }
      }
    }
  }

  const int q_grp = (lane >> 2) & 3;
  const int r_in8 = (lane & 1) | ((lane >> 4) << 2);
  const int c_in32 = (q_grp << 3) | (lane & 2);

  if constexpr (DP) {
    __syncthreads();
    __shared__ int s_slot;
    if (tid == 0) s_slot = static_cast<int>(sm70dp6656::ld_epoch(dp.state) & 1ull);
    __syncthreads();
    const int sl = s_slot;
    const int rd_r = lane >> 2;         // 0..7
    const int rd_c = (lane & 3) << 3;   // 0, 8, 16, 24
    const int gn = n0 + wn * 32 + rd_c;
#pragma unroll
    for (int rb = 0; rb < RB; ++rb) {
      const int r2 = r_in8 + 2;
      *reinterpret_cast<__half2*>(&sm.epi[warp][r_in8][c_in32 + 0]) = __floats2half2_rn(acc[rb][0], acc[rb][1]);
      *reinterpret_cast<__half2*>(&sm.epi[warp][r2][c_in32 + 0]) = __floats2half2_rn(acc[rb][2], acc[rb][3]);
      *reinterpret_cast<__half2*>(&sm.epi[warp][r_in8][c_in32 + 4]) = __floats2half2_rn(acc[rb][4], acc[rb][5]);
      *reinterpret_cast<__half2*>(&sm.epi[warp][r2][c_in32 + 4]) = __floats2half2_rn(acc[rb][6], acc[rb][7]);
      __syncwarp();
      const int gr = m0 + m_warp_off + rb * 8 + rd_r;
      if (gr < M && gn < N_out) {
        const uint4 v = *reinterpret_cast<const uint4*>(&sm.epi[warp][rd_r][rd_c]);
        sm70dp6656::push_u4(dp, sl, static_cast<size_t>(gr) * N_out + gn, v);
      }
      __syncwarp();
    }
    return;
  }

  const int r_base = m0 + m_warp_off + r_in8;
  const int c_base = n0 + wn * 32 + c_in32;

  auto write_pair = [&](int gr, int gc, float g0, float g1, float u0, float u1) {
    if (gr < M && gc < N_out) {
      const float o0 = GATED ? ((g0 / (1.0f + __expf(-g0))) * u0) : g0;
      const float o1 = GATED ? ((g1 / (1.0f + __expf(-g1))) * u1) : g1;
      __half* yp = Y + static_cast<size_t>(gr) * N_out + gc;
      if (gc + 1 < N_out) {
        *reinterpret_cast<__half2*>(yp) = __floats2half2_rn(o0, o1);
      } else {
        yp[0] = __float2half_rn(o0);
      }
    }
  };

#pragma unroll
  for (int rb = 0; rb < RB; ++rb) {
    const int gr0 = r_base + rb * 8;
    const int gr2 = gr0 + 2;
    const float* ug = GATED ? acc_u[rb] : acc[rb];
    write_pair(gr0, c_base + 0, acc[rb][0], acc[rb][1], ug[0], ug[1]);
    write_pair(gr2, c_base + 0, acc[rb][2], acc[rb][3], ug[2], ug[3]);
    write_pair(gr0, c_base + 4, acc[rb][4], acc[rb][5], ug[4], ug[5]);
    write_pair(gr2, c_base + 4, acc[rb][6], acc[rb][7], ug[6], ug[7]);
  }
}

// ===========================================================================
// 4. Regime A: Fused VQ6 gate_up + SiLU-and-Mul GEMV (M = 1..6, K >= 512)
//    Shares X loads & sum(X) between gate row r and up row r + I!
// ===========================================================================
template <int G_SHIFT, int M_FIXED, int RN_OUT, int MIN_BLOCKS>
__global__ void __launch_bounds__(128, MIN_BLOCKS)
k_vq6_gemv_gated_wide(
    const __half* __restrict__ X,
    const uint8_t* __restrict__ Q4,
    const uint8_t* __restrict__ Q2,
    const __half2* __restrict__ DM,
    __half* __restrict__ Y,
    int I,
    int K) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row0 = (static_cast<int>(blockIdx.x) * 4 + warp) * RN_OUT;
  if (row0 >= I) return;

  const int NG = K >> G_SHIFT;
  const int K4 = K >> 1;
  const int K2 = K >> 2;
  const int lane_grp = lane >> (G_SHIFT - 4);
  const int lane_off = lane << 4;
  const int lane_off4 = lane << 3;
  const int lane_off2 = lane << 2;
  const int K_main = K & ~511;

  float acc_g[RN_OUT][M_FIXED];
  float acc_u[RN_OUT][M_FIXED];
#pragma unroll
  for (int r = 0; r < RN_OUT; ++r) {
#pragma unroll
    for (int m = 0; m < M_FIXED; ++m) {
      acc_g[r][m] = 0.0f;
      acc_u[r][m] = 0.0f;
    }
  }

  auto step_512 = [&](int k) {
    const int gk = (k >> G_SHIFT) + lane_grp;
    const int k4 = (k >> 1) + lane_off4;
    const int k2 = (k >> 2) + lane_off2;

    uint2 q4g[RN_OUT], q4u[RN_OUT];
    uint32_t q2g[RN_OUT], q2u[RN_OUT];
    float dg[RN_OUT], mg[RN_OUT], du[RN_OUT], mu[RN_OUT];
#pragma unroll
    for (int r = 0; r < RN_OUT; ++r) {
      const int rg = min(row0 + r, I - 1);
      const int ru = rg + I;
      q4g[r] = ldg8na(Q4 + static_cast<size_t>(rg) * K4 + k4);
      q2g[r] = ldg4na(Q2 + static_cast<size_t>(rg) * K2 + k2);
      const float2 dmg = __half22float2(__ldg(DM + static_cast<size_t>(rg) * NG + gk));
      dg[r] = dmg.x; mg[r] = dmg.y;

      q4u[r] = ldg8na(Q4 + static_cast<size_t>(ru) * K4 + k4);
      q2u[r] = ldg4na(Q2 + static_cast<size_t>(ru) * K2 + k2);
      const float2 dmu = __half22float2(__ldg(DM + static_cast<size_t>(ru) * NG + gk));
      du[r] = dmu.x; mu[r] = dmu.y;
    }

    float sx[M_FIXED];
#pragma unroll
    for (int m = 0; m < M_FIXED; ++m) sx[m] = 0.0f;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      float4 xf[M_FIXED];
#pragma unroll
      for (int m = 0; m < M_FIXED; ++m) {
        xf[m] = load_h4_as_f4(X + static_cast<size_t>(m) * K + k + lane_off + s * 4);
        sx[m] += sum4(xf[m]);
      }
#pragma unroll
      for (int r = 0; r < RN_OUT; ++r) {
        const float4 qfg0 = unpack_vq6x4_to_f4(
            vq6_ql2_slice(q4g[r], s), vq6_qh1_slice(q2g[r], s));
        const float4 qfu0 = unpack_vq6x4_to_f4(
            vq6_ql2_slice(q4u[r], s), vq6_qh1_slice(q2u[r], s));
        const float4 qfg = make_float4(qfg0.x * dg[r], qfg0.y * dg[r], qfg0.z * dg[r], qfg0.w * dg[r]);
        const float4 qfu = make_float4(qfu0.x * du[r], qfu0.y * du[r], qfu0.z * du[r], qfu0.w * du[r]);
#pragma unroll
        for (int m = 0; m < M_FIXED; ++m) {
          acc_g[r][m] = dot4(xf[m], qfg, acc_g[r][m]);
          acc_u[r][m] = dot4(xf[m], qfu, acc_u[r][m]);
        }
      }
    }
#pragma unroll
    for (int r = 0; r < RN_OUT; ++r) {
#pragma unroll
      for (int m = 0; m < M_FIXED; ++m) {
        acc_g[r][m] = fmaf(sx[m], mg[r], acc_g[r][m]);
        acc_u[r][m] = fmaf(sx[m], mu[r], acc_u[r][m]);
      }
    }
  };

  for (int k = 0; k < K_main; k += 512) step_512(k);
  if (K_main < K && (K_main + lane_off) < K) step_512(K_main);

#pragma unroll
  for (int r = 0; r < RN_OUT; ++r) {
    const int row = row0 + r;
    if (row >= I) break;
#pragma unroll
    for (int m = 0; m < M_FIXED; ++m) {
      float vg = acc_g[r][m];
      float vu = acc_u[r][m];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        vg += __shfl_xor_sync(0xffffffffu, vg, off);
        vu += __shfl_xor_sync(0xffffffffu, vu, off);
      }
      if (lane == 0) {
        const float out = (vg / (1.0f + __expf(-vg))) * vu;
        Y[static_cast<size_t>(m) * I + row] = __float2half_rn(out);
      }
    }
  }
}

// ===========================================================================
// 5. Regime A Producer DirectPush GEMV (M = 1..4, N = 6656, 4 warps x 2 rows = 8 cols/CTA)
//    Supports VQ6 (down_proj) AND VQ8 (down_proj, o_proj with optional SIG_GATE=1!).
// ===========================================================================
template <int G_SHIFT, int M_FIXED, int MIN_BLOCKS>
__global__ void __launch_bounds__(128, MIN_BLOCKS)
k_vq6_gemv_wide_dp(
    const __half* __restrict__ X,
    const uint8_t* __restrict__ Q4,
    const uint8_t* __restrict__ Q2,
    const __half2* __restrict__ DM,
    int N,
    int K,
    sm70dp6656::DpArgs dp) {
  __shared__ float s_out[M_FIXED][8];
  __shared__ int s_slot;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int cta_row0 = static_cast<int>(blockIdx.x) * 8;
  const int row0 = cta_row0 + warp * 2;
  if (cta_row0 >= N) return;

  if (threadIdx.x == 0) s_slot = static_cast<int>(sm70dp6656::ld_epoch(dp.state) & 1ull);

  const int NG = K >> G_SHIFT;
  const int K4 = K >> 1;
  const int K2 = K >> 2;
  const int lane_grp = lane >> (G_SHIFT - 4);
  const int lane_off = lane << 4;
  const int lane_off4 = lane << 3;
  const int lane_off2 = lane << 2;
  const int K_main = K & ~511;

  float acc[2][M_FIXED];
#pragma unroll
  for (int r = 0; r < 2; ++r)
#pragma unroll
    for (int m = 0; m < M_FIXED; ++m) acc[r][m] = 0.0f;

  auto step_512 = [&](int k) {
    const int gk = (k >> G_SHIFT) + lane_grp;
    const int k4 = (k >> 1) + lane_off4;
    const int k2 = (k >> 2) + lane_off2;
    uint2 q4v[2];
    uint32_t q2v[2];
    float dv[2], mv[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int row = min(row0 + r, N - 1);
      q4v[r] = ldg8na(Q4 + static_cast<size_t>(row) * K4 + k4);
      q2v[r] = ldg4na(Q2 + static_cast<size_t>(row) * K2 + k2);
      const float2 dmf = __half22float2(__ldg(DM + static_cast<size_t>(row) * NG + gk));
      dv[r] = dmf.x; mv[r] = dmf.y;
    }
    float sx[M_FIXED];
#pragma unroll
    for (int m = 0; m < M_FIXED; ++m) sx[m] = 0.0f;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      float4 xf[M_FIXED];
#pragma unroll
      for (int m = 0; m < M_FIXED; ++m) {
        xf[m] = load_h4_as_f4(X + static_cast<size_t>(m) * K + k + lane_off + s * 4);
        sx[m] += sum4(xf[m]);
      }
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const float4 qf0 = unpack_vq6x4_to_f4(
            vq6_ql2_slice(q4v[r], s), vq6_qh1_slice(q2v[r], s));
        const float4 qf = make_float4(qf0.x * dv[r], qf0.y * dv[r], qf0.z * dv[r], qf0.w * dv[r]);
#pragma unroll
        for (int m = 0; m < M_FIXED; ++m) acc[r][m] = dot4(xf[m], qf, acc[r][m]);
      }
    }
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
      for (int m = 0; m < M_FIXED; ++m) acc[r][m] = fmaf(sx[m], mv[r], acc[r][m]);
  };

  for (int k = 0; k < K_main; k += 512) step_512(k);
  if (K_main < K && (K_main + lane_off) < K) step_512(K_main);

#pragma unroll
  for (int r = 0; r < 2; ++r) {
#pragma unroll
    for (int m = 0; m < M_FIXED; ++m) {
      float v = acc[r][m];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
      if (lane == 0) s_out[m][warp * 2 + r] = v;
    }
  }
  __syncthreads();
  if (threadIdx.x < M_FIXED) {
    const int m = threadIdx.x;
    float fv[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) fv[e] = s_out[m][e];
    sm70dp6656::push_u4(
        dp, s_slot, static_cast<size_t>(m) * N + cta_row0, sm70dp6656::pack8(fv));
  }
}

template <int G_SHIFT, int M_FIXED, int SIG_GATE, int MIN_BLOCKS>
__global__ void __launch_bounds__(128, MIN_BLOCKS)
k_vq8_gemv_wide_dp(
    const __half* __restrict__ X,
    const __half* __restrict__ QKVG,
    int64_t qkvg_stride,
    int64_t gate_off,
    const int8_t* __restrict__ Q,
    const __half* __restrict__ D,
    int N,
    int K,
    sm70dp6656::DpArgs dp) {
  __shared__ float s_out[M_FIXED][8];
  __shared__ int s_slot;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int cta_row0 = static_cast<int>(blockIdx.x) * 8;
  const int row0 = cta_row0 + warp * 2;
  if (cta_row0 >= N) return;

  if (threadIdx.x == 0) s_slot = static_cast<int>(sm70dp6656::ld_epoch(dp.state) & 1ull);

  const int NG = K >> G_SHIFT;
  const int lane_grp = lane >> (G_SHIFT - 4);
  const int lane_off = lane << 4;
  const int K_main = K & ~511;

  float acc[2][M_FIXED];
#pragma unroll
  for (int r = 0; r < 2; ++r)
#pragma unroll
    for (int m = 0; m < M_FIXED; ++m) acc[r][m] = 0.0f;

  auto step_512 = [&](int k) {
    const int gk = (k >> G_SHIFT) + lane_grp;
    uint4 qv[2];
    float dv[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int row = min(row0 + r, N - 1);
      qv[r] = ldg16na(Q + static_cast<size_t>(row) * K + k + lane_off);
      dv[r] = __half2float(__ldg(D + static_cast<size_t>(row) * NG + gk));
    }
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      float4 xf[M_FIXED];
#pragma unroll
      for (int m = 0; m < M_FIXED; ++m) {
        const int col = k + lane_off + s * 4;
        if constexpr (SIG_GATE) {
          xf[m] = load_h4_siggate_as_f4(
              X + static_cast<size_t>(m) * K + col,
              QKVG + static_cast<size_t>(m) * qkvg_stride + gate_off + col);
        } else {
          xf[m] = load_h4_as_f4(X + static_cast<size_t>(m) * K + col);
        }
      }
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const float4 qf0 = unpack_i8x4_to_f4(q_word(qv[r], s));
        const float4 qf = make_float4(qf0.x * dv[r], qf0.y * dv[r], qf0.z * dv[r], qf0.w * dv[r]);
#pragma unroll
        for (int m = 0; m < M_FIXED; ++m) acc[r][m] = dot4(xf[m], qf, acc[r][m]);
      }
    }
  };

  for (int k = 0; k < K_main; k += 512) step_512(k);
  if (K_main < K && (K_main + lane_off) < K) step_512(K_main);

#pragma unroll
  for (int r = 0; r < 2; ++r) {
#pragma unroll
    for (int m = 0; m < M_FIXED; ++m) {
      float v = acc[r][m];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
      if (lane == 0) s_out[m][warp * 2 + r] = v;
    }
  }
  __syncthreads();
  if (threadIdx.x < M_FIXED) {
    const int m = threadIdx.x;
    float fv[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) fv[e] = s_out[m][e];
    sm70dp6656::push_u4(
        dp, s_slot, static_cast<size_t>(m) * N + cta_row0, sm70dp6656::pack8(fv));
  }
}

// ===========================================================================
// 6. VQ8 HMMA Split-K Extended: WK in {4, 8}, optional SIG_GATE & DP=1!
//    - WK=8 (256 threads) fixes low-CTA occupancy on qkvg (N=2304, 72 CTAs).
//    - SIG_GATE=1 + DP=1 fuses sigmoid(gate)*attn_out + o_proj + 1-hop NVLink push!
// ===========================================================================
template <int G_SHIFT, int BM, int WK, int SIG_GATE, int DP, int MIN_BLOCKS>
__global__ void __launch_bounds__(WK * 32, MIN_BLOCKS)
k_vq8_hmma_splitk_ext(
    const __half* __restrict__ X,
    const __half* __restrict__ QKVG,
    int64_t qkvg_stride,
    int64_t gate_off,
    const int8_t* __restrict__ Q,
    const __half* __restrict__ D,
    __half* __restrict__ Y,
    int M,
    int N,
    int K,
    sm70dp6656::DpArgs dp) {
  constexpr int RB = BM / 8;
  constexpr int N_A_LOADS = (BM * 4) / 32;

  union SharedBuf {
    struct {
      uint4 a[WK][4 * BM];
      uint4 b[WK][4 * 32];
    } stg;
    float red[WK][BM][32];
  };
  __shared__ SharedBuf sm;

  const int m0 = static_cast<int>(blockIdx.y) * BM;
  const int n0 = static_cast<int>(blockIdx.x) * 32;
  if (m0 >= M || n0 >= N) return;

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int rin = (lane & 3) + 4 * (lane >> 4);
  const int lc = 8 * ((lane >> 2) & 3) + rin;
  const int NB = K >> 5;
  const int NG = K >> G_SHIFT;

  float acc[RB][8];
#pragma unroll
  for (int rb = 0; rb < RB; ++rb)
#pragma unroll
    for (int e = 0; e < 8; ++e) acc[rb][e] = 0.0f;

  uint4* sm_a = sm.stg.a[warp];
  uint4* sm_b = sm.stg.b[warp];

  if (warp < NB) {
    uint4 a_reg[N_A_LOADS];
    uint4 q_reg[2];
    __half2 d_reg[2];

    auto prefetch = [&](int bk) {
      const int k0 = bk << 5;
#pragma unroll
      for (int p = 0; p < N_A_LOADS; ++p) {
        const int u = p * 32 + lane;
        const int r = u >> 2;
        const int jj = u & 3;
        const int g_m = min(m0 + r, M - 1);
        const int col = k0 + (jj << 3);
        const uint4 xv = ldg16nc(X + static_cast<size_t>(g_m) * K + col);
        if constexpr (SIG_GATE) {
          const uint4 gv = ldg16nc(
              QKVG + static_cast<size_t>(g_m) * qkvg_stride + gate_off + col);
          a_reg[p] = apply_siggate_u4(xv, gv);
        } else {
          a_reg[p] = xv;
        }
      }
      warp_load_vq8_tile32_regs<G_SHIFT>(Q, D, n0, bk, N, K, NG, lane, q_reg, d_reg);
    };

    auto commit = [&]() {
#pragma unroll
      for (int p = 0; p < N_A_LOADS; ++p) {
        const int u = p * 32 + lane;
        const int r = u >> 2;
        const int jj = u & 3;
        sm_a[jj * BM + swiz_a(r, jj)] = a_reg[p];
      }
      warp_unpack_store_vq8_b32(q_reg, d_reg, lane, sm_b);
    };

    prefetch(warp);
    for (int bk = warp; bk < NB; bk += WK) {
      commit();
      __syncwarp();
      const int next_bk = bk + WK;
      if (next_bk < NB) prefetch(next_bk);
      warp_mma_tile<RB, BM>(sm_a, 0, sm_b, rin, lc, acc);
      __syncwarp();
    }
  }

  __syncthreads();
  const int q_grp = (lane >> 2) & 3;
  const int r_base = (lane & 1) | ((lane >> 4) << 2);
  const int c_base = (q_grp << 3) | (lane & 2);
#pragma unroll
  for (int rb = 0; rb < RB; ++rb) {
    const int r0 = rb * 8 + r_base;
    const int r2 = r0 + 2;
    sm.red[warp][r0][c_base + 0] = acc[rb][0];
    sm.red[warp][r0][c_base + 1] = acc[rb][1];
    sm.red[warp][r2][c_base + 0] = acc[rb][2];
    sm.red[warp][r2][c_base + 1] = acc[rb][3];
    sm.red[warp][r0][c_base + 4] = acc[rb][4];
    sm.red[warp][r0][c_base + 5] = acc[rb][5];
    sm.red[warp][r2][c_base + 4] = acc[rb][6];
    sm.red[warp][r2][c_base + 5] = acc[rb][7];
  }
  __syncthreads();

  const int m_rem = min(BM, M - m0);
  if constexpr (DP) {
    __shared__ int s_slot;
    if (threadIdx.x == 0) s_slot = static_cast<int>(sm70dp6656::ld_epoch(dp.state) & 1ull);
    __syncthreads();
    const int sl = s_slot;
    const int total_v4 = m_rem * 4;
    for (int idx = threadIdx.x; idx < total_v4; idx += WK * 32) {
      const int r = idx >> 2;
      const int c = (idx & 3) << 3;
      const int gn = n0 + c;
      if (gn >= N) continue;
      float v[8];
#pragma unroll
      for (int e = 0; e < 8; ++e) v[e] = sm.red[0][r][c + e];
#pragma unroll
      for (int w = 1; w < WK; ++w) {
#pragma unroll
        for (int e = 0; e < 8; ++e) v[e] += sm.red[w][r][c + e];
      }
      sm70dp6656::push_u4(
          dp, sl, static_cast<size_t>(m0 + r) * N + gn, sm70dp6656::pack8(v));
    }
    return;
  }

  const int total_pairs = m_rem * 16;
  for (int idx = threadIdx.x; idx < total_pairs; idx += WK * 32) {
    const int r = idx >> 4;
    const int c = (idx & 15) << 1;
    const int gn = n0 + c;
    if (gn >= N) continue;
    float v0 = sm.red[0][r][c];
    float v1 = sm.red[0][r][c + 1];
#pragma unroll
    for (int w = 1; w < WK; ++w) {
      v0 += sm.red[w][r][c];
      v1 += sm.red[w][r][c + 1];
    }
    __half* yp = Y + static_cast<size_t>(m0 + r) * N + gn;
    if (gn + 1 < N) {
      *reinterpret_cast<__half2*>(yp) = __floats2half2_rn(v0, v1);
    } else {
      yp[0] = __float2half_rn(v0);
    }
  }
}

// VQ8 wn2_wk2 (BM=32, BN=64) with DirectPush & optional SIG_GATE for M=33..64!
template <int G_SHIFT, int BM, int SIG_GATE, int MIN_BLOCKS>
__global__ void __launch_bounds__(128, MIN_BLOCKS)
k_vq8_hmma_wn2_wk2_dp(
    const __half* __restrict__ X,
    const __half* __restrict__ QKVG,
    int64_t qkvg_stride,
    int64_t gate_off,
    const int8_t* __restrict__ Q,
    const __half* __restrict__ D,
    int M,
    int N,
    int K,
    sm70dp6656::DpArgs dp) {
  constexpr int RB = BM / 8;
  constexpr int WN = 2;
  constexpr int WK = 2;
  constexpr int N_A_LOADS = (BM * 4 + 63) / 64;

  union SharedBuf {
    struct {
      uint4 a[WK][4 * BM];
      uint4 b[WK][WN][4 * 32];
    } stg;
    float red[WK][BM][64];
  };
  __shared__ SharedBuf sm;

  const int m0 = static_cast<int>(blockIdx.y) * BM;
  const int n0 = static_cast<int>(blockIdx.x) * 64;
  if (m0 >= M || n0 >= N) return;

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int wn = warp & 1;
  const int wk = warp >> 1;
  const int grp_tid = wn * 32 + lane;
  const int rin = (lane & 3) + 4 * (lane >> 4);
  const int lc = 8 * ((lane >> 2) & 3) + rin;
  const int NB = K >> 5;
  const int NG = K >> G_SHIFT;

  float acc[RB][8];
#pragma unroll
  for (int rb = 0; rb < RB; ++rb)
#pragma unroll
    for (int e = 0; e < 8; ++e) acc[rb][e] = 0.0f;

  uint4* sm_a = sm.stg.a[wk];
  uint4* sm_b = sm.stg.b[wk][wn];
  const int n_warp = n0 + wn * 32;

  if (wk < NB) {
    uint4 a_reg[N_A_LOADS];
    uint4 q_reg[2];
    __half2 d_reg[2];

    auto prefetch = [&](int bk) {
      const int k0 = bk << 5;
#pragma unroll
      for (int p = 0; p < N_A_LOADS; ++p) {
        const int u = p * 64 + grp_tid;
        if (u < BM * 4) {
          const int r = u >> 2;
          const int jj = u & 3;
          const int g_m = min(m0 + r, M - 1);
          const int col = k0 + (jj << 3);
          const uint4 xv = ldg16nc(X + static_cast<size_t>(g_m) * K + col);
          if constexpr (SIG_GATE) {
            const uint4 gv = ldg16nc(
                QKVG + static_cast<size_t>(g_m) * qkvg_stride + gate_off + col);
            a_reg[p] = apply_siggate_u4(xv, gv);
          } else {
            a_reg[p] = xv;
          }
        }
      }
      warp_load_vq8_tile32_regs<G_SHIFT>(Q, D, n_warp, bk, N, K, NG, lane, q_reg, d_reg);
    };

    auto commit = [&]() {
#pragma unroll
      for (int p = 0; p < N_A_LOADS; ++p) {
        const int u = p * 64 + grp_tid;
        if (u < BM * 4) {
          const int r = u >> 2;
          const int jj = u & 3;
          sm_a[jj * BM + swiz_a(r, jj)] = a_reg[p];
        }
      }
      warp_unpack_store_vq8_b32(q_reg, d_reg, lane, sm_b);
    };

    prefetch(wk);
    for (int bk = wk; bk < NB; bk += WK) {
      commit();
      bar_sync_n(1 + wk, 64);
      const int next_bk = bk + WK;
      if (next_bk < NB) prefetch(next_bk);
      warp_mma_tile<RB, BM>(sm_a, 0, sm_b, rin, lc, acc);
      bar_sync_n(1 + wk, 64);
    }
  }

  __syncthreads();
  const int q_grp = (lane >> 2) & 3;
  const int r_base = (lane & 1) | ((lane >> 4) << 2);
  const int c_base = wn * 32 + ((q_grp << 3) | (lane & 2));
#pragma unroll
  for (int rb = 0; rb < RB; ++rb) {
    const int r0 = rb * 8 + r_base;
    const int r2 = r0 + 2;
    sm.red[wk][r0][c_base + 0] = acc[rb][0];
    sm.red[wk][r0][c_base + 1] = acc[rb][1];
    sm.red[wk][r2][c_base + 0] = acc[rb][2];
    sm.red[wk][r2][c_base + 1] = acc[rb][3];
    sm.red[wk][r0][c_base + 4] = acc[rb][4];
    sm.red[wk][r0][c_base + 5] = acc[rb][5];
    sm.red[wk][r2][c_base + 4] = acc[rb][6];
    sm.red[wk][r2][c_base + 5] = acc[rb][7];
  }
  __syncthreads();

  __shared__ int s_slot;
  if (threadIdx.x == 0) s_slot = static_cast<int>(sm70dp6656::ld_epoch(dp.state) & 1ull);
  __syncthreads();
  const int sl = s_slot;
  const int m_rem = min(BM, M - m0);
  const int total_v4 = m_rem * 8;
  for (int idx = threadIdx.x; idx < total_v4; idx += 128) {
    const int r = idx >> 3;
    const int c = (idx & 7) << 3;
    const int gn = n0 + c;
    if (gn >= N) continue;
    float v[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) v[e] = sm.red[0][r][c + e] + sm.red[1][r][c + e];
    sm70dp6656::push_u4(
        dp, sl, static_cast<size_t>(m0 + r) * N + gn, sm70dp6656::pack8(v));
  }
}

// Fast BK=32 VQ6 split-K DirectPush for M=17..32 (matches 82 us cfg 2 on down_vq6!).
template <int G_SHIFT, int BM, int WK, int MIN_BLOCKS>
__global__ void __launch_bounds__(WK * 32, MIN_BLOCKS)
k_vq6_hmma_bk32_splitk_dp(
    const __half* __restrict__ X,
    const uint8_t* __restrict__ Q4,
    const uint8_t* __restrict__ Q2,
    const __half2* __restrict__ DM,
    int M,
    int N,
    int K,
    sm70dp6656::DpArgs dp) {
  constexpr int RB = BM / 8;
  constexpr int N_A_LOADS = (BM * 4) / 32;
  union SharedBuf {
    struct {
      uint4 a[WK][4 * BM];
      uint4 b[WK][4 * 32];
    } stg;
    float red[WK][BM][32];
  };
  __shared__ SharedBuf sm;

  const int m0 = static_cast<int>(blockIdx.y) * BM;
  const int n0 = static_cast<int>(blockIdx.x) * 32;
  if (m0 >= M || n0 >= N) return;

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int rin = (lane & 3) + 4 * (lane >> 4);
  const int lc = 8 * ((lane >> 2) & 3) + rin;
  const int NB = K >> 5;
  const int NG = K >> G_SHIFT;

  float acc[RB][8];
#pragma unroll
  for (int rb = 0; rb < RB; ++rb)
#pragma unroll
    for (int e = 0; e < 8; ++e) acc[rb][e] = 0.0f;

  uint4* sm_a = sm.stg.a[warp];
  uint4* sm_b = sm.stg.b[warp];

  if (warp < NB) {
    uint4 a_reg[N_A_LOADS];
    uint4 q4_reg;
    uint2 q2_reg;
    __half2 dm_reg;

    auto prefetch = [&](int bk) {
      const int k0 = bk << 5;
#pragma unroll
      for (int p = 0; p < N_A_LOADS; ++p) {
        const int u = p * 32 + lane;
        const int r = u >> 2;
        const int jj = u & 3;
        const int g_m = min(m0 + r, M - 1);
        a_reg[p] = ldg16nc(X + static_cast<size_t>(g_m) * K + k0 + (jj << 3));
      }
      warp_load_vq6_tile32_regs<G_SHIFT>(Q4, Q2, DM, n0, bk, N, K, NG, lane, q4_reg, q2_reg, dm_reg);
    };
    auto commit = [&]() {
#pragma unroll
      for (int p = 0; p < N_A_LOADS; ++p) {
        const int u = p * 32 + lane;
        const int r = u >> 2;
        const int jj = u & 3;
        sm_a[jj * BM + swiz_a(r, jj)] = a_reg[p];
      }
      warp_unpack_store_vq6_b32(q4_reg, q2_reg, dm_reg, lane, sm_b);
    };

    prefetch(warp);
    for (int bk = warp; bk < NB; bk += WK) {
      commit();
      __syncwarp();
      const int next_bk = bk + WK;
      if (next_bk < NB) prefetch(next_bk);
      warp_mma_tile<RB, BM>(sm_a, 0, sm_b, rin, lc, acc);
      __syncwarp();
    }
  }

  __syncthreads();
  const int q_grp = (lane >> 2) & 3;
  const int r_base = (lane & 1) | ((lane >> 4) << 2);
  const int c_base = (q_grp << 3) | (lane & 2);
#pragma unroll
  for (int rb = 0; rb < RB; ++rb) {
    const int r0 = rb * 8 + r_base;
    const int r2 = r0 + 2;
    sm.red[warp][r0][c_base + 0] = acc[rb][0];
    sm.red[warp][r0][c_base + 1] = acc[rb][1];
    sm.red[warp][r2][c_base + 0] = acc[rb][2];
    sm.red[warp][r2][c_base + 1] = acc[rb][3];
    sm.red[warp][r0][c_base + 4] = acc[rb][4];
    sm.red[warp][r0][c_base + 5] = acc[rb][5];
    sm.red[warp][r2][c_base + 4] = acc[rb][6];
    sm.red[warp][r2][c_base + 5] = acc[rb][7];
  }
  __syncthreads();

  __shared__ int s_slot;
  if (threadIdx.x == 0) s_slot = static_cast<int>(sm70dp6656::ld_epoch(dp.state) & 1ull);
  __syncthreads();
  const int sl = s_slot;
  const int m_rem = min(BM, M - m0);
  const int total_v4 = m_rem * 4;
  for (int idx = threadIdx.x; idx < total_v4; idx += WK * 32) {
    const int r = idx >> 2;
    const int c = (idx & 3) << 3;
    const int gn = n0 + c;
    if (gn >= N) continue;
    float v[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) v[e] = sm.red[0][r][c + e];
#pragma unroll
    for (int w = 1; w < WK; ++w) {
#pragma unroll
      for (int e = 0; e < 8; ++e) v[e] += sm.red[w][r][c + e];
    }
    sm70dp6656::push_u4(
        dp, sl, static_cast<size_t>(m0 + r) * N + gn, sm70dp6656::pack8(v));
  }
}

// ===========================================================================
// 7. Native SM70 Vectorized SiLU-and-Mul (Zero volta-forever emulation!)
//    gate_up [M, 2*I] fp16 -> out [M, I] fp16 (I % 8 == 0).
// ===========================================================================
__global__ void __launch_bounds__(256, 4)
k_sm70_silu_and_mul_v4(
    const __half* __restrict__ gate_up,
    __half* __restrict__ out,
    int M,
    int I) {
  const int n_vec = I >> 3;
  const int64_t total = static_cast<int64_t>(M) * n_vec;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total;
       idx += stride) {
    const int m = static_cast<int>(idx / n_vec);
    const int v = static_cast<int>(idx % n_vec);
    const uint4* row_in = reinterpret_cast<const uint4*>(gate_up + static_cast<size_t>(m) * (2 * I));
    const uint4 gv = row_in[v];
    const uint4 uv = row_in[n_vec + v];
    const __half2* gh = reinterpret_cast<const __half2*>(&gv);
    const __half2* uh = reinterpret_cast<const __half2*>(&uv);
    uint4 ov;
    __half2* oh = reinterpret_cast<__half2*>(&ov);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 gf = __half22float2(gh[i]);
      const float2 uf = __half22float2(uh[i]);
      oh[i] = __floats2half2_rn(
          (gf.x / (1.0f + __expf(-gf.x))) * uf.x,
          (gf.y / (1.0f + __expf(-gf.y))) * uf.y);
    }
    reinterpret_cast<uint4*>(out + static_cast<size_t>(m) * I)[v] = ov;
  }
}

// ===========================================================================
// 8. Dispatchers & PyTorch Entry Points for Extended Kernels
// ===========================================================================
template <class Fn>
inline void set_smem_carveout_100_once(Fn fn) {
  static bool done = false;
  if (!done) {
    cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    done = true;
  }
}

template <int G_SHIFT>
void launch_vq6_hmma_bk128(
    const __half* Xp, const uint8_t* Q4p, const uint8_t* Q2p, const __half2* DMp,
    __half* Yp, int M, int N, int K, int cfg, cudaStream_t st) {
  const sm70dp6656::DpArgs dummy_dp = {{0, 0, 0, 0}, 0, 0};
  switch (cfg) {
    case 10: {
      dim3 grid((N + 31) / 32, (M + 7) / 8);
      k_vq6_hmma_bk128_splitk<G_SHIFT, 8, 4, 0, 0, 4><<<grid, 128, 0, st>>>(
          Xp, Q4p, Q2p, DMp, Yp, M, N, K, dummy_dp);
      return;
    }
    case 11: {
      dim3 grid((N + 31) / 32, (M + 15) / 16);
      k_vq6_hmma_bk128_splitk<G_SHIFT, 16, 4, 0, 0, 4><<<grid, 128, 0, st>>>(
          Xp, Q4p, Q2p, DMp, Yp, M, N, K, dummy_dp);
      return;
    }
    case 12: {
      dim3 grid((N + 31) / 32, (M + 31) / 32);
      k_vq6_hmma_bk128_splitk<G_SHIFT, 32, 4, 0, 0, 2><<<grid, 128, 0, st>>>(
          Xp, Q4p, Q2p, DMp, Yp, M, N, K, dummy_dp);
      return;
    }
    case 13: {
      const int gridM = (M + 47) / 48;
      const int gridN = (N + 63) / 64;
      auto fn = k_vq6_hmma_bk128_2d_64<G_SHIFT, 48, 0, 0, 2>;
      set_smem_carveout_100_once(fn);
      fn<<<gridM * gridN, 128, 0, st>>>(Xp, Q4p, Q2p, DMp, Yp, M, N, K, gridM, dummy_dp);
      return;
    }
    case 14: {
      const int gridM = (M + 63) / 64;
      const int gridN = (N + 63) / 64;
      auto fn = k_vq6_hmma_bk128_2d_64<G_SHIFT, 64, 0, 0, 2>;
      set_smem_carveout_100_once(fn);
      fn<<<gridM * gridN, 128, 0, st>>>(Xp, Q4p, Q2p, DMp, Yp, M, N, K, gridM, dummy_dp);
      return;
    }
    default:
      TORCH_CHECK(false, "launch_vq6_hmma_bk128: invalid cfg ", cfg);
  }
}

template <int G_SHIFT>
void launch_vq6_gated_gemv(
    const __half* Xp, const uint8_t* Q4p, const uint8_t* Q2p, const __half2* DMp,
    __half* Yp, int M, int I, int K, cudaStream_t st) {
  const int grid1 = (I + 3) / 4;
  const int grid2 = (I + 7) / 8;
  switch (M) {
    case 1: k_vq6_gemv_gated_wide<G_SHIFT, 1, 1, 4><<<grid1, 128, 0, st>>>(Xp, Q4p, Q2p, DMp, Yp, I, K); return;
    case 2: k_vq6_gemv_gated_wide<G_SHIFT, 2, 1, 4><<<grid1, 128, 0, st>>>(Xp, Q4p, Q2p, DMp, Yp, I, K); return;
    case 3: k_vq6_gemv_gated_wide<G_SHIFT, 3, 2, 4><<<grid2, 128, 0, st>>>(Xp, Q4p, Q2p, DMp, Yp, I, K); return;
    case 4: k_vq6_gemv_gated_wide<G_SHIFT, 4, 2, 4><<<grid2, 128, 0, st>>>(Xp, Q4p, Q2p, DMp, Yp, I, K); return;
    case 5: k_vq6_gemv_gated_wide<G_SHIFT, 5, 1, 2><<<grid1, 128, 0, st>>>(Xp, Q4p, Q2p, DMp, Yp, I, K); return;
    case 6: k_vq6_gemv_gated_wide<G_SHIFT, 6, 1, 2><<<grid1, 128, 0, st>>>(Xp, Q4p, Q2p, DMp, Yp, I, K); return;
    default: TORCH_CHECK(false, "launch_vq6_gated_gemv: unsupported M=", M);
  }
}

template <int G_SHIFT>
void launch_vq6_gated_hmma(
    const __half* Xp, const uint8_t* Q4p, const uint8_t* Q2p, const __half2* DMp,
    __half* Yp, int M, int I, int K, int cfg, cudaStream_t st) {
  const sm70dp6656::DpArgs dummy_dp = {{0, 0, 0, 0}, 0, 0};
  int sel = cfg;
  if (sel < 0) {
    if (M <= 8) sel = 0;
    else if (M <= 16) sel = 1;
    else if (M <= 32) sel = 2;
    else if (M <= 48) sel = 3;
    else sel = 4;
  }
  switch (sel) {
    case 0: {
      dim3 grid((I + 31) / 32, (M + 7) / 8);
      auto fn = k_vq6_hmma_bk128_splitk<G_SHIFT, 8, 4, 1, 0, 4>;
      set_smem_carveout_100_once(fn);
      fn<<<grid, 128, 0, st>>>(Xp, Q4p, Q2p, DMp, Yp, M, I, K, dummy_dp);
      return;
    }
    case 1: {
      dim3 grid((I + 31) / 32, (M + 15) / 16);
      auto fn = k_vq6_hmma_bk128_splitk<G_SHIFT, 16, 4, 1, 0, 2>;
      set_smem_carveout_100_once(fn);
      fn<<<grid, 128, 0, st>>>(Xp, Q4p, Q2p, DMp, Yp, M, I, K, dummy_dp);
      return;
    }
    case 2: {
      dim3 grid((I + 31) / 32, (M + 31) / 32);
      auto fn = k_vq6_hmma_bk128_splitk<G_SHIFT, 32, 4, 1, 0, 2>;
      set_smem_carveout_100_once(fn);
      fn<<<grid, 128, 0, st>>>(Xp, Q4p, Q2p, DMp, Yp, M, I, K, dummy_dp);
      return;
    }
    case 3: {
      const int gridM = (M + 47) / 48;
      const int gridN = (I + 63) / 64;
      auto fn = k_vq6_hmma_bk128_2d_64<G_SHIFT, 48, 1, 0, 2>;
      set_smem_carveout_100_once(fn);
      fn<<<gridM * gridN, 128, 0, st>>>(Xp, Q4p, Q2p, DMp, Yp, M, I, K, gridM, dummy_dp);
      return;
    }
    case 4: {
      const int gridM = (M + 63) / 64;
      const int gridN = (I + 63) / 64;
      auto fn = k_vq6_hmma_bk128_2d_64<G_SHIFT, 64, 1, 0, 2>;
      set_smem_carveout_100_once(fn);
      fn<<<gridM * gridN, 128, 0, st>>>(Xp, Q4p, Q2p, DMp, Yp, M, I, K, gridM, dummy_dp);
      return;
    }
    default:
      TORCH_CHECK(false, "launch_vq6_gated_hmma: invalid cfg ", sel);
  }
}

template <int G_SHIFT>
void launch_vq8_hmma_wk8(
    const __half* Xp, const int8_t* Qp, const __half* Dp, __half* Yp,
    int M, int N, int K, int cfg, cudaStream_t st) {
  const sm70dp6656::DpArgs dummy_dp = {{0, 0, 0, 0}, 0, 0};
  switch (cfg) {
    case 9: {
      dim3 grid((N + 31) / 32, (M + 7) / 8);
      auto fn = k_vq8_hmma_splitk_ext<G_SHIFT, 8, 8, 0, 0, 2>;
      set_smem_carveout_100_once(fn);
      fn<<<grid, 256, 0, st>>>(Xp, nullptr, 0, 0, Qp, Dp, Yp, M, N, K, dummy_dp);
      return;
    }
    case 10: {
      dim3 grid((N + 31) / 32, (M + 15) / 16);
      auto fn = k_vq8_hmma_splitk_ext<G_SHIFT, 16, 8, 0, 0, 2>;
      set_smem_carveout_100_once(fn);
      fn<<<grid, 256, 0, st>>>(Xp, nullptr, 0, 0, Qp, Dp, Yp, M, N, K, dummy_dp);
      return;
    }
    case 11: {
      dim3 grid((N + 31) / 32, (M + 31) / 32);
      auto fn = k_vq8_hmma_splitk_ext<G_SHIFT, 32, 8, 0, 0, 1>;
      set_smem_carveout_100_once(fn);
      fn<<<grid, 256, 0, st>>>(Xp, nullptr, 0, 0, Qp, Dp, Yp, M, N, K, dummy_dp);
      return;
    }
    default:
      TORCH_CHECK(false, "launch_vq8_hmma_wk8: invalid cfg ", cfg);
  }
}

template <int G_SHIFT>
void launch_vq6_linear_dp(
    const __half* Xp, const uint8_t* Q4p, const uint8_t* Q2p, const __half2* DMp,
    int M, int N, int K, const sm70dp6656::DpArgs& dp, cudaStream_t st) {
  if (M <= 3 && K >= 512 && (K % 64) == 0) {
    const int grid = N / 8;
    if (M == 1) k_vq6_gemv_wide_dp<G_SHIFT, 1, 4><<<grid, 128, 0, st>>>(Xp, Q4p, Q2p, DMp, N, K, dp);
    else if (M == 2) k_vq6_gemv_wide_dp<G_SHIFT, 2, 4><<<grid, 128, 0, st>>>(Xp, Q4p, Q2p, DMp, N, K, dp);
    else k_vq6_gemv_wide_dp<G_SHIFT, 3, 4><<<grid, 128, 0, st>>>(Xp, Q4p, Q2p, DMp, N, K, dp);
    return;
  }
  TORCH_CHECK((K % 128) == 0, "vq6_linear_dp requires K % 128 == 0");
  if (M <= 8) {
    dim3 grid(N / 32, 1);
    k_vq6_hmma_bk128_splitk<G_SHIFT, 8, 4, 0, 1, 4><<<grid, 128, 0, st>>>(
        Xp, Q4p, Q2p, DMp, nullptr, M, N, K, dp);
  } else if (M <= 16) {
    dim3 grid(N / 32, 1);
    k_vq6_hmma_bk128_splitk<G_SHIFT, 16, 4, 0, 1, 4><<<grid, 128, 0, st>>>(
        Xp, Q4p, Q2p, DMp, nullptr, M, N, K, dp);
  } else if (M <= 32) {
    dim3 grid(N / 32, 1);
    k_vq6_hmma_bk32_splitk_dp<G_SHIFT, 32, 4, 2><<<grid, 128, 0, st>>>(
        Xp, Q4p, Q2p, DMp, M, N, K, dp);
  } else if (M <= 48) {
    const int gridN = N / 64;
    auto fn = k_vq6_hmma_bk128_2d_64<G_SHIFT, 48, 0, 1, 2>;
    set_smem_carveout_100_once(fn);
    fn<<<gridN, 128, 0, st>>>(Xp, Q4p, Q2p, DMp, nullptr, M, N, K, 1, dp);
  } else {
    const int gridN = N / 64;
    auto fn = k_vq6_hmma_bk128_2d_64<G_SHIFT, 64, 0, 1, 2>;
    set_smem_carveout_100_once(fn);
    fn<<<gridN, 128, 0, st>>>(Xp, Q4p, Q2p, DMp, nullptr, M, N, K, 1, dp);
  }
}

template <int G_SHIFT, int SIG_GATE>
void launch_vq8_linear_dp(
    const __half* Xp, const __half* Qkvgp, int64_t qkvg_stride, int64_t gate_off,
    const int8_t* Qp, const __half* Dp,
    int M, int N, int K, const sm70dp6656::DpArgs& dp, cudaStream_t st) {
  const int gemv_lim = (K <= 2048) ? 2 : 4;
  if (M <= gemv_lim && K >= 512 && (K % 64) == 0) {
    const int grid = N / 8;
    if (M == 1) k_vq8_gemv_wide_dp<G_SHIFT, 1, SIG_GATE, 4><<<grid, 128, 0, st>>>(Xp, Qkvgp, qkvg_stride, gate_off, Qp, Dp, N, K, dp);
    else if (M == 2) k_vq8_gemv_wide_dp<G_SHIFT, 2, SIG_GATE, 4><<<grid, 128, 0, st>>>(Xp, Qkvgp, qkvg_stride, gate_off, Qp, Dp, N, K, dp);
    else if (M == 3) k_vq8_gemv_wide_dp<G_SHIFT, 3, SIG_GATE, 4><<<grid, 128, 0, st>>>(Xp, Qkvgp, qkvg_stride, gate_off, Qp, Dp, N, K, dp);
    else k_vq8_gemv_wide_dp<G_SHIFT, 4, SIG_GATE, 4><<<grid, 128, 0, st>>>(Xp, Qkvgp, qkvg_stride, gate_off, Qp, Dp, N, K, dp);
    return;
  }
  if (M <= 8) {
    dim3 grid(N / 32, 1);
    k_vq8_hmma_splitk_ext<G_SHIFT, 8, 4, SIG_GATE, 1, 4><<<grid, 128, 0, st>>>(
        Xp, Qkvgp, qkvg_stride, gate_off, Qp, Dp, nullptr, M, N, K, dp);
  } else if (M <= 16) {
    dim3 grid(N / 32, 1);
    k_vq8_hmma_splitk_ext<G_SHIFT, 16, 4, SIG_GATE, 1, 4><<<grid, 128, 0, st>>>(
        Xp, Qkvgp, qkvg_stride, gate_off, Qp, Dp, nullptr, M, N, K, dp);
  } else if (M <= 32) {
    dim3 grid(N / 32, 1);
    k_vq8_hmma_splitk_ext<G_SHIFT, 32, 4, SIG_GATE, 1, 2><<<grid, 128, 0, st>>>(
        Xp, Qkvgp, qkvg_stride, gate_off, Qp, Dp, nullptr, M, N, K, dp);
  } else {
    dim3 grid(N / 64, (M + 31) / 32);
    k_vq8_hmma_wn2_wk2_dp<G_SHIFT, 32, SIG_GATE, 2><<<grid, 128, 0, st>>>(
        Xp, Qkvgp, qkvg_stride, gate_off, Qp, Dp, M, N, K, dp);
  }
}

void sm70_silu_and_mul_out(const torch::Tensor& gate_up, torch::Tensor& out) {
  TORCH_CHECK(gate_up.is_cuda() && gate_up.dtype() == torch::kFloat16 && gate_up.is_contiguous() && gate_up.dim() == 2);
  TORCH_CHECK(out.is_cuda() && out.dtype() == torch::kFloat16 && out.is_contiguous() && out.dim() == 2);
  const int M = static_cast<int>(gate_up.size(0));
  const int I = static_cast<int>(out.size(1));
  TORCH_CHECK(gate_up.size(1) == 2 * I && out.size(0) == M && (I % 8) == 0);
  if (M == 0 || I == 0) return;
  const at::cuda::OptionalCUDAGuard guard(gate_up.device());
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const int64_t total = static_cast<int64_t>(M) * (I >> 3);
  const unsigned grid = static_cast<unsigned>(std::min<int64_t>((total + 255) / 256, 65535));
  k_sm70_silu_and_mul_v4<<<grid, 256, 0, st>>>(
      reinterpret_cast<const __half*>(gate_up.data_ptr<at::Half>()),
      reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
      M, I);
}

void vq6_gated_linear_out(
    const torch::Tensor& x,
    const torch::Tensor& q4,
    const torch::Tensor& q2,
    const torch::Tensor& dm_f16,
    torch::Tensor& out,
    int group_size,
    int cfg) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kFloat16 && x.is_contiguous() && x.dim() == 2);
  TORCH_CHECK(q4.is_cuda() && q4.dtype() == torch::kUInt8 && q4.is_contiguous() && q4.dim() == 2);
  TORCH_CHECK(q2.is_cuda() && q2.dtype() == torch::kUInt8 && q2.is_contiguous() && q2.dim() == 2);
  TORCH_CHECK(dm_f16.is_cuda() && dm_f16.dtype() == torch::kFloat16 && dm_f16.is_contiguous());
  TORCH_CHECK(out.is_cuda() && out.dtype() == torch::kFloat16 && out.is_contiguous() && out.dim() == 2);
  TORCH_CHECK(group_size == 32 || group_size == 64);

  const int M = static_cast<int>(x.size(0));
  const int K = static_cast<int>(x.size(1));
  const int N = static_cast<int>(q4.size(0));
  const int I = N / 2;
  TORCH_CHECK((N % 2) == 0 && (K % 128) == 0 && q4.size(1) == K / 2 &&
                  q2.size(0) == N && q2.size(1) == K / 4 &&
                  dm_f16.numel() == static_cast<int64_t>(N) * (K / group_size) * 2 &&
                  out.size(0) == M && out.size(1) == I,
              "vq6_gated_linear shape mismatch");
  if (M == 0 || I == 0) return;

  const at::cuda::OptionalCUDAGuard guard(x.device());
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const __half* Xp = reinterpret_cast<const __half*>(x.data_ptr<at::Half>());
  const uint8_t* Q4p = q4.data_ptr<uint8_t>();
  const uint8_t* Q2p = q2.data_ptr<uint8_t>();
  const __half2* DMp = reinterpret_cast<const __half2*>(dm_f16.data_ptr<at::Half>());
  __half* Yp = reinterpret_cast<__half*>(out.data_ptr<at::Half>());

  const bool use_gemv = (cfg == -2) || (cfg < 0 && M <= 3 && K >= 512);
  if (use_gemv && M <= 6) {
    if (group_size == 64) launch_vq6_gated_gemv<6>(Xp, Q4p, Q2p, DMp, Yp, M, I, K, st);
    else launch_vq6_gated_gemv<5>(Xp, Q4p, Q2p, DMp, Yp, M, I, K, st);
    return;
  }
  const int hcfg = (cfg < 0) ? -1 : cfg;
  if (group_size == 64) launch_vq6_gated_hmma<6>(Xp, Q4p, Q2p, DMp, Yp, M, I, K, hcfg, st);
  else launch_vq6_gated_hmma<5>(Xp, Q4p, Q2p, DMp, Yp, M, I, K, hcfg, st);
}

void vq6_linear_dp_op(
    const torch::Tensor& x,
    const torch::Tensor& q4,
    const torch::Tensor& q2,
    const torch::Tensor& dm_f16,
    int group_size,
    int64_t p0, int64_t p1, int64_t p2, int64_t p3,
    int64_t state_ptr, int64_t rank) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kFloat16 && x.is_contiguous() && x.dim() == 2);
  const int M = static_cast<int>(x.size(0));
  const int K = static_cast<int>(x.size(1));
  const int N = static_cast<int>(q4.size(0));
  TORCH_CHECK(M > 0 && M <= sm70dp6656::kMaxM && N == sm70dp6656::kHidden);
  const at::cuda::OptionalCUDAGuard guard(x.device());
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  sm70dp6656::DpArgs dp = {
      {static_cast<uint64_t>(p0), static_cast<uint64_t>(p1),
       static_cast<uint64_t>(p2), static_cast<uint64_t>(p3)},
      static_cast<uint64_t>(state_ptr),
      static_cast<int>(rank)};
  const __half* Xp = reinterpret_cast<const __half*>(x.data_ptr<at::Half>());
  const __half2* DMp = reinterpret_cast<const __half2*>(dm_f16.data_ptr<at::Half>());
  if (group_size == 64) launch_vq6_linear_dp<6>(Xp, q4.data_ptr<uint8_t>(), q2.data_ptr<uint8_t>(), DMp, M, N, K, dp, st);
  else launch_vq6_linear_dp<5>(Xp, q4.data_ptr<uint8_t>(), q2.data_ptr<uint8_t>(), DMp, M, N, K, dp, st);
}

void vq8_linear_dp_op(
    const torch::Tensor& x,
    const torch::Tensor& q_i8,
    const torch::Tensor& d_f16,
    int group_size,
    int64_t p0, int64_t p1, int64_t p2, int64_t p3,
    int64_t state_ptr, int64_t rank) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kFloat16 && x.is_contiguous() && x.dim() == 2);
  const int M = static_cast<int>(x.size(0));
  const int K = static_cast<int>(x.size(1));
  const int N = static_cast<int>(q_i8.size(0));
  TORCH_CHECK(M > 0 && M <= sm70dp6656::kMaxM && N == sm70dp6656::kHidden);
  const at::cuda::OptionalCUDAGuard guard(x.device());
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  sm70dp6656::DpArgs dp = {
      {static_cast<uint64_t>(p0), static_cast<uint64_t>(p1),
       static_cast<uint64_t>(p2), static_cast<uint64_t>(p3)},
      static_cast<uint64_t>(state_ptr),
      static_cast<int>(rank)};
  const __half* Xp = reinterpret_cast<const __half*>(x.data_ptr<at::Half>());
  const __half* Dp = reinterpret_cast<const __half*>(d_f16.data_ptr<at::Half>());
  if (group_size == 64) launch_vq8_linear_dp<6, 0>(Xp, nullptr, 0, 0, q_i8.data_ptr<int8_t>(), Dp, M, N, K, dp, st);
  else launch_vq8_linear_dp<5, 0>(Xp, nullptr, 0, 0, q_i8.data_ptr<int8_t>(), Dp, M, N, K, dp, st);
}

void vq8_linear_siggate_dp_op(
    const torch::Tensor& attn_out,
    const torch::Tensor& qkvg,
    int64_t gate_off,
    const torch::Tensor& q_i8,
    const torch::Tensor& d_f16,
    int group_size,
    int64_t p0, int64_t p1, int64_t p2, int64_t p3,
    int64_t state_ptr, int64_t rank) {
  TORCH_CHECK(attn_out.is_cuda() && attn_out.dtype() == torch::kFloat16 && attn_out.is_contiguous() && attn_out.dim() == 2);
  TORCH_CHECK(qkvg.is_cuda() && qkvg.dtype() == torch::kFloat16 && qkvg.is_contiguous() && qkvg.dim() == 2);
  const int M = static_cast<int>(attn_out.size(0));
  const int K = static_cast<int>(attn_out.size(1));
  const int N = static_cast<int>(q_i8.size(0));
  TORCH_CHECK(M > 0 && M <= sm70dp6656::kMaxM && N == sm70dp6656::kHidden && qkvg.size(0) == M);
  TORCH_CHECK(gate_off >= 0 && gate_off + K <= qkvg.size(1) && (gate_off % 8) == 0);
  const at::cuda::OptionalCUDAGuard guard(attn_out.device());
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  sm70dp6656::DpArgs dp = {
      {static_cast<uint64_t>(p0), static_cast<uint64_t>(p1),
       static_cast<uint64_t>(p2), static_cast<uint64_t>(p3)},
      static_cast<uint64_t>(state_ptr),
      static_cast<int>(rank)};
  const __half* Xp = reinterpret_cast<const __half*>(attn_out.data_ptr<at::Half>());
  const __half* Gp = reinterpret_cast<const __half*>(qkvg.data_ptr<at::Half>());
  const __half* Dp = reinterpret_cast<const __half*>(d_f16.data_ptr<at::Half>());
  if (group_size == 64) launch_vq8_linear_dp<6, 1>(Xp, Gp, qkvg.stride(0), gate_off, q_i8.data_ptr<int8_t>(), Dp, M, N, K, dp, st);
  else launch_vq8_linear_dp<5, 1>(Xp, Gp, qkvg.stride(0), gate_off, q_i8.data_ptr<int8_t>(), Dp, M, N, K, dp, st);
}
