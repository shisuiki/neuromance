// SPDX-License-Identifier: Apache-2.0
// sm70_attn_mq_d128.cuh - Volta (sm_70) HMMA.884 Tensor-Core Split-K Multi-Query
// Paged Attention for HD = 128, FP8 E4M3FN KV cache!
//
// Ported directly from Q27B's attn_mq.cu:
//   - Branchless bit-exact E4M3FN * 2^-8 -> FP16x2 decode (`e4m3x4`, 6 ALU ops/4 bytes,
//     exact across ALL normal AND subnormal finite E4M3FN values; 2^-8 absorbed into
//     `sl2 = softmax_scale * k_scale * 256 * LOG2E` and `vsc = v_scale * 256`!).
//   - Volta Tensor Core `mma.sync.aligned.m8n8k4` for BOTH QK (row.col) and PV (row.row)
//     — 8x compute throughput over scalar FP32 FMA, pushing long-context attention to the
//     true V100 HBM bandwidth roofline (~10x faster at B=16, L=16K!).
//   - Supports ANY G (Muse-Glimmer TP4 G=8 -> exact M=8 mma tile even at Q=1 decode!),
//     ANY block_size (16, 32, 64, ...), Causal OR Non-Causal (DFlash2 draft), and
//     Sliding Window (window_left >= 0) OR Full Attention (window_left < 0).
//
// Geometry: NW = 2 warps/CTA (64 threads), D = HD / NW = 64 dims/warp, TILE = 32 KV tokens.
//   RG in {1, 2, 4} -> BQ = 8*RG query rows per CTA (8, 16, or 32 rows; tiled via blockIdx.y
//   for Q*G > 32, e.g. DFlash2 K=15 verify Q=16, G=8 -> 4 q_tiles of 32 rows!).
//
// Included inside anonymous namespace of sm70_muse_kernels.cu.
#pragma once

namespace attnmq128 {

constexpr int HD = 128;
constexpr int NW = 2;
constexpr int NT = 32 * NW;     // 64 threads/CTA
constexpr int D = HD / NW;      // 64 dims/warp
constexpr int KU = D / 16;      // 4 uint4s (64B) K per lane
constexpr int DQ = D / 4;       // 16
constexpr int DH = D / 8;       // 8 bytes V per lane per token
constexpr int NB = D / 32;      // 2 mma N-blocks/warp
constexpr int VW = DH / 4;      // 2 uint32s (8B) V per lane per token
constexpr int TILE = 32;        // 32 KV tokens per tile
constexpr int QS = HD + 8;      // 136 halfs (zero bank conflicts)
constexpr int PS = TILE + 8;    // 40 halfs (zero bank conflicts)
constexpr float kLog2E = 1.4426950408889634074f;
constexpr float kLn2 = 0.6931471805599453094f;

__device__ __forceinline__ void mma_rc(
    float* d, unsigned a0, unsigned a1, unsigned b0, unsigned b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
        "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_rr(
    float* d, unsigned a0, unsigned a1, unsigned b0, unsigned b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
        "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint4 ldg16(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

__device__ __forceinline__ uint2 ldg8(const void* p) {
  uint2 v;
  asm volatile("ld.global.nc.v2.u32 {%0,%1}, [%2];"
               : "=r"(v.x), "=r"(v.y)
               : "l"(p));
  return v;
}

// Branchless bit-exact E4M3FN x 4 -> two FP16x2 = exact(E4M3FN * 2^-8) (normal + subnormal!).
__device__ __forceinline__ void e4m3x4(unsigned w, unsigned& lo, unsigned& hi) {
  const unsigned x0 = __byte_perm(w, 0u, 0x1404u);
  const unsigned x1 = __byte_perm(w, 0u, 0x3424u);
  lo = (x0 & 0x80008000u) | ((x0 >> 1) & 0x3F803F80u);
  hi = (x1 & 0x80008000u) | ((x1 >> 1) & 0x3F803F80u);
}

template <int RG, bool kCausal>
__global__ void __launch_bounds__(NT, 4)
k_sm70_attn_mq_fp8_d128(
    const __half* __restrict__ Q,            // [num_reqs * q_per_req, num_q_heads, 128]
    const uint8_t* __restrict__ K_cache,     // [num_blocks, block_size, num_kv_heads, 128]
    const uint8_t* __restrict__ V_cache,     // [num_blocks, block_size, num_kv_heads, 128]
    const int32_t* __restrict__ block_table, // [num_reqs, max_blocks]
    const int32_t* __restrict__ seq_lens,    // [num_reqs]
    __half* __restrict__ Out,                // [num_reqs * q_per_req, num_q_heads, 128] (num_splits==1)
    float* __restrict__ PartO,               // [total_rh, num_splits, 128] (num_splits>1)
    float* __restrict__ PartM,               // [total_rh, num_splits]
    float* __restrict__ PartL,               // [total_rh, num_splits]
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
    float sl2,                               // softmax_scale * k_scale * 256.0f * LOG2E
    float vsc) {                             // v_scale * 256.0f
  constexpr int R = 8 * RG;                  // query rows handled by this CTA (8, 16, or 32)
  constexpr int RGW = (RG + NW - 1) / NW;    // row groups owned by each warp for softmax

  __shared__ __align__(16) __half Qs[R * QS];
  __shared__ __align__(16) float Xs[NW * RG * 32 * 8];
  __shared__ __align__(16) __half Ps[R * PS];
  __shared__ float As[R];
  __shared__ float MLs[R * 2];

  const int split_id = blockIdx.x;
  const int q_tile = blockIdx.y;
  const int rh = blockIdx.z;
  const int req = rh / num_kv_heads;
  const int kv_head = rh % num_kv_heads;
  if (req >= num_reqs) return;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wi = tid >> 5;  // 0 or 1
  const int Q_TOT = q_per_req * G;
  const int r_base_tile = q_tile * R;
  if (r_base_tile >= Q_TOT) return;

  const int sl = seq_lens[req];
  const int32_t* bt_req = block_table + static_cast<int64_t>(req) * max_blocks;

  auto row_head_idx = [&](int r_loc) -> int64_t {
    const int ql = r_base_tile + r_loc;
    const int q_pos = ql / G;
    const int g_idx = ql % G;
    const int qh = kv_head * G + g_idx;
    const int grow = req * q_per_req + q_pos;
    return static_cast<int64_t>(grow) * num_q_heads + qh;
  };

  // Stage Q rows [r_base_tile .. r_base_tile + R - 1] into Qs[R][QS] fp16.
  constexpr int QN = R * (HD / 8);  // total uint4s to stage
  for (int i = tid; i < QN; i += NT) {
    const int r_loc = i / (HD / 8);
    const int c = (i % (HD / 8)) * 8;
    const int ql = r_base_tile + r_loc;
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (ql < Q_TOT && sl > 0) {
      v = *reinterpret_cast<const uint4*>(Q + row_head_idx(r_loc) * HD + c);
    }
    *reinterpret_cast<uint4*>(Qs + r_loc * QS + c) = v;
  }

  // Union KV span across this request's queries (aligned to 16-tok block boundary for fast indexing).
  const int earliest_end = kCausal ? max(0, sl - (q_per_req - 1)) : max(0, sl);
  const int union_start_raw =
      (window_left >= 0) ? max(0, earliest_end - 1 - window_left) : 0;
  const int union_start = union_start_raw & ~15;
  const int union_end = max(0, sl);
  const int union_len = max(0, union_end - union_start);

  const int n_tiles_total = (union_len + TILE - 1) / TILE;
  const int tiles_per_split = (n_tiles_total + num_splits - 1) / num_splits;
  const int t0 = split_id * tiles_per_split;
  const int t1 = min(n_tiles_total, t0 + tiles_per_split);

  const int qp = (lane >> 2) & 3;
  const int hi = (lane >> 4) & 1;
  const int l3 = lane & 3;
  const int arow = l3 + 4 * hi;          // A row & B col inside 8x8 tile
  const int r0 = (lane & 1) + 4 * hi;    // C rows r0, r0 + 2
  const int c0 = lane & 2;               // C cols c0, c0+1, c0+4, c0+5
  const int dim0 = D * wi;               // 0 or 64
  const int ktok = 8 * qp + arow;        // 0..31: this lane's token for QK
  const int vdim = dim0 + DQ * qp + DH * hi;  // this lane's 8 bytes of V for PV

  // Per-row [q_start, q_end) for the softmax rows owned by this warp.
  int stA[RGW], enA[RGW], stB[RGW], enB[RGW];
#pragma unroll
  for (int u = 0; u < RGW; ++u) {
    const int g = wi + u * NW;
    const int qlA = r_base_tile + g * 8 + r0;
    const int qlB = qlA + 2;
    if (g < RG && qlA < Q_TOT && sl > 0) {
      const int qpA = qlA / G;
      const int qeA = kCausal ? max(0, sl - (q_per_req - 1 - qpA)) : sl;
      enA[u] = qeA;
      stA[u] = (window_left >= 0) ? max(0, qeA - 1 - window_left) : 0;
    } else {
      stA[u] = 0; enA[u] = 0;
    }
    if (g < RG && qlB < Q_TOT && sl > 0) {
      const int qpB = qlB / G;
      const int qeB = kCausal ? max(0, sl - (q_per_req - 1 - qpB)) : sl;
      enB[u] = qeB;
      stB[u] = (window_left >= 0) ? max(0, qeB - 1 - window_left) : 0;
    } else {
      stB[u] = 0; enB[u] = 0;
    }
  }

  float o[RG][NB][8];
#pragma unroll
  for (int g = 0; g < RG; ++g)
#pragma unroll
    for (int j = 0; j < NB; ++j)
#pragma unroll
      for (int e = 0; e < 8; ++e) o[g][j][e] = 0.0f;

  float m0[RGW], m2[RGW], l0[RGW], l2[RGW];
#pragma unroll
  for (int u = 0; u < RGW; ++u) {
    m0[u] = -INFINITY; m2[u] = -INFINITY;
    l0[u] = 0.0f; l2[u] = 0.0f;
  }

  const int64_t h_off = static_cast<int64_t>(kv_head) * kb_s2;

  auto load_k = [&](int tok0, uint4 (&kr)[KU]) {
    const int tok = tok0 + ktok;
    if (tok < union_end) {
      const int blk_idx = tok / block_size;
      const int blk_off = tok - blk_idx * block_size;
      const int64_t pg = static_cast<int64_t>(__ldg(bt_req + blk_idx));
      const uint8_t* kp = K_cache + pg * kb_s0 + static_cast<int64_t>(blk_off) * kb_s1 + h_off + dim0;
#pragma unroll
      for (int i = 0; i < KU; ++i) kr[i] = ldg16(kp + 16 * i);
    } else {
#pragma unroll
      for (int i = 0; i < KU; ++i) kr[i] = make_uint4(0u, 0u, 0u, 0u);
    }
  };

  auto load_v = [&](int tok0, unsigned (&vr)[8][VW]) {
    // Support arbitrary block_size (>= 16): tokens 0..15 and 16..31 may live in 2 pages.
    int cur_blk = -1;
    const uint8_t* vp_blk = nullptr;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int tok = tok0 + 4 * i + l3;
      if (tok < union_end) {
        const int blk_idx = tok / block_size;
        const int blk_off = tok - blk_idx * block_size;
        if (blk_idx != cur_blk) {
          cur_blk = blk_idx;
          const int64_t pg = static_cast<int64_t>(__ldg(bt_req + blk_idx));
          vp_blk = V_cache + pg * kb_s0 + h_off + vdim;
        }
        const uint2 v2 = ldg8(vp_blk + static_cast<int64_t>(blk_off) * kb_s1);
        vr[i][0] = v2.x;
        vr[i][1] = v2.y;
      } else {
        vr[i][0] = 0u;
        vr[i][1] = 0u;
      }
    }
  };

  __syncthreads();  // Qs ready

  if (t0 < t1) {
    const __half* qa = Qs + arow * QS + dim0;
    uint4 kr[KU];
    unsigned vr[8][VW];
    load_k(union_start + t0 * TILE, kr);
    load_v(union_start + t0 * TILE, vr);

    for (int t = t0; t < t1; ++t) {
      const int tok0 = union_start + t * TILE;
      const bool has_next = (t + 1 < t1);

      // ---- 1. QK via HMMA.884 (row.col): one K decode feeds all RG row groups! ----
      float sc[RG][8];
      float sx[8];
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        sx[e] = 0.0f;
#pragma unroll
        for (int g = 0; g < RG; ++g) sc[g][e] = 0.0f;
      }
#pragma unroll
      for (int i = 0; i < KU; ++i) {
        const unsigned w[4] = {kr[i].x, kr[i].y, kr[i].z, kr[i].w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          unsigned b0, b1;
          e4m3x4(w[j], b0, b1);
#pragma unroll
          for (int g = 0; g < RG; ++g) {
            const uint2 a = *reinterpret_cast<const uint2*>(qa + g * 8 * QS + 4 * (4 * i + j));
            mma_rc((RG == 1 && (i & 1)) ? sx : sc[g], a.x, a.y, b0, b1);
          }
        }
      }
      // Overlap next tile's K load with softmax!
      if (has_next) load_k(tok0 + TILE, kr);
      if constexpr (RG == 1) {
#pragma unroll
        for (int e = 0; e < 8; ++e) sc[0][e] += sx[e];
      }
#pragma unroll
      for (int g = 0; g < RG; ++g) {
        float* xw = Xs + ((wi * RG + g) * 32 + lane) * 8;
        *reinterpret_cast<float4*>(xw) = make_float4(sc[g][0], sc[g][1], sc[g][2], sc[g][3]);
        *reinterpret_cast<float4*>(xw + 4) = make_float4(sc[g][4], sc[g][5], sc[g][6], sc[g][7]);
      }
      __syncthreads();

      // ---- 2. Softmax of owned row groups (warp 0 handles g=0,2..; warp 1 handles g=1,3..) ----
#pragma unroll
      for (int u = 0; u < RGW; ++u) {
        const int g = wi + u * NW;
        if (g < RG) {
          float sv[8];
          const float* x0 = Xs + (g * 32 + lane) * 8;
          const float* x1 = Xs + ((RG + g) * 32 + lane) * 8;
          const float4 a0 = *reinterpret_cast<const float4*>(x0);
          const float4 c0v = *reinterpret_cast<const float4*>(x0 + 4);
          const float4 a1 = *reinterpret_cast<const float4*>(x1);
          const float4 c1v = *reinterpret_cast<const float4*>(x1 + 4);
          sv[0] = a0.x + a1.x; sv[1] = a0.y + a1.y; sv[2] = a0.z + a1.z; sv[3] = a0.w + a1.w;
          sv[4] = c0v.x + c1v.x; sv[5] = c0v.y + c1v.y; sv[6] = c0v.z + c1v.z; sv[7] = c0v.w + c1v.w;

          const int cb = tok0 + 8 * qp + c0;
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            const int col = cb + (e & 1) + (e & 4);
            const int qs = (e & 2) ? stB[u] : stA[u];
            const int qe = (e & 2) ? enB[u] : enA[u];
            sv[e] = (col >= qs && col < qe) ? (sv[e] * sl2) : -INFINITY;
          }
          float x0m = fmaxf(fmaxf(sv[0], sv[1]), fmaxf(sv[4], sv[5]));
          float x2m = fmaxf(fmaxf(sv[2], sv[3]), fmaxf(sv[6], sv[7]));
#pragma unroll
          for (int d = 2; d <= 8; d <<= 1) {
            x0m = fmaxf(x0m, __shfl_xor_sync(0xffffffffu, x0m, d));
            x2m = fmaxf(x2m, __shfl_xor_sync(0xffffffffu, x2m, d));
          }
          const float n0 = fmaxf(m0[u], x0m);
          const float n2 = fmaxf(m2[u], x2m);
          const float a0s = (m0[u] == -INFINITY) ? 0.0f : exp2f(m0[u] - n0);
          const float a2s = (m2[u] == -INFINITY) ? 0.0f : exp2f(m2[u] - n2);
          const float z0 = (n0 == -INFINITY) ? 0.0f : n0;
          const float z2 = (n2 == -INFINITY) ? 0.0f : n2;
          float p[8];
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            const float diff = sv[e] - ((e & 2) ? z2 : z0);
            p[e] = (sv[e] == -INFINITY) ? 0.0f : exp2f(diff);
          }
          l0[u] = l0[u] * a0s + (p[0] + p[1]) + (p[4] + p[5]);
          l2[u] = l2[u] * a2s + (p[2] + p[3]) + (p[6] + p[7]);
          m0[u] = n0;
          m2[u] = n2;

          __half* Pg = Ps + g * 8 * PS;
          const int pc = 8 * qp + c0;
          *reinterpret_cast<__half2*>(Pg + r0 * PS + pc) = __floats2half2_rn(p[0], p[1]);
          *reinterpret_cast<__half2*>(Pg + r0 * PS + pc + 4) = __floats2half2_rn(p[4], p[5]);
          *reinterpret_cast<__half2*>(Pg + (r0 + 2) * PS + pc) = __floats2half2_rn(p[2], p[3]);
          *reinterpret_cast<__half2*>(Pg + (r0 + 2) * PS + pc + 4) = __floats2half2_rn(p[6], p[7]);
          if ((lane & 14) == 0) {
            As[g * 8 + r0] = a0s;
            As[g * 8 + r0 + 2] = a2s;
          }
        }
      }
      __syncthreads();

      // ---- 3. PV via HMMA.884 (row.row): rescale O, then accumulate P @ V ----
#pragma unroll
      for (int g = 0; g < RG; ++g) {
        const float a0s = As[g * 8 + r0];
        const float a2s = As[g * 8 + r0 + 2];
#pragma unroll
        for (int j = 0; j < NB; ++j)
#pragma unroll
          for (int e = 0; e < 8; ++e) o[g][j][e] *= (e & 2) ? a2s : a0s;
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        uint2 a[RG];
#pragma unroll
        for (int g = 0; g < RG; ++g) {
          a[g] = *reinterpret_cast<const uint2*>(Ps + (g * 8 + arow) * PS + 4 * i);
        }
#pragma unroll
        for (int j = 0; j < NB; ++j) {
          unsigned b0, b1;
          e4m3x4(vr[i][j], b0, b1);
#pragma unroll
          for (int g = 0; g < RG; ++g) mma_rr(o[g][j], a[g].x, a[g].y, b0, b1);
        }
      }
      if (has_next) load_v(tok0 + TILE, vr);
    }
  }

  // Finalize per-row (max, sum) into MLs[R][2].
#pragma unroll
  for (int u = 0; u < RGW; ++u) {
    const int g = wi + u * NW;
    if (g < RG) {
#pragma unroll
      for (int d = 2; d <= 8; d <<= 1) {
        l0[u] += __shfl_xor_sync(0xffffffffu, l0[u], d);
        l2[u] += __shfl_xor_sync(0xffffffffu, l2[u], d);
      }
      if ((lane & 14) == 0) {
        MLs[(g * 8 + r0) * 2] = m0[u];
        MLs[(g * 8 + r0) * 2 + 1] = l0[u];
        MLs[(g * 8 + r0 + 2) * 2] = m2[u];
        MLs[(g * 8 + r0 + 2) * 2 + 1] = l2[u];
      }
    }
  }
  __syncthreads();

  // Epilogue: direct FP16 write when num_splits == 1, else FP32 partial store (base-e PartM!).
  if (num_splits == 1) {
#pragma unroll
    for (int g = 0; g < RG; ++g) {
#pragma unroll
      for (int sr = 0; sr < 2; ++sr) {
        const int r_loc = g * 8 + r0 + 2 * sr;
        if (r_base_tile + r_loc < Q_TOT) {
          const float l = MLs[r_loc * 2 + 1];
          const float f = (l > 0.0f) ? (vsc / l) : 0.0f;
          __half* ob = Out + row_head_idx(r_loc) * HD;
#pragma unroll
          for (int j = 0; j < NB; ++j) {
            const int dlo = dim0 + DQ * qp + 4 * j + c0;
            *reinterpret_cast<__half2*>(ob + dlo) =
                __floats2half2_rn(o[g][j][2 * sr] * f, o[g][j][2 * sr + 1] * f);
            *reinterpret_cast<__half2*>(ob + dlo + DH) =
                __floats2half2_rn(o[g][j][4 + 2 * sr] * f, o[g][j][5 + 2 * sr] * f);
          }
        }
      }
    }
    return;
  }

  // Split-K partial store (compatible with k_sm70_splitk_reduce_d128: PartM in natural log!).
  if (tid < R) {
    const int ql = r_base_tile + tid;
    if (ql < Q_TOT) {
      const int64_t sp_idx = row_head_idx(tid) * num_splits + split_id;
      const float m_b2 = MLs[tid * 2];
      PartM[sp_idx] = (m_b2 > -1e30f) ? (m_b2 * kLn2) : -INFINITY;
      PartL[sp_idx] = MLs[tid * 2 + 1];
    }
  }
#pragma unroll
  for (int g = 0; g < RG; ++g) {
#pragma unroll
    for (int sr = 0; sr < 2; ++sr) {
      const int r_loc = g * 8 + r0 + 2 * sr;
      if (r_base_tile + r_loc < Q_TOT) {
        const int64_t sp_idx = row_head_idx(r_loc) * num_splits + split_id;
        float* pob = PartO + sp_idx * HD;
#pragma unroll
        for (int j = 0; j < NB; ++j) {
          const int dlo = dim0 + DQ * qp + 4 * j + c0;
          pob[dlo + 0] = o[g][j][2 * sr] * vsc;
          pob[dlo + 1] = o[g][j][2 * sr + 1] * vsc;
          pob[dlo + DH + 0] = o[g][j][4 + 2 * sr] * vsc;
          pob[dlo + DH + 1] = o[g][j][5 + 2 * sr] * vsc;
        }
      }
    }
  }
}

}  // namespace attnmq128
