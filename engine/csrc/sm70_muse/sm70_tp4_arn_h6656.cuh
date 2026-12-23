// SPDX-License-Identifier: Apache-2.0
// sm70_tp4_arn_h6656.cuh - Native Volta (sm_70) TP4 All-Reduce + Gemma2 Sandwich Norm
// for Muse-Glimmer-1.5-30B (H = 6656, 4x V100-SXM2 NVLink, CUDA-graph safe):
//
//   1. k_sm70_tp4_dp_sandwich_h6656 (M = 1..64):
//        1-hop DirectPush consumer! Producer GEMV/HMMA (o_proj, down_proj) pushes
//        partials straight into all 4 peers' 2-slot 0x7F7F sentinel mailbox (zero
//        HBM partial write/read, 1 NVLink RTT instead of 2!). Consumer overlaps
//        residual + norm-weight loads with polling, sums rank-ordered 0..3 in FP32,
//        applies post_norm(1+w_post) + res_add -> res_out, pre_norm(1+w_pre or w_pre)
//        -> norm_out, and advances device-side monotonic epoch.
//
//   2. k_sm70_arn_sandwich_h6656 (M = 65..4096):
//        Direct H=6656 port of Q27B's 80-SM persistent role-split arn.cu!
//        832 threads/CTA (26 warps, <= 80 co-resident CTAs on 80 V100 SMs):
//          - Role 1 (Pusher):  pushes 3/4 rows to peers' recv buffers + flag1
//          - Role 2 (Reducer): waits 3 peers' flag1, reduces own quarter in rank
//            order 0..3 -> publishes ag + flag2 immediately, then runs full 2-stage
//            Gemma2 Sandwich Norm on own quarter!
//          - Role 3 (Puller):  waits peer's flag2, pulls ag over NVLink, runs full
//            2-stage Gemma2 Sandwich Norm in registers -> res_out & norm_out!
//        Eliminates NCCL overhead + intermediate ar_sum HBM round-trip across ALL
//        104 prefill/verify boundaries (M > 4096 loops in 4096-row chunks).
//
// Included inside anonymous namespace of sm70_muse_kernels.cu.
#pragma once

#include "../sm70_vq/sm70_tp4_dp_h6656.cuh"

// ===========================================================================
// 1. 1-Hop DirectPush Consumer + Gemma2 Sandwich Norm (H = 6656, M = 1..64)
// ===========================================================================
template <typename WPostT, typename WPreT, bool kPreAddOne>
__global__ void __launch_bounds__(sm70dp6656::kNV, 1)
k_sm70_tp4_dp_sandwich_h6656(
    sm70dp6656::DpArgs dp,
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
  const size_t pack = static_cast<size_t>(row) * sm70dp6656::kNV + tid;

  if (tid == 0) s_ep = sm70dp6656::ld_epoch(dp.state);
  __syncthreads();
  const uint64_t ep = s_ep;
  const int slot = static_cast<int>(ep & 1ull);

  // Overlap local HBM reads (residual + norm weights) with NVLink mailbox poll!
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

  uint4 pvs[sm70dp6656::kNRank];
  sm70dp6656::poll_and_reset_u4(dp, slot, static_cast<size_t>(row) * sm70dp6656::kHidden + tid * 8, pvs);

  float sumf[8];
  sm70dp6656::sum4_f32(pvs, sumf);
  // Match exact FP16 AR rounding before post_norm so all 4 ranks stay bit-identical to NCCL.
  const uint4 sum_h = pack8_h2(sumf);
  unpack8_h2(sum_h, sumf);

  // Stage 1: post_norm(AR_sum) using Gemma (1 + w_post) in FP32.
  float ss1 = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) ss1 = fmaf(sumf[i], sumf[i], ss1);
  const float inv1 = rsqrtf(bsum_warps(ss1, sm, sm70dp6656::kNWarps) * (1.0f / 6656.0f) + eps_post);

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
  const float inv2 = rsqrtf(bsum_warps(ss2, sm, sm70dp6656::kNWarps) * (1.0f / 6656.0f) + eps_pre);

  float out_f[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float sc = kPreAddOne ? (1.0f + wq[i]) : wq[i];
    out_f[i] = (new_res[i] * inv2) * sc;
  }
  reinterpret_cast<uint4*>(norm_out)[pack] = pack8_h2(out_f);

  __syncthreads();
  if (tid == 0) sm70dp6656::advance_epoch_last_cta(dp.state, ep, static_cast<uint32_t>(M));
}

// ===========================================================================
// 2. 80-SM Persistent Role-Split TP4 ARN + Gemma2 Sandwich Norm (H=6656, M=4..4096)
//    Ported from Q27B arn.cu (52.02 MiB/rank IPC pool, 1-slot race-free u64 epoch).
// ===========================================================================
namespace arn6656 {

constexpr int H = 6656;
constexpr int NRK = 4;
constexpr int NV = H / 8;                                               // 832 threads = 26 warps
constexpr int NWARPS = 26;
constexpr int MAXM = 4096;
constexpr int MAXQ = MAXM / NRK;                                        // 1024 max rows/quarter
constexpr int NBMAX = 256;                                              // max blocks/quarter
constexpr size_t RECV_HALVES = static_cast<size_t>(NRK - 1) * MAXQ * H; // 3 * 1024 * 6656 halves
constexpr size_t AG_HALVES = static_cast<size_t>(MAXQ) * H;             // 1 * 1024 * 6656 halves
constexpr size_t DATA_BYTES = (RECV_HALVES + AG_HALVES) * sizeof(__half);  // 54,525,952 B (52.00 MiB)
constexpr size_t FLAG_U64S = static_cast<size_t>(2) * NRK * NBMAX;      // 16 KiB
constexpr size_t BUF_BYTES = DATA_BYTES + FLAG_U64S * sizeof(uint64_t); // 54,542,336 B (52.02 MiB)
constexpr unsigned long long TRAP_NS = 5000000000ull;

struct CfgSpec {
  int rb, gp, gr, ga;
};

// All configs sum to <= 80 CTAs -> guaranteed co-resident on 80-SM V100!
constexpr CfgSpec kCfgs[7] = {
    {2, 16, 24, 40},   // cfg 0: M = 65..128
    {4, 16, 24, 40},   // cfg 1: M = 129..256
    {4, 24, 20, 36},   // cfg 2: M = 257..512
    {8, 16, 24, 40},   // cfg 3: M = 513..1024
    {16, 16, 24, 40},  // cfg 4: M = 1025..2048
    {24, 16, 32, 32},  // cfg 5: M = 2049..3072
    {32, 16, 32, 32},  // cfg 6: M = 3073..4096
};

struct Comm {
  char* base[NRK];
  int rank;
};

struct DevState {
  uint64_t epoch;
  uint32_t done;
};

struct Args {
  Comm c;
  DevState* dev_state;
  const __half* x;
  const __half* res_in;
  const void* w_post;
  const void* w_pre;
  __half* res_out;
  __half* norm_out;
  float eps_post;
  float eps_pre;
  int M, MQ, RB, NB;
  int GP, GR, GA;
};

__device__ __forceinline__ unsigned long long gtime() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
__device__ __forceinline__ void fence_sys() { asm volatile("fence.acq_rel.sys;" ::: "memory"); }
__device__ __forceinline__ unsigned atom_add_acq_rel_gpu_u32(uint32_t* p, uint32_t v) {
  unsigned old;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
  return old;
}
__device__ __forceinline__ uint64_t ld_rlx_sys_u64(const uint64_t* p) {
  uint64_t v;
  asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void st_rlx_sys_u64(uint64_t* p, uint64_t v) {
  asm volatile("st.relaxed.sys.global.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
}
__device__ __forceinline__ uint64_t ld_acq_gpu_u64(const uint64_t* p) {
  uint64_t v;
  asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void st_rel_gpu_u64(uint64_t* p, uint64_t v) {
  asm volatile("st.release.gpu.global.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
}
__device__ __forceinline__ void st_rlx_gpu_u32(uint32_t* p, uint32_t v) {
  asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ void wait_flag1_u64(const uint64_t* p, uint64_t ep) {
  if (ld_rlx_sys_u64(p) != ep) {
    const unsigned long long t0 = gtime();
    do {
      if (gtime() - t0 > TRAP_NS) __trap();
    } while (ld_rlx_sys_u64(p) != ep);
  }
  fence_sys();
}

__device__ __forceinline__ void wait_flag3_u64(
    const uint64_t* p0, const uint64_t* p1, const uint64_t* p2, uint64_t ep) {
  if (ld_rlx_sys_u64(p0) != ep || ld_rlx_sys_u64(p1) != ep || ld_rlx_sys_u64(p2) != ep) {
    const unsigned long long t0 = gtime();
    do {
      if (gtime() - t0 > TRAP_NS) __trap();
    } while (ld_rlx_sys_u64(p0) != ep || ld_rlx_sys_u64(p1) != ep || ld_rlx_sys_u64(p2) != ep);
  }
  fence_sys();
}

__device__ __forceinline__ char* base_of(const Comm& c, int q) {
  return q == 0 ? c.base[0] : q == 1 ? c.base[1] : q == 2 ? c.base[2] : c.base[3];
}
__device__ __forceinline__ __half* recv_of(const Comm& c, int q) { return reinterpret_cast<__half*>(base_of(c, q)); }
__device__ __forceinline__ __half* ag_of(const Comm& c, int q) { return recv_of(c, q) + RECV_HALVES; }
__device__ __forceinline__ uint64_t* flag1_of(const Comm& c, int q) { return reinterpret_cast<uint64_t*>(base_of(c, q) + DATA_BYTES); }
__device__ __forceinline__ uint64_t* flag2_of(const Comm& c, int q) { return flag1_of(c, q) + NRK * NBMAX; }
__device__ __forceinline__ int slot_idx(int src, int dst) { return (src - dst + NRK - 1) & (NRK - 1); }

__device__ __forceinline__ int qrows(const Args& a, int q) {
  const int lo = q * a.MQ;
  const int hi = a.M < (q + 1) * a.MQ ? a.M : (q + 1) * a.MQ;
  return hi > lo ? hi - lo : 0;
}

__device__ __forceinline__ uint4 ldcg4(const void* p) { return __ldcg(reinterpret_cast<const uint4*>(p)); }

__device__ __forceinline__ void copy_rows(uint4* __restrict__ dst, const uint4* __restrict__ src, int n) {
  constexpr int U = 4;
  int t = threadIdx.x;
  for (; t + (U - 1) * NV < n; t += U * NV) {
    uint4 v[U];
#pragma unroll
    for (int u = 0; u < U; ++u) v[u] = __ldcs(src + t + u * NV);
#pragma unroll
    for (int u = 0; u < U; ++u) dst[t + u * NV] = v[u];
  }
  for (; t < n; t += NV) dst[t] = __ldcs(src + t);
}

template <bool kPreAddOne>
__device__ __forceinline__ void sandwich_norm_row(
    const Args& a,
    int row,
    int tid,
    int lane,
    int warp,
    int rbuf,
    uint4 ar_v,
    const float (&wp)[8],
    const float (&wq)[8],
    float (&red)[2][NWARPS]) {
  const size_t pack = static_cast<size_t>(row) * NV + tid;
  float sumf[8], rf[8];
  unpack8_h2(ar_v, sumf);
  unpack8_h2(__ldcs(reinterpret_cast<const uint4*>(a.res_in) + pack), rf);

  // Stage 1: post_norm(ar_v) with (1 + w_post)
  float ss1 = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) ss1 = fmaf(sumf[i], sumf[i], ss1);
#pragma unroll
  for (int o = 16; o; o >>= 1) ss1 += __shfl_xor_sync(0xffffffffu, ss1, o);
  if (lane == 0) red[rbuf][warp] = ss1;
  __syncthreads();
  float tot1 = red[rbuf][0];
#pragma unroll
  for (int k = 1; k < NWARPS; ++k) tot1 += red[rbuf][k];
  const float inv1 = rsqrtf(tot1 * (1.0f / static_cast<float>(H)) + a.eps_post);

  float post_f[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) post_f[i] = (sumf[i] * inv1) * (1.0f + wp[i]);
  const uint4 post_h = pack8_h2(post_f);
  unpack8_h2(post_h, post_f);

  float new_res[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) new_res[i] = rf[i] + post_f[i];
  const uint4 res_h = pack8_h2(new_res);
  reinterpret_cast<uint4*>(a.res_out)[pack] = res_h;
  unpack8_h2(res_h, new_res);

  // Stage 2: pre_norm(new_res) with (1 + w_pre) or w_pre (use other rbuf slot to avoid extra sync!)
  const int rbuf2 = rbuf ^ 1;
  float ss2 = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) ss2 = fmaf(new_res[i], new_res[i], ss2);
#pragma unroll
  for (int o = 16; o; o >>= 1) ss2 += __shfl_xor_sync(0xffffffffu, ss2, o);
  if (lane == 0) red[rbuf2][warp] = ss2;
  __syncthreads();
  float tot2 = red[rbuf2][0];
#pragma unroll
  for (int k = 1; k < NWARPS; ++k) tot2 += red[rbuf2][k];
  const float inv2 = rsqrtf(tot2 * (1.0f / static_cast<float>(H)) + a.eps_pre);

  float out_f[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float sc = kPreAddOne ? (1.0f + wq[i]) : wq[i];
    out_f[i] = (new_res[i] * inv2) * sc;
  }
  reinterpret_cast<uint4*>(a.norm_out)[pack] = pack8_h2(out_f);
}

__device__ __forceinline__ void role_pusher(const Args& a, int cta, uint64_t ep) {
  const int r = a.c.rank;
  const int nu = 3 * a.NB;
  for (int u = cta; u < nu; u += a.GP) {
    const int j = u / 3, i = u % 3, q = (r + 1 + i) & (NRK - 1);
    const int rem = qrows(a, q) - j * a.RB;
    const int nr = rem < a.RB ? rem : a.RB;
    if (nr <= 0) continue;
    const int sl = slot_idx(r, q);
    const uint4* src = reinterpret_cast<const uint4*>(a.x + static_cast<size_t>(q * a.MQ + j * a.RB) * H);
    uint4* dst = reinterpret_cast<uint4*>(recv_of(a.c, q) + (static_cast<size_t>(sl) * MAXQ + j * a.RB) * H);
    copy_rows(dst, src, nr * NV);
    __syncthreads();
    if (threadIdx.x == 0) {
      fence_sys();
      st_rlx_sys_u64(flag1_of(a.c, q) + r * NBMAX + j, ep);
    }
  }
}

template <typename WPostT, typename WPreT, bool kPreAddOne>
__device__ __forceinline__ void role_reducer(
    const Args& a, int cta, uint64_t ep, float (&red)[2][NWARPS]) {
  const int r = a.c.rank, t = threadIdx.x, lane = t & 31, warp = t >> 5, col = t * 8;
  const int nq = qrows(a, r);
  const __half* const rv = recv_of(a.c, r);
  __half* const ag = ag_of(a.c, r);
  const uint64_t* const f1 = flag1_of(a.c, r);

  float wp[8], wq[8];
  if constexpr (std::is_same_v<WPostT, float>) {
    const float4 p0 = __ldg(reinterpret_cast<const float4*>(a.w_post) + t * 2);
    const float4 p1 = __ldg(reinterpret_cast<const float4*>(a.w_post) + t * 2 + 1);
    wp[0] = p0.x; wp[1] = p0.y; wp[2] = p0.z; wp[3] = p0.w;
    wp[4] = p1.x; wp[5] = p1.y; wp[6] = p1.z; wp[7] = p1.w;
  } else {
    unpack8_h2(__ldg(reinterpret_cast<const uint4*>(a.w_post) + t), wp);
  }
  if constexpr (std::is_same_v<WPreT, float>) {
    const float4 q0 = __ldg(reinterpret_cast<const float4*>(a.w_pre) + t * 2);
    const float4 q1 = __ldg(reinterpret_cast<const float4*>(a.w_pre) + t * 2 + 1);
    wq[0] = q0.x; wq[1] = q0.y; wq[2] = q0.z; wq[3] = q0.w;
    wq[4] = q1.x; wq[5] = q1.y; wq[6] = q1.z; wq[7] = q1.w;
  } else {
    unpack8_h2(__ldg(reinterpret_cast<const uint4*>(a.w_pre) + t), wq);
  }

  for (int j = cta; j < a.NB; j += a.GR) {
    const int rem = nq - j * a.RB;
    const int nr = rem < a.RB ? rem : a.RB;
    if (nr <= 0) break;

    if (t == 0) {
      wait_flag3_u64(f1 + ((r + 1) & 3) * NBMAX + j,
                     f1 + ((r + 2) & 3) * NBMAX + j,
                     f1 + ((r + 3) & 3) * NBMAX + j, ep);
    }
    __syncthreads();

    // Reduce own quarter in exact rank order 0..3 -> publish ag + flag2 IMMEDIATELY!
    for (int rr = 0; rr < nr; ++rr) {
      const int qrow = j * a.RB + rr;
      const int row = r * a.MQ + qrow;
      uint4 pv[NRK];
#pragma unroll
      for (int p = 0; p < NRK; ++p) {
        pv[p] = (p == r) ? ldcg4(a.x + static_cast<size_t>(row) * H + col)
                         : ldcg4(rv + (static_cast<size_t>(slot_idx(p, r)) * MAXQ + qrow) * H + col);
      }
      float s[8];
#pragma unroll
      for (int p = 0; p < NRK; ++p) {
        float xf[8];
        unpack8_h2(pv[p], xf);
#pragma unroll
        for (int e = 0; e < 8; ++e) s[e] = (p == 0) ? xf[e] : (s[e] + xf[e]);
      }
      *reinterpret_cast<uint4*>(ag + static_cast<size_t>(qrow) * H + col) = pack8_h2(s);
    }
    __syncthreads();
    if (t == 0) {
      fence_sys();
#pragma unroll
      for (int p = 1; p < NRK; ++p) {
        st_rlx_sys_u64(flag2_of(a.c, (r + p) & (NRK - 1)) + r * NBMAX + j, ep);
      }
    }

    // Own-quarter Gemma2 Sandwich Norm while peers pull ag over NVLink!
    for (int rr = 0; rr < nr; ++rr) {
      const int qrow = j * a.RB + rr;
      const int row = r * a.MQ + qrow;
      const uint4 av = *reinterpret_cast<const uint4*>(ag + static_cast<size_t>(qrow) * H + col);
      sandwich_norm_row<kPreAddOne>(a, row, t, lane, warp, 0, av, wp, wq, red);
      __syncthreads();
    }
  }
}

template <typename WPostT, typename WPreT, bool kPreAddOne>
__device__ __forceinline__ void role_puller(
    const Args& a, int cta, uint64_t ep, float (&red)[2][NWARPS]) {
  const int r = a.c.rank, t = threadIdx.x, lane = t & 31, warp = t >> 5, col = t * 8;
  const uint64_t* const f2 = flag2_of(a.c, r);
  const int nu = 3 * a.NB;

  float wp[8], wq[8];
  if constexpr (std::is_same_v<WPostT, float>) {
    const float4 p0 = __ldg(reinterpret_cast<const float4*>(a.w_post) + t * 2);
    const float4 p1 = __ldg(reinterpret_cast<const float4*>(a.w_post) + t * 2 + 1);
    wp[0] = p0.x; wp[1] = p0.y; wp[2] = p0.z; wp[3] = p0.w;
    wp[4] = p1.x; wp[5] = p1.y; wp[6] = p1.z; wp[7] = p1.w;
  } else {
    unpack8_h2(__ldg(reinterpret_cast<const uint4*>(a.w_post) + t), wp);
  }
  if constexpr (std::is_same_v<WPreT, float>) {
    const float4 q0 = __ldg(reinterpret_cast<const float4*>(a.w_pre) + t * 2);
    const float4 q1 = __ldg(reinterpret_cast<const float4*>(a.w_pre) + t * 2 + 1);
    wq[0] = q0.x; wq[1] = q0.y; wq[2] = q0.z; wq[3] = q0.w;
    wq[4] = q1.x; wq[5] = q1.y; wq[6] = q1.z; wq[7] = q1.w;
  } else {
    unpack8_h2(__ldg(reinterpret_cast<const uint4*>(a.w_pre) + t), wq);
  }

  for (int u = cta; u < nu; u += a.GA) {
    const int j = u / 3, i = u % 3, p = (r + 1 + i) & (NRK - 1);
    const int rem = qrows(a, p) - j * a.RB;
    const int nr = rem < a.RB ? rem : a.RB;
    if (nr <= 0) continue;

    if (t == 0) wait_flag1_u64(f2 + p * NBMAX + j, ep);
    __syncthreads();

    const __half* const src = ag_of(a.c, p) + static_cast<size_t>(j * a.RB) * H;
    for (int rr = 0; rr < nr; ++rr) {
      const int row = p * a.MQ + j * a.RB + rr;
      const uint4 av = ldcg4(src + static_cast<size_t>(rr) * H + col);
      sandwich_norm_row<kPreAddOne>(a, row, t, lane, warp, 0, av, wp, wq, red);
      __syncthreads();
    }
  }
}

template <typename WPostT, typename WPreT, bool kPreAddOne>
__global__ void __launch_bounds__(NV, 1)
k_arn_sandwich_h6656(Args a) {
  __shared__ uint64_t s_ep;
  __shared__ float red[2][NWARPS];
  if (threadIdx.x == 0) s_ep = ld_acq_gpu_u64(&a.dev_state->epoch);
  __syncthreads();
  const uint64_t ep = s_ep;

  const int b = blockIdx.x;
  if (b < a.GP) role_pusher(a, b, ep);
  else if (b < a.GP + a.GR) role_reducer<WPostT, WPreT, kPreAddOne>(a, b - a.GP, ep, red);
  else role_puller<WPostT, WPreT, kPreAddOne>(a, b - a.GP - a.GR, ep, red);

  __syncthreads();
  if (threadIdx.x == 0) {
    if (atom_add_acq_rel_gpu_u32(&a.dev_state->done, 1u) == static_cast<unsigned>(gridDim.x - 1)) {
      st_rlx_gpu_u32(&a.dev_state->done, 0u);
      st_rel_gpu_u64(&a.dev_state->epoch, ep + 1ull);
    }
  }
}

static Comm g_comm{};
static DevState* g_dev_state = nullptr;
static void* g_local_buf = nullptr;
static bool g_ready = false;

inline int auto_cfg(int M) {
  if (M <= 128) return 0;
  if (M <= 256) return 1;
  if (M <= 512) return 2;
  if (M <= 1024) return 3;
  if (M <= 2048) return 4;
  if (M <= 3072) return 5;
  return 6;
}

inline void fill_geometry(Args& a, int M, int cfg) {
  const CfgSpec sp = kCfgs[cfg];
  a.M = M;
  a.MQ = (M + NRK - 1) / NRK;
  a.RB = sp.rb;
  a.NB = (a.MQ + a.RB - 1) / a.RB;
  TORCH_CHECK(a.NB >= 1 && a.NB <= NBMAX, "arn6656: NB out of range: ", a.NB, " M=", M);
  const int nu = 3 * a.NB;
  a.GP = std::max(1, std::min(sp.gp, nu));
  a.GR = std::max(1, std::min(sp.gr, a.NB));
  a.GA = std::max(1, std::min(sp.ga, nu));
}

}  // namespace arn6656
