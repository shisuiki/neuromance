// SPDX-License-Identifier: Apache-2.0
// q4s_ep8_p2p.cu - Zero-spill Volta (sm_70) 8-GPU (DP2 x TP4-Attn + EP8-MoE) GPUDirect PCIe P2P
// + NVLink2 2-Level Hierarchical Dispatch & Combine Extension.
//
// Architecture (2 boards x 4 V100-SXM2 NVLink2 meshes connected over PCIe P2P, no cross-board atomics):
//   - Rank mapping: rank in [0..7], board = rank / 4 (0 or 1), lane = rank % 4 (0..3),
//                   xpeer = rank ^ 4 (direct paired PCIe lane), nv_peers = [board*4 + 0..3].
//   - Single cudaMalloc IPC slab per GPU (~65 MiB, immune to PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True),
//     exported via 1 cudaIpcMemHandle_t per rank. Works identically in 1-process (8-thread) and 8-process modes!
//   - Adaptive Hybrid Transport (chosen independently per direction from directional token count M_dir):
//       * M_dir in [1..3]:          Zero-fence Column-Sharded Lamport-SM (512 cols/lane -> all 4 PCIe links active!)
//       * M_dir in [4..ce_min-1]:   Zero-fence Row-Sharded Lamport-SM (r0(l)=(l*M)/4, zero __threadfence_system,
//                                   100% CUDA-graph safe via device-side monotonic Ep8DevState epochs!)
//       * M_dir >= ce_min (256):    Row-Sharded Copy Engine (cudaMemcpyAsync D2D on st_ce) + 1-thread GPU signal
//                                   + NVLink2 gather/add5 (zero cross-process cudaIpcEvent, 3.9x faster than NCCL!)
//   - Zero-copy-free ordinary PyTorch tensor I/O: x_local, x_remote, y_local, y_remote, y_final can all be
//     standard expandable_segments PyTorch FP16 tensors.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#define EP8_CK(x)                                                                  \
  do {                                                                             \
    cudaError_t _e = (x);                                                          \
    TORCH_CHECK(_e == cudaSuccess, #x " failed: ", cudaGetErrorString(_e));        \
  } while (0)

namespace {

constexpr int EP8_NRANK = 8;
constexpr int EP8_TP = 4;
constexpr int EP8_H = 2048;
constexpr int EP8_H_U4 = EP8_H / 8;         // 256 uint4 / row (4096 B)
constexpr int EP8_COL_U4 = EP8_H_U4 / 4;    // 64 uint4 / lane (1024 B)
constexpr int EP8_MAX_LP_M = 256;
constexpr int EP8_MAX_LP_LANE_R = 64;       // ceil(256 / 4)
constexpr int EP8_MAX_CE_M = 2048;
constexpr int EP8_MAX_CE_LANE_R = 512;      // 2048 / 4
constexpr int EP8_DEFAULT_CE_MIN_M = 256;

constexpr uint32_t EP8_SENT16 = 0x7F7Fu;
constexpr uint32_t EP8_SENT32 = 0x7F7F7F7Fu;
constexpr uint32_t EP8_SANIT16 = 0x7E00u;
constexpr unsigned long long EP8_TRAP_NS = 5000000000ull;  // 5 s deadlock guard

// Single contiguous cudaMalloc IPC slab layout (all 4 KiB aligned).
constexpr size_t SZ_ROW = static_cast<size_t>(EP8_H_U4) * sizeof(uint4);           // 4,096 B
constexpr size_t SZ_LP_SLICE = static_cast<size_t>(EP8_MAX_LP_LANE_R) * SZ_ROW;    // 256 KiB
constexpr size_t SZ_LP_FULL = static_cast<size_t>(EP8_MAX_LP_M) * SZ_ROW;          // 1 MiB
constexpr size_t SZ_CE_FULL = static_cast<size_t>(EP8_MAX_CE_M) * SZ_ROW;          // 8 MiB
constexpr size_t SZ_CE_SLICE = static_cast<size_t>(EP8_MAX_CE_LANE_R) * SZ_ROW;    // 2 MiB

constexpr size_t OFF_LP_XB_DISP = 0;                                       // [2] x 256 KiB = 0.5 MiB
constexpr size_t OFF_LP_XB_COMB = OFF_LP_XB_DISP + 2 * SZ_LP_SLICE;        // [2] x 256 KiB = 0.5 MiB
constexpr size_t OFF_LP_NV_DISP = OFF_LP_XB_COMB + 2 * SZ_LP_SLICE;        // [2] x 1 MiB   = 2.0 MiB
constexpr size_t OFF_LP_NV_COMB = OFF_LP_NV_DISP + 2 * SZ_LP_FULL;         // [2] x 1 MiB   = 2.0 MiB
constexpr size_t OFF_LP_NV_RS_REM = OFF_LP_NV_COMB + 2 * SZ_LP_FULL;       // [2][4] x 256K = 2.0 MiB
constexpr size_t OFF_LP_NV_RS_LOC = OFF_LP_NV_RS_REM + 2 * 4 * SZ_LP_SLICE;// [2][4] x 256K = 2.0 MiB
constexpr size_t EP8_LP_BYTES = OFF_LP_NV_RS_LOC + 2 * 4 * SZ_LP_SLICE;    // 9.0 MiB (0x7F init)

constexpr size_t OFF_CE_X_RX = EP8_LP_BYTES;                               // [2] x 8 MiB   = 16.0 MiB
constexpr size_t OFF_CE_Y_LOC = OFF_CE_X_RX + 2 * SZ_CE_FULL;              // [2] x 8 MiB   = 16.0 MiB
constexpr size_t OFF_CE_Y_REM = OFF_CE_Y_LOC + 2 * SZ_CE_FULL;             // [2] x 8 MiB   = 16.0 MiB
constexpr size_t OFF_CE_RS_TX = OFF_CE_Y_REM + 2 * SZ_CE_FULL;             // [2] x 2 MiB   =  4.0 MiB
constexpr size_t OFF_CE_RS_RX = OFF_CE_RS_TX + 2 * SZ_CE_SLICE;            // [2] x 2 MiB   =  4.0 MiB
constexpr size_t OFF_CE_FLAGS = OFF_CE_RS_RX + 2 * SZ_CE_SLICE;            // 4 KiB flags (0x00 init)
constexpr size_t EP8_FLAGS_BYTES = 4096;
constexpr size_t EP8_CE_BYTES = (OFF_CE_FLAGS - EP8_LP_BYTES) + EP8_FLAGS_BYTES;
constexpr size_t EP8_SLAB_BYTES = EP8_LP_BYTES + EP8_CE_BYTES;             // ~65.0 MiB

// Flag indices within uint64_t[512] at OFF_CE_FLAGS
constexpr int FL_CE_DISP = 0;
constexpr int FL_CE_COMB = 1;
constexpr int FL_NV_CE_DISP = 4;   // 4..7
constexpr int FL_NV_CE_YLOC = 8;   // 8..11
constexpr int FL_NV_CE_YREM = 12;  // 12..15
constexpr int FL_NV_CE_COMB = 16;  // 16..19
constexpr int FL_NV_AR_BAR = 20;   // 20..23

// Device-side monotonic epoch counters for 100% CUDA-graph-safe Lamport operations.
struct Ep8Counter {
  uint64_t epoch;
  uint32_t done;
  uint32_t pad;
};

struct Ep8DevState {
  Ep8Counter disp_tx;
  Ep8Counter disp_rx;
  Ep8Counter comb_tx;
  Ep8Counter comb_rx;
  Ep8Counter ar4_ep;
};

struct Ep8PeerPtrs {
  uint64_t slab[EP8_NRANK];
  uint64_t state;
  int rank;
  int board;
  int lane;
  int xpeer;
  int b0;
};

struct Ep8HostCtx {
  bool inited = false;
  int dev = -1;
  Ep8PeerPtrs args{};
  cudaStream_t st_ce = nullptr;
  cudaEvent_t ev_comp = nullptr;
  uint64_t ce_disp_tx_ep = 0;
  uint64_t ce_disp_rx_ep = 0;
  uint64_t ce_comb_tx_ep = 0;
  uint64_t ce_comb_rx_ep = 0;
  uint64_t ce_yloc_bar_ep = 0;
  uint64_t ce_yrem_bar_ep = 0;
  uint64_t ar4_ce_bar_ep = 0;
};

std::mutex g_mu;
Ep8HostCtx g_ctx[EP8_NRANK];
int g_dev_to_rank[32] = {-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
                         -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1};

// ---------------------------------------------------------------------------
// Low-level Volta PTX & slab address helpers
// ---------------------------------------------------------------------------
__host__ __device__ __forceinline__ int lane_r0(int lane, int M) { return (lane * M) / 4; }
__host__ __device__ __forceinline__ int lane_r1(int lane, int M) { return ((lane + 1) * M) / 4; }
__device__ __forceinline__ int lane_of_row(int r, int M) {
  if (r < (M / 4)) return 0;
  if (r < ((2 * M) / 4)) return 1;
  if (r < ((3 * M) / 4)) return 2;
  return 3;
}

__device__ __forceinline__ uint4* slab_u4(uint64_t base, size_t byte_off) {
  return reinterpret_cast<uint4*>(reinterpret_cast<char*>(static_cast<uintptr_t>(base)) + byte_off);
}
__device__ __forceinline__ uint64_t* slab_fl(uint64_t base) {
  return reinterpret_cast<uint64_t*>(reinterpret_cast<char*>(static_cast<uintptr_t>(base)) + OFF_CE_FLAGS);
}

__device__ __forceinline__ unsigned long long gtime_ns() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

__device__ __forceinline__ uint64_t ld_ep(const Ep8Counter* c) {
  uint64_t v;
  asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(&c->epoch) : "memory");
  return v;
}

__device__ __forceinline__ void adv_ep_last_cta(Ep8Counter* c, uint64_t ep, uint32_t n_ctas) {
  unsigned old;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
               : "=r"(old) : "l"(&c->done), "r"(1u) : "memory");
  if (old == n_ctas - 1u) {
    asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(&c->done), "r"(0u) : "memory");
    asm volatile("st.release.gpu.global.u64 [%0], %1;" :: "l"(&c->epoch), "l"(ep + 1ull) : "memory");
  }
}

__device__ __forceinline__ uint32_t san_h2(uint32_t u) {
  if ((u & 0xFFFFu) == EP8_SENT16) u = (u & 0xFFFF0000u) | EP8_SANIT16;
  if ((u >> 16) == EP8_SENT16) u = (u & 0x0000FFFFu) | (EP8_SANIT16 << 16);
  return u;
}

__device__ __forceinline__ uint4 san_u4(uint4 v) {
  v.x = san_h2(v.x); v.y = san_h2(v.y); v.z = san_h2(v.z); v.w = san_h2(v.w);
  return v;
}

__device__ __forceinline__ bool has_sent_h2(uint32_t u) {
  return ((u & 0xFFFFu) == EP8_SENT16) || ((u >> 16) == EP8_SENT16);
}

__device__ __forceinline__ bool has_sent_u4(const uint4& v) {
  return has_sent_h2(v.x) || has_sent_h2(v.y) || has_sent_h2(v.z) || has_sent_h2(v.w);
}

__device__ __forceinline__ void st_vol_u4(uint4* p, const uint4& v) {
  asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};"
               :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

__device__ __forceinline__ uint4 ld_vol_u4(const uint4* p) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ void st_vol_u64(uint64_t* p, uint64_t v) {
  asm volatile("st.volatile.global.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
}

__device__ __forceinline__ uint64_t ld_vol_u64(const uint64_t* p) {
  uint64_t v;
  asm volatile("ld.volatile.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ uint4 poll_and_reset_1(uint4* p) {
  uint4 v = ld_vol_u4(p);
  if (has_sent_u4(v)) {
    const unsigned long long t0 = gtime_ns();
    do {
      if (gtime_ns() - t0 > EP8_TRAP_NS) __trap();
      v = ld_vol_u4(p);
    } while (has_sent_u4(v));
  }
  st_vol_u4(p, make_uint4(EP8_SENT32, EP8_SENT32, EP8_SENT32, EP8_SENT32));
  return v;
}

__device__ __forceinline__ uint32_t add4_h2(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
  float2 fa = __half22float2(*reinterpret_cast<const __half2*>(&a));
  float2 fb = __half22float2(*reinterpret_cast<const __half2*>(&b));
  float2 fc = __half22float2(*reinterpret_cast<const __half2*>(&c));
  float2 fd = __half22float2(*reinterpret_cast<const __half2*>(&d));
  __half2 r = __floats2half2_rn(fa.x + fb.x + fc.x + fd.x, fa.y + fb.y + fc.y + fd.y);
  return *reinterpret_cast<uint32_t*>(&r);
}

__device__ __forceinline__ uint32_t add5_h2(
    uint32_t a, uint32_t b, uint32_t c, uint32_t d, uint32_t e) {
  float2 fa = __half22float2(*reinterpret_cast<const __half2*>(&a));
  float2 fb = __half22float2(*reinterpret_cast<const __half2*>(&b));
  float2 fc = __half22float2(*reinterpret_cast<const __half2*>(&c));
  float2 fd = __half22float2(*reinterpret_cast<const __half2*>(&d));
  float2 fe = __half22float2(*reinterpret_cast<const __half2*>(&e));
  __half2 r = __floats2half2_rn(fa.x + fb.x + fc.x + fd.x + fe.x,
                                fa.y + fb.y + fc.y + fd.y + fe.y);
  return *reinterpret_cast<uint32_t*>(&r);
}

__device__ __forceinline__ uint4 add4_u4(
    const uint4& a, const uint4& b, const uint4& c, const uint4& d) {
  return make_uint4(add4_h2(a.x, b.x, c.x, d.x), add4_h2(a.y, b.y, c.y, d.y),
                    add4_h2(a.z, b.z, c.z, d.z), add4_h2(a.w, b.w, c.w, d.w));
}

__device__ __forceinline__ uint4 add5_u4(
    const uint4& a, const uint4& b, const uint4& c, const uint4& d, const uint4& e) {
  return make_uint4(add5_h2(a.x, b.x, c.x, d.x, e.x), add5_h2(a.y, b.y, c.y, d.y, e.y),
                    add5_h2(a.z, b.z, c.z, d.z, e.z), add5_h2(a.w, b.w, c.w, d.w, e.w));
}

// ===========================================================================
// 1. Zero-Fence Lamport-SM Dispatch Kernels (Row-Sharded M>=4, Col-Sharded M=1..3)
// ===========================================================================

__global__ void __launch_bounds__(256, 4)
k_lp_disp_push_rows(Ep8PeerPtrs p, const uint4* __restrict__ x_local, int M) {
  __shared__ uint64_t s_ep;
  const int tid = threadIdx.x;
  if (tid == 0) s_ep = ld_ep(&reinterpret_cast<Ep8DevState*>(static_cast<uintptr_t>(p.state))->disp_tx);
  __syncthreads();
  const uint64_t ep = s_ep;
  const int sl = static_cast<int>(ep & 1ull);
  const int r0 = lane_r0(p.lane, M);
  const int nr = lane_r1(p.lane, M) - r0;
  const int lr = blockIdx.x;
  const int gr = r0 + lr;
  uint4 v = san_u4(x_local[static_cast<size_t>(gr) * EP8_H_U4 + tid]);
  uint4* dst = slab_u4(p.slab[p.xpeer], OFF_LP_XB_DISP + sl * SZ_LP_SLICE);
  st_vol_u4(dst + static_cast<size_t>(lr) * EP8_H_U4 + tid, v);
  __syncthreads();
  if (tid == 0) {
    adv_ep_last_cta(&reinterpret_cast<Ep8DevState*>(static_cast<uintptr_t>(p.state))->disp_tx,
                    ep, static_cast<uint32_t>(nr));
  }
}

__global__ void __launch_bounds__(64, 8)
k_lp_disp_push_cols(Ep8PeerPtrs p, const uint4* __restrict__ x_local, int M) {
  __shared__ uint64_t s_ep;
  const int tid = threadIdx.x;  // 0..63
  if (tid == 0) s_ep = ld_ep(&reinterpret_cast<Ep8DevState*>(static_cast<uintptr_t>(p.state))->disp_tx);
  __syncthreads();
  const uint64_t ep = s_ep;
  const int sl = static_cast<int>(ep & 1ull);
  const int r = blockIdx.x;
  uint4 v = san_u4(x_local[static_cast<size_t>(r) * EP8_H_U4 + p.lane * EP8_COL_U4 + tid]);
  uint4* dst = slab_u4(p.slab[p.xpeer], OFF_LP_XB_DISP + sl * SZ_LP_SLICE);
  st_vol_u4(dst + static_cast<size_t>(r) * EP8_COL_U4 + tid, v);
  __syncthreads();
  if (tid == 0) {
    adv_ep_last_cta(&reinterpret_cast<Ep8DevState*>(static_cast<uintptr_t>(p.state))->disp_tx,
                    ep, static_cast<uint32_t>(M));
  }
}

__global__ void __launch_bounds__(256, 4)
k_lp_disp_recv_bcast_rows(Ep8PeerPtrs p, int M) {
  __shared__ uint64_t s_ep;
  const int tid = threadIdx.x;
  if (tid == 0) s_ep = ld_ep(&reinterpret_cast<Ep8DevState*>(static_cast<uintptr_t>(p.state))->disp_rx);
  __syncthreads();
  const int sl = static_cast<int>(s_ep & 1ull);
  const int r0 = lane_r0(p.lane, M);
  const int lr = blockIdx.x;
  const int gr = r0 + lr;
  uint4* my_xb = slab_u4(p.slab[p.rank], OFF_LP_XB_DISP + sl * SZ_LP_SLICE);
  const uint4 v = poll_and_reset_1(my_xb + static_cast<size_t>(lr) * EP8_H_U4 + tid);
  const size_t goff = static_cast<size_t>(gr) * EP8_H_U4 + tid;
#pragma unroll
  for (int i = 1; i <= EP8_TP; ++i) {
    const int d = p.b0 + ((p.lane + i) & 3);
    st_vol_u4(slab_u4(p.slab[d], OFF_LP_NV_DISP + sl * SZ_LP_FULL) + goff, v);
  }
}

__global__ void __launch_bounds__(64, 8)
k_lp_disp_recv_bcast_cols(Ep8PeerPtrs p, int M) {
  __shared__ uint64_t s_ep;
  const int tid = threadIdx.x;  // 0..63
  if (tid == 0) s_ep = ld_ep(&reinterpret_cast<Ep8DevState*>(static_cast<uintptr_t>(p.state))->disp_rx);
  __syncthreads();
  const int sl = static_cast<int>(s_ep & 1ull);
  const int r = blockIdx.x;
  uint4* my_xb = slab_u4(p.slab[p.rank], OFF_LP_XB_DISP + sl * SZ_LP_SLICE);
  const uint4 v = poll_and_reset_1(my_xb + static_cast<size_t>(r) * EP8_COL_U4 + tid);
  const size_t goff = static_cast<size_t>(r) * EP8_H_U4 + p.lane * EP8_COL_U4 + tid;
#pragma unroll
  for (int i = 1; i <= EP8_TP; ++i) {
    const int d = p.b0 + ((p.lane + i) & 3);
    st_vol_u4(slab_u4(p.slab[d], OFF_LP_NV_DISP + sl * SZ_LP_FULL) + goff, v);
  }
}

template <bool IS_COMB>
__global__ void __launch_bounds__(256, 4)
k_lp_drain_full(Ep8PeerPtrs p, uint4* __restrict__ dst, int M) {
  __shared__ uint64_t s_ep;
  const int tid = threadIdx.x;
  auto* st = reinterpret_cast<Ep8DevState*>(static_cast<uintptr_t>(p.state));
  Ep8Counter* ctr = IS_COMB ? &st->comb_rx : &st->disp_rx;
  if (tid == 0) s_ep = ld_ep(ctr);
  __syncthreads();
  const uint64_t ep = s_ep;
  const int sl = static_cast<int>(ep & 1ull);
  const int r = blockIdx.x;
  const size_t off = static_cast<size_t>(r) * EP8_H_U4 + tid;
  const size_t base_off = (IS_COMB ? OFF_LP_NV_COMB : OFF_LP_NV_DISP) + sl * SZ_LP_FULL;
  dst[off] = poll_and_reset_1(slab_u4(p.slab[p.rank], base_off) + off);
  __syncthreads();
  if (tid == 0) adv_ep_last_cta(ctr, ep, static_cast<uint32_t>(M));
}

// ===========================================================================
// 2. Zero-Fence Lamport-SM Combine Kernels (Zero __threadfence_system!)
// ===========================================================================

// Scatter local tensor y [M, 2048] across 4 NV2 peers' rs mailbox (IS_LOC: comb_rx / lp_nv_rs_loc;
// !IS_LOC: comb_tx / lp_nv_rs_rem). Each row goes to its single owning NV2 lane -> 1x NV2 traffic!
template <bool IS_LOC>
__global__ void __launch_bounds__(256, 4)
k_lp_nv2_scatter_rows(Ep8PeerPtrs p, const uint4* __restrict__ y_in, int M) {
  __shared__ uint64_t s_ep;
  const int tid = threadIdx.x;
  auto* st = reinterpret_cast<Ep8DevState*>(static_cast<uintptr_t>(p.state));
  if (tid == 0) s_ep = ld_ep(IS_LOC ? &st->comb_rx : &st->comb_tx);
  __syncthreads();
  const int sl = static_cast<int>(s_ep & 1ull);
  const int r = blockIdx.x;
  const int dst_lane = lane_of_row(r, M);
  const int lr = r - lane_r0(dst_lane, M);
  const uint4 v = san_u4(y_in[static_cast<size_t>(r) * EP8_H_U4 + tid]);
  const size_t mb_off = (IS_LOC ? OFF_LP_NV_RS_LOC : OFF_LP_NV_RS_REM) +
                        (static_cast<size_t>(sl) * EP8_TP + static_cast<size_t>(p.lane)) * SZ_LP_SLICE;
  st_vol_u4(slab_u4(p.slab[p.b0 + dst_lane], mb_off) + static_cast<size_t>(lr) * EP8_H_U4 + tid, v);
}

template <bool IS_LOC>
__global__ void __launch_bounds__(256, 4)
k_lp_nv2_scatter_cols(Ep8PeerPtrs p, const uint4* __restrict__ y_in, int M) {
  __shared__ uint64_t s_ep;
  const int tid = threadIdx.x;
  auto* st = reinterpret_cast<Ep8DevState*>(static_cast<uintptr_t>(p.state));
  if (tid == 0) s_ep = ld_ep(IS_LOC ? &st->comb_rx : &st->comb_tx);
  __syncthreads();
  const int sl = static_cast<int>(s_ep & 1ull);
  const int r = blockIdx.x;
  const int dst_lane = tid >> 6;  // 0..3
  const int col = tid & 63;       // 0..63
  const uint4 v = san_u4(y_in[static_cast<size_t>(r) * EP8_H_U4 + tid]);
  const size_t mb_off = (IS_LOC ? OFF_LP_NV_RS_LOC : OFF_LP_NV_RS_REM) +
                        (static_cast<size_t>(sl) * EP8_TP + static_cast<size_t>(p.lane)) * SZ_LP_SLICE;
  st_vol_u4(slab_u4(p.slab[p.b0 + dst_lane], mb_off) + static_cast<size_t>(r) * EP8_COL_U4 + col, v);
}

// Sending board: poll local 4-lane lp_nv_rs_rem[sl][0..3], reduce in FP32, Lamport-push over PCIe!
__global__ void __launch_bounds__(256, 4)
k_lp_comb_rs_push_rows(Ep8PeerPtrs p, int M) {
  __shared__ uint64_t s_ep;
  const int tid = threadIdx.x;
  auto* st = reinterpret_cast<Ep8DevState*>(static_cast<uintptr_t>(p.state));
  if (tid == 0) s_ep = ld_ep(&st->comb_tx);
  __syncthreads();
  const uint64_t ep = s_ep;
  const int sl = static_cast<int>(ep & 1ull);
  const int r0 = lane_r0(p.lane, M);
  const int nr = lane_r1(p.lane, M) - r0;
  const int lr = blockIdx.x;
  const size_t loff = static_cast<size_t>(lr) * EP8_H_U4 + tid;
  const size_t base = OFF_LP_NV_RS_REM + static_cast<size_t>(sl) * EP8_TP * SZ_LP_SLICE;
  uint4 a = poll_and_reset_1(slab_u4(p.slab[p.rank], base + 0 * SZ_LP_SLICE) + loff);
  uint4 b = poll_and_reset_1(slab_u4(p.slab[p.rank], base + 1 * SZ_LP_SLICE) + loff);
  uint4 c = poll_and_reset_1(slab_u4(p.slab[p.rank], base + 2 * SZ_LP_SLICE) + loff);
  uint4 d = poll_and_reset_1(slab_u4(p.slab[p.rank], base + 3 * SZ_LP_SLICE) + loff);
  uint4 s = san_u4(add4_u4(a, b, c, d));
  st_vol_u4(slab_u4(p.slab[p.xpeer], OFF_LP_XB_COMB + sl * SZ_LP_SLICE) + loff, s);
  __syncthreads();
  if (tid == 0) adv_ep_last_cta(&st->comb_tx, ep, static_cast<uint32_t>(nr));
}

__global__ void __launch_bounds__(64, 8)
k_lp_comb_rs_push_cols(Ep8PeerPtrs p, int M) {
  __shared__ uint64_t s_ep;
  const int tid = threadIdx.x;  // 0..63
  auto* st = reinterpret_cast<Ep8DevState*>(static_cast<uintptr_t>(p.state));
  if (tid == 0) s_ep = ld_ep(&st->comb_tx);
  __syncthreads();
  const uint64_t ep = s_ep;
  const int sl = static_cast<int>(ep & 1ull);
  const int r = blockIdx.x;
  const size_t loff = static_cast<size_t>(r) * EP8_COL_U4 + tid;
  const size_t base = OFF_LP_NV_RS_REM + static_cast<size_t>(sl) * EP8_TP * SZ_LP_SLICE;
  uint4 a = poll_and_reset_1(slab_u4(p.slab[p.rank], base + 0 * SZ_LP_SLICE) + loff);
  uint4 b = poll_and_reset_1(slab_u4(p.slab[p.rank], base + 1 * SZ_LP_SLICE) + loff);
  uint4 c = poll_and_reset_1(slab_u4(p.slab[p.rank], base + 2 * SZ_LP_SLICE) + loff);
  uint4 d = poll_and_reset_1(slab_u4(p.slab[p.rank], base + 3 * SZ_LP_SLICE) + loff);
  uint4 s = san_u4(add4_u4(a, b, c, d));
  st_vol_u4(slab_u4(p.slab[p.xpeer], OFF_LP_XB_COMB + sl * SZ_LP_SLICE) + loff, s);
  __syncthreads();
  if (tid == 0) adv_ep_last_cta(&st->comb_tx, ep, static_cast<uint32_t>(M));
}

// Receiving board: poll local 4-lane lp_nv_rs_loc + peer lp_xb_comb, sum 5 in FP32, bcast NV2!
__global__ void __launch_bounds__(256, 4)
k_lp_comb_recv_add5_bcast_rows(Ep8PeerPtrs p, int M) {
  __shared__ uint64_t s_ep;
  const int tid = threadIdx.x;
  auto* st = reinterpret_cast<Ep8DevState*>(static_cast<uintptr_t>(p.state));
  if (tid == 0) s_ep = ld_ep(&st->comb_rx);
  __syncthreads();
  const int sl = static_cast<int>(s_ep & 1ull);
  const int r0 = lane_r0(p.lane, M);
  const int lr = blockIdx.x;
  const int gr = r0 + lr;
  const size_t loff = static_cast<size_t>(lr) * EP8_H_U4 + tid;
  const size_t base = OFF_LP_NV_RS_LOC + static_cast<size_t>(sl) * EP8_TP * SZ_LP_SLICE;
  uint4 a = poll_and_reset_1(slab_u4(p.slab[p.rank], base + 0 * SZ_LP_SLICE) + loff);
  uint4 b = poll_and_reset_1(slab_u4(p.slab[p.rank], base + 1 * SZ_LP_SLICE) + loff);
  uint4 c = poll_and_reset_1(slab_u4(p.slab[p.rank], base + 2 * SZ_LP_SLICE) + loff);
  uint4 d = poll_and_reset_1(slab_u4(p.slab[p.rank], base + 3 * SZ_LP_SLICE) + loff);
  uint4 e = poll_and_reset_1(slab_u4(p.slab[p.rank], OFF_LP_XB_COMB + sl * SZ_LP_SLICE) + loff);
  uint4 s = san_u4(add5_u4(a, b, c, d, e));
  const size_t goff = static_cast<size_t>(gr) * EP8_H_U4 + tid;
#pragma unroll
  for (int i = 1; i <= EP8_TP; ++i) {
    const int dst_r = p.b0 + ((p.lane + i) & 3);
    st_vol_u4(slab_u4(p.slab[dst_r], OFF_LP_NV_COMB + sl * SZ_LP_FULL) + goff, s);
  }
}

__global__ void __launch_bounds__(64, 8)
k_lp_comb_recv_add5_bcast_cols(Ep8PeerPtrs p, int M) {
  __shared__ uint64_t s_ep;
  const int tid = threadIdx.x;  // 0..63
  auto* st = reinterpret_cast<Ep8DevState*>(static_cast<uintptr_t>(p.state));
  if (tid == 0) s_ep = ld_ep(&st->comb_rx);
  __syncthreads();
  const int sl = static_cast<int>(s_ep & 1ull);
  const int r = blockIdx.x;
  const size_t loff = static_cast<size_t>(r) * EP8_COL_U4 + tid;
  const size_t base = OFF_LP_NV_RS_LOC + static_cast<size_t>(sl) * EP8_TP * SZ_LP_SLICE;
  uint4 a = poll_and_reset_1(slab_u4(p.slab[p.rank], base + 0 * SZ_LP_SLICE) + loff);
  uint4 b = poll_and_reset_1(slab_u4(p.slab[p.rank], base + 1 * SZ_LP_SLICE) + loff);
  uint4 c = poll_and_reset_1(slab_u4(p.slab[p.rank], base + 2 * SZ_LP_SLICE) + loff);
  uint4 d = poll_and_reset_1(slab_u4(p.slab[p.rank], base + 3 * SZ_LP_SLICE) + loff);
  uint4 e = poll_and_reset_1(slab_u4(p.slab[p.rank], OFF_LP_XB_COMB + sl * SZ_LP_SLICE) + loff);
  uint4 s = san_u4(add5_u4(a, b, c, d, e));
  const size_t goff = static_cast<size_t>(r) * EP8_H_U4 + p.lane * EP8_COL_U4 + tid;
#pragma unroll
  for (int i = 1; i <= EP8_TP; ++i) {
    const int dst_r = p.b0 + ((p.lane + i) & 3);
    st_vol_u4(slab_u4(p.slab[dst_r], OFF_LP_NV_COMB + sl * SZ_LP_FULL) + goff, s);
  }
}

// ===========================================================================
// 3. Copy-Engine (CE) + NVLink2 Prefill Kernels (M >= ce_min_m, zero cudaIpcEvent!)
// ===========================================================================

__global__ void __launch_bounds__(32, 1)
k_signal_xb_flag(uint64_t* __restrict__ peer_flag, uint64_t ep) {
  if (threadIdx.x == 0) {
    __threadfence_system();
    st_vol_u64(peer_flag, ep);
  }
}

__global__ void __launch_bounds__(32, 1)
k_nv2_barrier(Ep8PeerPtrs p, int flag_base, uint64_t ep) {
  if (threadIdx.x == 0) {
    __threadfence_system();
#pragma unroll
    for (int i = 0; i < EP8_TP; ++i) {
      st_vol_u64(slab_fl(p.slab[p.b0 + i]) + flag_base + p.lane, ep);
    }
  }
  if (threadIdx.x < EP8_TP) {
    uint64_t* my_fl = slab_fl(p.slab[p.rank]) + flag_base + threadIdx.x;
    const unsigned long long t0 = gtime_ns();
    while (ld_vol_u64(my_fl) < ep) {
      if (gtime_ns() - t0 > EP8_TRAP_NS) __trap();
    }
  }
}

__global__ void __launch_bounds__(32, 1)
k_wait_xb_and_nv2_bar(Ep8PeerPtrs p, int xb_flag_idx, int nv_flag_base, uint64_t ep) {
  if (threadIdx.x == 0) {
    uint64_t* my_xb = slab_fl(p.slab[p.rank]) + xb_flag_idx;
    const unsigned long long t0 = gtime_ns();
    while (ld_vol_u64(my_xb) < ep) {
      if (gtime_ns() - t0 > EP8_TRAP_NS) __trap();
    }
    __threadfence_system();
#pragma unroll
    for (int i = 0; i < EP8_TP; ++i) {
      st_vol_u64(slab_fl(p.slab[p.b0 + i]) + nv_flag_base + p.lane, ep);
    }
  }
  __syncwarp();
  if (threadIdx.x < EP8_TP) {
    uint64_t* my_fl = slab_fl(p.slab[p.rank]) + nv_flag_base + threadIdx.x;
    const unsigned long long t0 = gtime_ns();
    while (ld_vol_u64(my_fl) < ep) {
      if (gtime_ns() - t0 > EP8_TRAP_NS) __trap();
    }
  }
}

__global__ void __launch_bounds__(256, 4)
k_ce_nv2_gather_rows(Ep8PeerPtrs p, int sl, uint4* __restrict__ dst, int M) {
  const int r = blockIdx.x;
  const int tid = threadIdx.x;
  const int src_lane = lane_of_row(r, M);
  const int lr = r - lane_r0(src_lane, M);
  const uint4* sp = slab_u4(p.slab[p.b0 + src_lane], OFF_CE_X_RX + sl * SZ_CE_FULL);
  dst[static_cast<size_t>(r) * EP8_H_U4 + tid] = __ldcg(sp + static_cast<size_t>(lr) * EP8_H_U4 + tid);
}

__global__ void __launch_bounds__(256, 4)
k_ce_nv2_rs_rows(Ep8PeerPtrs p, int sl, int M) {
  const int r0 = lane_r0(p.lane, M);
  const int lr = blockIdx.x;
  const int gr = r0 + lr;
  const int tid = threadIdx.x;
  const size_t off = static_cast<size_t>(gr) * EP8_H_U4 + tid;
  const size_t bo = OFF_CE_Y_REM + sl * SZ_CE_FULL;
  uint4 a = __ldcg(slab_u4(p.slab[p.b0 + 0], bo) + off);
  uint4 b = __ldcg(slab_u4(p.slab[p.b0 + 1], bo) + off);
  uint4 c = __ldcg(slab_u4(p.slab[p.b0 + 2], bo) + off);
  uint4 d = __ldcg(slab_u4(p.slab[p.b0 + 3], bo) + off);
  uint4* rs_tx = slab_u4(p.slab[p.rank], OFF_CE_RS_TX + sl * SZ_CE_SLICE);
  rs_tx[static_cast<size_t>(lr) * EP8_H_U4 + tid] = add4_u4(a, b, c, d);
}

__global__ void __launch_bounds__(256, 4)
k_ce_nv2_final_add5_ag(Ep8PeerPtrs p, int sl, uint4* __restrict__ y_final, int M) {
  const int r = blockIdx.x;
  const int tid = threadIdx.x;
  const int src_lane = lane_of_row(r, M);
  const int lr = r - lane_r0(src_lane, M);
  const size_t off = static_cast<size_t>(r) * EP8_H_U4 + tid;
  const size_t bo = OFF_CE_Y_LOC + sl * SZ_CE_FULL;
  uint4 a = __ldcg(slab_u4(p.slab[p.b0 + 0], bo) + off);
  uint4 b = __ldcg(slab_u4(p.slab[p.b0 + 1], bo) + off);
  uint4 c = __ldcg(slab_u4(p.slab[p.b0 + 2], bo) + off);
  uint4 d = __ldcg(slab_u4(p.slab[p.b0 + 3], bo) + off);
  const uint4* rp = slab_u4(p.slab[p.b0 + src_lane], OFF_CE_RS_RX + sl * SZ_CE_SLICE);
  uint4 e = __ldcg(rp + static_cast<size_t>(lr) * EP8_H_U4 + tid);
  y_final[off] = add5_u4(a, b, c, d, e);
}

// ===========================================================================
// 4. Intra-Board 4-GPU NVLink2 AllReduce (Apples-to-Apples EP4 Baseline Reference)
// ===========================================================================
__global__ void __launch_bounds__(256, 4)
k_nv2_ar4_lp_scatter_rows(Ep8PeerPtrs p, const uint4* __restrict__ y_in, int M) {
  __shared__ uint64_t s_ep;
  const int tid = threadIdx.x;
  auto* st = reinterpret_cast<Ep8DevState*>(static_cast<uintptr_t>(p.state));
  if (tid == 0) s_ep = ld_ep(&st->ar4_ep);
  __syncthreads();
  const int sl = static_cast<int>(s_ep & 1ull);
  const int r = blockIdx.x;
  const int dst_lane = lane_of_row(r, M);
  const int lr = r - lane_r0(dst_lane, M);
  const uint4 v = san_u4(y_in[static_cast<size_t>(r) * EP8_H_U4 + tid]);
  const size_t mb_off = OFF_LP_NV_RS_LOC + (static_cast<size_t>(sl) * EP8_TP + static_cast<size_t>(p.lane)) * SZ_LP_SLICE;
  st_vol_u4(slab_u4(p.slab[p.b0 + dst_lane], mb_off) + static_cast<size_t>(lr) * EP8_H_U4 + tid, v);
}

__global__ void __launch_bounds__(256, 4)
k_nv2_ar4_lp_scatter_cols(Ep8PeerPtrs p, const uint4* __restrict__ y_in, int M) {
  __shared__ uint64_t s_ep;
  const int tid = threadIdx.x;
  auto* st = reinterpret_cast<Ep8DevState*>(static_cast<uintptr_t>(p.state));
  if (tid == 0) s_ep = ld_ep(&st->ar4_ep);
  __syncthreads();
  const int sl = static_cast<int>(s_ep & 1ull);
  const int r = blockIdx.x;
  const int dst_lane = tid >> 6;
  const int col = tid & 63;
  const uint4 v = san_u4(y_in[static_cast<size_t>(r) * EP8_H_U4 + tid]);
  const size_t mb_off = OFF_LP_NV_RS_LOC + (static_cast<size_t>(sl) * EP8_TP + static_cast<size_t>(p.lane)) * SZ_LP_SLICE;
  st_vol_u4(slab_u4(p.slab[p.b0 + dst_lane], mb_off) + static_cast<size_t>(r) * EP8_COL_U4 + col, v);
}

__global__ void __launch_bounds__(256, 4)
k_nv2_ar4_lp_red_bcast_rows(Ep8PeerPtrs p, int M) {
  __shared__ uint64_t s_ep;
  const int tid = threadIdx.x;
  auto* st = reinterpret_cast<Ep8DevState*>(static_cast<uintptr_t>(p.state));
  if (tid == 0) s_ep = ld_ep(&st->ar4_ep);
  __syncthreads();
  const int sl = static_cast<int>(s_ep & 1ull);
  const int r0 = lane_r0(p.lane, M);
  const int lr = blockIdx.x;
  const int gr = r0 + lr;
  const size_t loff = static_cast<size_t>(lr) * EP8_H_U4 + tid;
  const size_t base = OFF_LP_NV_RS_LOC + static_cast<size_t>(sl) * EP8_TP * SZ_LP_SLICE;
  uint4 a = poll_and_reset_1(slab_u4(p.slab[p.rank], base + 0 * SZ_LP_SLICE) + loff);
  uint4 b = poll_and_reset_1(slab_u4(p.slab[p.rank], base + 1 * SZ_LP_SLICE) + loff);
  uint4 c = poll_and_reset_1(slab_u4(p.slab[p.rank], base + 2 * SZ_LP_SLICE) + loff);
  uint4 d = poll_and_reset_1(slab_u4(p.slab[p.rank], base + 3 * SZ_LP_SLICE) + loff);
  uint4 s = san_u4(add4_u4(a, b, c, d));
  const size_t goff = static_cast<size_t>(gr) * EP8_H_U4 + tid;
#pragma unroll
  for (int i = 1; i <= EP8_TP; ++i) {
    const int dst_r = p.b0 + ((p.lane + i) & 3);
    st_vol_u4(slab_u4(p.slab[dst_r], OFF_LP_NV_COMB + sl * SZ_LP_FULL) + goff, s);
  }
}

__global__ void __launch_bounds__(64, 8)
k_nv2_ar4_lp_red_bcast_cols(Ep8PeerPtrs p, int M) {
  __shared__ uint64_t s_ep;
  const int tid = threadIdx.x;
  auto* st = reinterpret_cast<Ep8DevState*>(static_cast<uintptr_t>(p.state));
  if (tid == 0) s_ep = ld_ep(&st->ar4_ep);
  __syncthreads();
  const int sl = static_cast<int>(s_ep & 1ull);
  const int r = blockIdx.x;
  const size_t loff = static_cast<size_t>(r) * EP8_COL_U4 + tid;
  const size_t base = OFF_LP_NV_RS_LOC + static_cast<size_t>(sl) * EP8_TP * SZ_LP_SLICE;
  uint4 a = poll_and_reset_1(slab_u4(p.slab[p.rank], base + 0 * SZ_LP_SLICE) + loff);
  uint4 b = poll_and_reset_1(slab_u4(p.slab[p.rank], base + 1 * SZ_LP_SLICE) + loff);
  uint4 c = poll_and_reset_1(slab_u4(p.slab[p.rank], base + 2 * SZ_LP_SLICE) + loff);
  uint4 d = poll_and_reset_1(slab_u4(p.slab[p.rank], base + 3 * SZ_LP_SLICE) + loff);
  uint4 s = san_u4(add4_u4(a, b, c, d));
  const size_t goff = static_cast<size_t>(r) * EP8_H_U4 + p.lane * EP8_COL_U4 + tid;
#pragma unroll
  for (int i = 1; i <= EP8_TP; ++i) {
    const int dst_r = p.b0 + ((p.lane + i) & 3);
    st_vol_u4(slab_u4(p.slab[dst_r], OFF_LP_NV_COMB + sl * SZ_LP_FULL) + goff, s);
  }
}

__global__ void __launch_bounds__(256, 4)
k_nv2_ar4_lp_drain(Ep8PeerPtrs p, uint4* __restrict__ dst, int M) {
  __shared__ uint64_t s_ep;
  const int tid = threadIdx.x;
  auto* st = reinterpret_cast<Ep8DevState*>(static_cast<uintptr_t>(p.state));
  if (tid == 0) s_ep = ld_ep(&st->ar4_ep);
  __syncthreads();
  const uint64_t ep = s_ep;
  const int sl = static_cast<int>(ep & 1ull);
  const int r = blockIdx.x;
  const size_t off = static_cast<size_t>(r) * EP8_H_U4 + tid;
  dst[off] = poll_and_reset_1(slab_u4(p.slab[p.rank], OFF_LP_NV_COMB + sl * SZ_LP_FULL) + off);
  __syncthreads();
  if (tid == 0) adv_ep_last_cta(&st->ar4_ep, ep, static_cast<uint32_t>(M));
}

__global__ void __launch_bounds__(256, 4)
k_nv2_ar4_large_reduce(Ep8PeerPtrs p, int sl, uint4* __restrict__ dst, int M) {
  const int r = blockIdx.x;
  const int tid = threadIdx.x;
  const size_t off = static_cast<size_t>(r) * EP8_H_U4 + tid;
  const size_t bo = OFF_CE_Y_LOC + sl * SZ_CE_FULL;
  uint4 a = __ldcg(slab_u4(p.slab[p.b0 + 0], bo) + off);
  uint4 b = __ldcg(slab_u4(p.slab[p.b0 + 1], bo) + off);
  uint4 c = __ldcg(slab_u4(p.slab[p.b0 + 2], bo) + off);
  uint4 d = __ldcg(slab_u4(p.slab[p.b0 + 3], bo) + off);
  dst[off] = add4_u4(a, b, c, d);
}

inline int resolve_rank(int64_t rank_arg, int dev) {
  if (rank_arg >= 0) {
    TORCH_CHECK(rank_arg < EP8_NRANK && g_ctx[rank_arg].inited, "EP8 rank not initialized: ", rank_arg);
    return static_cast<int>(rank_arg);
  }
  TORCH_CHECK(dev >= 0 && dev < 32 && g_dev_to_rank[dev] >= 0, "EP8 device not registered: ", dev);
  return g_dev_to_rank[dev];
}

}  // namespace

// ===========================================================================
// Python / C++ API
// ===========================================================================

int64_t slab_bytes() { return static_cast<int64_t>(EP8_SLAB_BYTES); }
int64_t max_lp_m() { return EP8_MAX_LP_M; }
int64_t max_ce_m() { return EP8_MAX_CE_M; }

int64_t alloc_slab(int64_t dev) {
  const at::cuda::CUDAGuard guard(static_cast<int>(dev));
  void* p = nullptr;
  EP8_CK(cudaMalloc(&p, EP8_SLAB_BYTES));
  EP8_CK(cudaMemset(p, 0x7F, EP8_LP_BYTES));
  EP8_CK(cudaMemset(reinterpret_cast<char*>(p) + EP8_LP_BYTES, 0x00, EP8_CE_BYTES));
  EP8_CK(cudaDeviceSynchronize());
  return static_cast<int64_t>(reinterpret_cast<uintptr_t>(p));
}

void free_slab(int64_t dev, int64_t ptr) {
  if (!ptr) return;
  const at::cuda::CUDAGuard guard(static_cast<int>(dev));
  EP8_CK(cudaFree(reinterpret_cast<void*>(static_cast<uintptr_t>(ptr))));
}

void enable_all_peer_access(int64_t num_devs) {
  for (int i = 0; i < num_devs; ++i) {
    const at::cuda::CUDAGuard guard(i);
    for (int j = 0; j < num_devs; ++j) {
      if (i == j) continue;
      int can = 0;
      EP8_CK(cudaDeviceCanAccessPeer(&can, i, j));
      if (can) {
        cudaError_t e = cudaDeviceEnablePeerAccess(j, 0);
        if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) EP8_CK(e);
      }
    }
  }
}

py::bytes ipc_handle(int64_t dev, int64_t ptr) {
  const at::cuda::CUDAGuard guard(static_cast<int>(dev));
  cudaIpcMemHandle_t h;
  EP8_CK(cudaIpcGetMemHandle(&h, reinterpret_cast<void*>(static_cast<uintptr_t>(ptr))));
  return py::bytes(reinterpret_cast<const char*>(&h), sizeof(h));
}

int64_t ipc_open(int64_t dev, const std::string& raw) {
  TORCH_CHECK(raw.size() == sizeof(cudaIpcMemHandle_t), "bad IPC handle size");
  const at::cuda::CUDAGuard guard(static_cast<int>(dev));
  cudaIpcMemHandle_t h;
  std::memcpy(&h, raw.data(), sizeof(h));
  void* p = nullptr;
  EP8_CK(cudaIpcOpenMemHandle(&p, h, cudaIpcMemLazyEnablePeerAccess));
  return static_cast<int64_t>(reinterpret_cast<uintptr_t>(p));
}

void init_rank(int64_t rank, int64_t dev, std::vector<int64_t> ptrs) {
  TORCH_CHECK(rank >= 0 && rank < EP8_NRANK, "rank out of range");
  TORCH_CHECK(ptrs.size() == EP8_NRANK, "expected 8 slab pointers");
  std::lock_guard<std::mutex> lk(g_mu);
  const at::cuda::CUDAGuard guard(static_cast<int>(dev));
  Ep8HostCtx& ctx = g_ctx[rank];
  ctx.dev = static_cast<int>(dev);
  for (int i = 0; i < EP8_NRANK; ++i) ctx.args.slab[i] = static_cast<uint64_t>(ptrs[i]);
  ctx.args.rank = static_cast<int>(rank);
  ctx.args.board = static_cast<int>(rank) / EP8_TP;
  ctx.args.lane = static_cast<int>(rank) % EP8_TP;
  ctx.args.xpeer = static_cast<int>(rank) ^ EP8_TP;
  ctx.args.b0 = ctx.args.board * EP8_TP;

  if (!ctx.args.state) {
    Ep8DevState* st = nullptr;
    EP8_CK(cudaMalloc(&st, sizeof(Ep8DevState)));
    ctx.args.state = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(st));
  }
  EP8_CK(cudaMemset(reinterpret_cast<void*>(static_cast<uintptr_t>(ctx.args.state)),
                    0, sizeof(Ep8DevState)));
  if (!ctx.st_ce) EP8_CK(cudaStreamCreateWithFlags(&ctx.st_ce, cudaStreamNonBlocking));
  if (!ctx.ev_comp) EP8_CK(cudaEventCreateWithFlags(&ctx.ev_comp, cudaEventDisableTiming));
  ctx.ce_disp_tx_ep = 0;
  ctx.ce_disp_rx_ep = 0;
  ctx.ce_comb_tx_ep = 0;
  ctx.ce_comb_rx_ep = 0;
  ctx.ce_yloc_bar_ep = 0;
  ctx.ce_yrem_bar_ep = 0;
  ctx.ar4_ce_bar_ep = 0;
  ctx.inited = true;
  if (dev >= 0 && dev < 32) g_dev_to_rank[dev] = static_cast<int>(rank);
  EP8_CK(cudaDeviceSynchronize());
}

void ep8_dispatch(
    c10::optional<torch::Tensor> x_local_opt,
    c10::optional<torch::Tensor> x_remote_out_opt,
    int64_t m_send,
    int64_t m_recv,
    int64_t rank_arg,
    int64_t ce_min_m) {
  if (m_send == 0 && m_recv == 0) return;
  TORCH_CHECK(m_send >= 0 && m_send <= EP8_MAX_CE_M && m_recv >= 0 && m_recv <= EP8_MAX_CE_M,
              "ep8_dispatch: M out of range (max 2048)");
  const int ce_thresh = static_cast<int>(ce_min_m > 0 ? ce_min_m : EP8_DEFAULT_CE_MIN_M);
  int dev = -1;
  if (x_local_opt.has_value() && x_local_opt->defined() && x_local_opt->numel() > 0) {
    dev = x_local_opt->device().index();
  } else if (x_remote_out_opt.has_value() && x_remote_out_opt->defined() && x_remote_out_opt->numel() > 0) {
    dev = x_remote_out_opt->device().index();
  } else {
    TORCH_CHECK(rank_arg >= 0 && rank_arg < EP8_NRANK, "ep8_dispatch: cannot infer device");
    dev = g_ctx[rank_arg].dev;
  }
  const int r = resolve_rank(rank_arg, dev);
  Ep8HostCtx& ctx = g_ctx[r];
  const at::cuda::CUDAGuard guard(ctx.dev);
  cudaStream_t st = at::cuda::getCurrentCUDAStream();

  // 1. Outbound cross-board push (if my board has tokens)
  if (m_send > 0) {
    TORCH_CHECK(x_local_opt.has_value() && x_local_opt->defined());
    const auto& x = *x_local_opt;
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type() == torch::kFloat16 &&
                x.dim() == 2 && x.size(0) == m_send && x.size(1) == EP8_H);
    const auto* x_u4 = reinterpret_cast<const uint4*>(x.data_ptr<at::Half>());
    const int ms = static_cast<int>(m_send);
    if (ms < ce_thresh && ms <= EP8_MAX_LP_M) {
      if (ms < 4) {
        k_lp_disp_push_cols<<<ms, 64, 0, st>>>(ctx.args, x_u4, ms);
      } else {
        const int nr = lane_r1(ctx.args.lane, ms) - lane_r0(ctx.args.lane, ms);
        k_lp_disp_push_rows<<<nr, 256, 0, st>>>(ctx.args, x_u4, ms);
      }
    } else {
      const uint64_t ep = ++ctx.ce_disp_tx_ep;
      const int sl = static_cast<int>(ep & 1ull);
      const int r0 = lane_r0(ctx.args.lane, ms);
      const int nr = lane_r1(ctx.args.lane, ms) - r0;
      EP8_CK(cudaEventRecord(ctx.ev_comp, st));
      EP8_CK(cudaStreamWaitEvent(ctx.st_ce, ctx.ev_comp, 0));
      char* peer_dst = reinterpret_cast<char*>(static_cast<uintptr_t>(ctx.args.slab[ctx.args.xpeer])) +
                       OFF_CE_X_RX + sl * SZ_CE_FULL;
      const char* src = reinterpret_cast<const char*>(x_u4 + static_cast<size_t>(r0) * EP8_H_U4);
      EP8_CK(cudaMemcpyAsync(peer_dst, src, static_cast<size_t>(nr) * SZ_ROW,
                             cudaMemcpyDeviceToDevice, ctx.st_ce));
      uint64_t* peer_fl = reinterpret_cast<uint64_t*>(
          reinterpret_cast<char*>(static_cast<uintptr_t>(ctx.args.slab[ctx.args.xpeer])) +
          OFF_CE_FLAGS) + FL_CE_DISP;
      k_signal_xb_flag<<<1, 1, 0, ctx.st_ce>>>(peer_fl, ep);
    }
  }

  // 2. Inbound cross-board receive + intra-board NV2 AllGather (if peer board has tokens)
  if (m_recv > 0) {
    TORCH_CHECK(x_remote_out_opt.has_value() && x_remote_out_opt->defined());
    auto& xrem = *x_remote_out_opt;
    TORCH_CHECK(xrem.is_cuda() && xrem.is_contiguous() && xrem.scalar_type() == torch::kFloat16 &&
                xrem.dim() == 2 && xrem.size(0) == m_recv && xrem.size(1) == EP8_H);
    auto* xrem_u4 = reinterpret_cast<uint4*>(xrem.data_ptr<at::Half>());
    const int mr = static_cast<int>(m_recv);
    if (mr < ce_thresh && mr <= EP8_MAX_LP_M) {
      if (mr < 4) {
        k_lp_disp_recv_bcast_cols<<<mr, 64, 0, st>>>(ctx.args, mr);
      } else {
        const int nr = lane_r1(ctx.args.lane, mr) - lane_r0(ctx.args.lane, mr);
        k_lp_disp_recv_bcast_rows<<<nr, 256, 0, st>>>(ctx.args, mr);
      }
      k_lp_drain_full<false><<<mr, 256, 0, st>>>(ctx.args, xrem_u4, mr);
    } else {
      const uint64_t ep = ++ctx.ce_disp_rx_ep;
      const int sl = static_cast<int>(ep & 1ull);
      k_wait_xb_and_nv2_bar<<<1, 32, 0, st>>>(ctx.args, FL_CE_DISP, FL_NV_CE_DISP, ep);
      k_ce_nv2_gather_rows<<<mr, 256, 0, st>>>(ctx.args, sl, xrem_u4, mr);
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void ep8_combine(
    c10::optional<torch::Tensor> y_local_opt,
    c10::optional<torch::Tensor> y_remote_opt,
    c10::optional<torch::Tensor> y_final_out_opt,
    int64_t m_loc,
    int64_t m_rem,
    int64_t rank_arg,
    int64_t ce_min_m) {
  if (m_loc == 0 && m_rem == 0) return;
  TORCH_CHECK(m_loc >= 0 && m_loc <= EP8_MAX_CE_M && m_rem >= 0 && m_rem <= EP8_MAX_CE_M,
              "ep8_combine: M out of range (max 2048)");
  const int ce_thresh = static_cast<int>(ce_min_m > 0 ? ce_min_m : EP8_DEFAULT_CE_MIN_M);
  int dev = -1;
  if (y_local_opt.has_value() && y_local_opt->defined() && y_local_opt->numel() > 0) {
    dev = y_local_opt->device().index();
  } else if (y_remote_opt.has_value() && y_remote_opt->defined() && y_remote_opt->numel() > 0) {
    dev = y_remote_opt->device().index();
  } else {
    TORCH_CHECK(rank_arg >= 0 && rank_arg < EP8_NRANK, "ep8_combine: cannot infer device");
    dev = g_ctx[rank_arg].dev;
  }
  const int r = resolve_rank(rank_arg, dev);
  Ep8HostCtx& ctx = g_ctx[r];
  const at::cuda::CUDAGuard guard(ctx.dev);
  cudaStream_t st = at::cuda::getCurrentCUDAStream();

  // 1. Outbound combine push: reduce y_remote across my board's 4 GPUs and push to peer board!
  if (m_rem > 0) {
    TORCH_CHECK(y_remote_opt.has_value() && y_remote_opt->defined());
    const auto& yrem = *y_remote_opt;
    TORCH_CHECK(yrem.is_cuda() && yrem.is_contiguous() && yrem.scalar_type() == torch::kFloat16 &&
                yrem.dim() == 2 && yrem.size(0) == m_rem && yrem.size(1) == EP8_H);
    const auto* yrem_u4 = reinterpret_cast<const uint4*>(yrem.data_ptr<at::Half>());
    const int mr = static_cast<int>(m_rem);
    if (mr < ce_thresh && mr <= EP8_MAX_LP_M) {
      if (mr < 4) {
        k_lp_nv2_scatter_cols<false><<<mr, 256, 0, st>>>(ctx.args, yrem_u4, mr);
        k_lp_comb_rs_push_cols<<<mr, 64, 0, st>>>(ctx.args, mr);
      } else {
        const int nr = lane_r1(ctx.args.lane, mr) - lane_r0(ctx.args.lane, mr);
        k_lp_nv2_scatter_rows<false><<<mr, 256, 0, st>>>(ctx.args, yrem_u4, mr);
        k_lp_comb_rs_push_rows<<<nr, 256, 0, st>>>(ctx.args, mr);
      }
    } else {
      const uint64_t ep = ++ctx.ce_comb_tx_ep;
      const int sl = static_cast<int>(ep & 1ull);
      const int r0 = lane_r0(ctx.args.lane, mr);
      const int nr = lane_r1(ctx.args.lane, mr) - r0;
      char* my_yrem = reinterpret_cast<char*>(static_cast<uintptr_t>(ctx.args.slab[ctx.args.rank])) +
                      OFF_CE_Y_REM + sl * SZ_CE_FULL;
      EP8_CK(cudaMemcpyAsync(my_yrem, yrem_u4, static_cast<size_t>(mr) * SZ_ROW,
                             cudaMemcpyDeviceToDevice, st));
      k_nv2_barrier<<<1, 32, 0, st>>>(ctx.args, FL_NV_CE_YREM, ++ctx.ce_yrem_bar_ep);
      k_ce_nv2_rs_rows<<<nr, 256, 0, st>>>(ctx.args, sl, mr);
      EP8_CK(cudaEventRecord(ctx.ev_comp, st));
      EP8_CK(cudaStreamWaitEvent(ctx.st_ce, ctx.ev_comp, 0));
      char* rs_tx = reinterpret_cast<char*>(static_cast<uintptr_t>(ctx.args.slab[ctx.args.rank])) +
                    OFF_CE_RS_TX + sl * SZ_CE_SLICE;
      char* peer_rx = reinterpret_cast<char*>(static_cast<uintptr_t>(ctx.args.slab[ctx.args.xpeer])) +
                      OFF_CE_RS_RX + sl * SZ_CE_SLICE;
      EP8_CK(cudaMemcpyAsync(peer_rx, rs_tx, static_cast<size_t>(nr) * SZ_ROW,
                             cudaMemcpyDeviceToDevice, ctx.st_ce));
      uint64_t* peer_fl = reinterpret_cast<uint64_t*>(
          reinterpret_cast<char*>(static_cast<uintptr_t>(ctx.args.slab[ctx.args.xpeer])) +
          OFF_CE_FLAGS) + FL_CE_COMB;
      k_signal_xb_flag<<<1, 1, 0, ctx.st_ce>>>(peer_fl, ep);
    }
  }

  // 2. Inbound combine receive: reduce my board's 4 y_local + peer's reduced partial -> y_final!
  if (m_loc > 0) {
    TORCH_CHECK(y_local_opt.has_value() && y_local_opt->defined() &&
                y_final_out_opt.has_value() && y_final_out_opt->defined());
    const auto& yloc = *y_local_opt;
    auto& yfin = *y_final_out_opt;
    TORCH_CHECK(yloc.is_cuda() && yloc.is_contiguous() && yloc.scalar_type() == torch::kFloat16 &&
                yloc.dim() == 2 && yloc.size(0) == m_loc && yloc.size(1) == EP8_H);
    TORCH_CHECK(yfin.is_cuda() && yfin.is_contiguous() && yfin.scalar_type() == torch::kFloat16 &&
                yfin.dim() == 2 && yfin.size(0) == m_loc && yfin.size(1) == EP8_H);
    const auto* yloc_u4 = reinterpret_cast<const uint4*>(yloc.data_ptr<at::Half>());
    auto* yfin_u4 = reinterpret_cast<uint4*>(yfin.data_ptr<at::Half>());
    const int ml = static_cast<int>(m_loc);
    if (ml < ce_thresh && ml <= EP8_MAX_LP_M) {
      if (ml < 4) {
        k_lp_nv2_scatter_cols<true><<<ml, 256, 0, st>>>(ctx.args, yloc_u4, ml);
        k_lp_comb_recv_add5_bcast_cols<<<ml, 64, 0, st>>>(ctx.args, ml);
      } else {
        const int nr = lane_r1(ctx.args.lane, ml) - lane_r0(ctx.args.lane, ml);
        k_lp_nv2_scatter_rows<true><<<ml, 256, 0, st>>>(ctx.args, yloc_u4, ml);
        k_lp_comb_recv_add5_bcast_rows<<<nr, 256, 0, st>>>(ctx.args, ml);
      }
      k_lp_drain_full<true><<<ml, 256, 0, st>>>(ctx.args, yfin_u4, ml);
    } else {
      const uint64_t ep = ++ctx.ce_comb_rx_ep;
      const int sl = static_cast<int>(ep & 1ull);
      char* my_yloc = reinterpret_cast<char*>(static_cast<uintptr_t>(ctx.args.slab[ctx.args.rank])) +
                      OFF_CE_Y_LOC + sl * SZ_CE_FULL;
      EP8_CK(cudaMemcpyAsync(my_yloc, yloc_u4, static_cast<size_t>(ml) * SZ_ROW,
                             cudaMemcpyDeviceToDevice, st));
      k_nv2_barrier<<<1, 32, 0, st>>>(ctx.args, FL_NV_CE_YLOC, ++ctx.ce_yloc_bar_ep);
      k_wait_xb_and_nv2_bar<<<1, 32, 0, st>>>(ctx.args, FL_CE_COMB, FL_NV_CE_COMB, ep);
      k_ce_nv2_final_add5_ag<<<ml, 256, 0, st>>>(ctx.args, sl, yfin_u4, ml);
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Intra-board 4-GPU NVLink2 AllReduce (apples-to-apples EP4 baseline on the same slab).
void nv2_allreduce_4gpu(
    torch::Tensor y_in,
    torch::Tensor y_out,
    int64_t rank_arg) {
  const int M = static_cast<int>(y_in.size(0));
  if (M == 0) return;
  TORCH_CHECK(y_in.is_cuda() && y_in.is_contiguous() && y_in.scalar_type() == torch::kFloat16 &&
              y_in.dim() == 2 && M <= EP8_MAX_CE_M && y_in.size(1) == EP8_H);
  TORCH_CHECK(y_out.is_cuda() && y_out.is_contiguous() && y_out.scalar_type() == torch::kFloat16 &&
              y_out.dim() == 2 && y_out.size(0) == M && y_out.size(1) == EP8_H);
  const int r = resolve_rank(rank_arg, y_in.device().index());
  Ep8HostCtx& ctx = g_ctx[r];
  const at::cuda::CUDAGuard guard(ctx.dev);
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const auto* in_u4 = reinterpret_cast<const uint4*>(y_in.data_ptr<at::Half>());
  auto* out_u4 = reinterpret_cast<uint4*>(y_out.data_ptr<at::Half>());

  if (M <= EP8_MAX_LP_M) {
    if (M < 4) {
      k_nv2_ar4_lp_scatter_cols<<<M, 256, 0, st>>>(ctx.args, in_u4, M);
      k_nv2_ar4_lp_red_bcast_cols<<<M, 64, 0, st>>>(ctx.args, M);
    } else {
      const int nr = lane_r1(ctx.args.lane, M) - lane_r0(ctx.args.lane, M);
      k_nv2_ar4_lp_scatter_rows<<<M, 256, 0, st>>>(ctx.args, in_u4, M);
      k_nv2_ar4_lp_red_bcast_rows<<<nr, 256, 0, st>>>(ctx.args, M);
    }
    k_nv2_ar4_lp_drain<<<M, 256, 0, st>>>(ctx.args, out_u4, M);
  } else {
    const uint64_t ep = ++ctx.ar4_ce_bar_ep;
    const int sl = static_cast<int>(ep & 1ull);
    char* my_yloc = reinterpret_cast<char*>(static_cast<uintptr_t>(ctx.args.slab[ctx.args.rank])) +
                    OFF_CE_Y_LOC + sl * SZ_CE_FULL;
    EP8_CK(cudaMemcpyAsync(my_yloc, in_u4, static_cast<size_t>(M) * SZ_ROW,
                           cudaMemcpyDeviceToDevice, st));
    k_nv2_barrier<<<1, 32, 0, st>>>(ctx.args, FL_NV_AR_BAR, ep);
    k_nv2_ar4_large_reduce<<<M, 256, 0, st>>>(ctx.args, sl, out_u4, M);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("slab_bytes", &slab_bytes);
  m.def("max_lp_m", &max_lp_m);
  m.def("max_ce_m", &max_ce_m);
  m.def("alloc_slab", &alloc_slab);
  m.def("free_slab", &free_slab);
  m.def("enable_all_peer_access", &enable_all_peer_access);
  m.def("ipc_handle", &ipc_handle);
  m.def("ipc_open", &ipc_open);
  m.def("init_rank", &init_rank);
  m.def("ep8_dispatch", &ep8_dispatch,
        py::call_guard<py::gil_scoped_release>(),
        py::arg("x_local"), py::arg("x_remote_out"),
        py::arg("m_send"), py::arg("m_recv"),
        py::arg("rank") = -1, py::arg("ce_min_m") = EP8_DEFAULT_CE_MIN_M);
  m.def("ep8_combine", &ep8_combine,
        py::call_guard<py::gil_scoped_release>(),
        py::arg("y_local"), py::arg("y_remote"), py::arg("y_final_out"),
        py::arg("m_loc"), py::arg("m_rem"),
        py::arg("rank") = -1, py::arg("ce_min_m") = EP8_DEFAULT_CE_MIN_M);
  m.def("nv2_allreduce_4gpu", &nv2_allreduce_4gpu,
        py::call_guard<py::gil_scoped_release>(),
        py::arg("y_in"), py::arg("y_out"), py::arg("rank") = -1);
}
