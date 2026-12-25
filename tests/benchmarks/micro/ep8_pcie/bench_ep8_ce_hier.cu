// SPDX-License-Identifier: Apache-2.0
// bench_ep8_ce_hier.cu - Zero-spill Volta (sm_70) Row-Sharded Copy-Engine (CE) + NVLink2
// vs Pure-Lamport 2-Level Hierarchical EP8 Collective Benchmark (0 __threadfence_system!).

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

#define CK(call)                                                                 \
  do {                                                                           \
    cudaError_t err__ = (call);                                                  \
    if (err__ != cudaSuccess) {                                                  \
      fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,              \
              cudaGetErrorString(err__));                                        \
      exit(1);                                                                   \
    }                                                                            \
  } while (0)

constexpr int NGPU = 8;
constexpr int H_DIM = 2048;
constexpr int H_U4 = H_DIM / 8;  // 256 uint4 per row (4096 B)
constexpr int MAX_M = 2048;
constexpr uint32_t SENT16 = 0x7F7Fu;
constexpr uint32_t SENT32 = 0x7F7F7F7Fu;
constexpr uint32_t SANIT16 = 0x7E00u;
constexpr unsigned long long TRAP_NS = 5000000000ull;

__device__ __forceinline__ unsigned long long gtime_ns() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
__device__ __forceinline__ uint32_t san_h2(uint32_t v) {
  uint32_t lo = v & 0xFFFFu, hi = v >> 16;
  if (lo == SENT16) lo = SANIT16;
  if (hi == SENT16) hi = SANIT16;
  return lo | (hi << 16);
}
__device__ __forceinline__ bool has_sent(const uint4& v) {
  return ((v.x & 0xFFFFu) == SENT16) || ((v.x >> 16) == SENT16) ||
         ((v.y & 0xFFFFu) == SENT16) || ((v.y >> 16) == SENT16) ||
         ((v.z & 0xFFFFu) == SENT16) || ((v.z >> 16) == SENT16) ||
         ((v.w & 0xFFFFu) == SENT16) || ((v.w >> 16) == SENT16);
}
__device__ __forceinline__ void st_vol(uint4* p, const uint4& v) {
  asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};"
               :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ uint4 ld_vol(const uint4* p) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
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
__device__ __forceinline__ uint32_t add5_h2(uint32_t a, uint32_t b, uint32_t c, uint32_t d, uint32_t e) {
  float2 fa = __half22float2(*reinterpret_cast<const __half2*>(&a));
  float2 fb = __half22float2(*reinterpret_cast<const __half2*>(&b));
  float2 fc = __half22float2(*reinterpret_cast<const __half2*>(&c));
  float2 fd = __half22float2(*reinterpret_cast<const __half2*>(&d));
  float2 fe = __half22float2(*reinterpret_cast<const __half2*>(&e));
  __half2 r = __floats2half2_rn(fa.x + fb.x + fc.x + fd.x + fe.x,
                                fa.y + fb.y + fc.y + fd.y + fe.y);
  return *reinterpret_cast<uint32_t*>(&r);
}

// Intra-board NV2 AllGather of 4 contiguous row blocks directly into local x_remote (Pull from NV2 peers!)
// Since NV2 reads run at ~47 GB/s/link (3 links = ~140 GB/s!), after cudaStreamWaitEvent on all 4 peers' CE copies,
// a single NV2 gather kernel copies the other 3 lanes' row chunks into local HBM with ZERO extra sync!
__global__ void __launch_bounds__(256)
k_nv2_gather_rows(
    const uint4* __restrict__ p0,
    const uint4* __restrict__ p1,
    const uint4* __restrict__ p2,
    const uint4* __restrict__ p3,
    uint4* __restrict__ dst,
    int M, int my_lane) {
  const int rows_per = M / 4;
  const int r = blockIdx.x;
  const int tid = threadIdx.x;  // 0..255 -> 1 uint4 each = 2048 fp16!
  const int src_lane = r / rows_per;
  if (src_lane == my_lane) return;  // already in our local dst buffer from CE!
  const uint4* sp = (src_lane == 0) ? p0 : (src_lane == 1) ? p1 : (src_lane == 2) ? p2 : p3;
  dst[(size_t)r * H_U4 + tid] = sp[(size_t)r * H_U4 + tid];
}

// Intra-board NV2 Reduce-Scatter of rows [my_lane*rows_per .. +rows_per) from 4 local peers' y_remote
// directly into local contiguous rs_out [rows_per, 2048] (ready for immediate CE cudaMemcpyPeerAsync!)
__global__ void __launch_bounds__(256)
k_nv2_rs_rows(
    const uint4* __restrict__ y0,
    const uint4* __restrict__ y1,
    const uint4* __restrict__ y2,
    const uint4* __restrict__ y3,
    uint4* __restrict__ rs_out,
    int M, int my_lane) {
  const int rows_per = M / 4;
  const int lr = blockIdx.x;  // 0..rows_per-1
  const int gr = my_lane * rows_per + lr;
  const int tid = threadIdx.x;
  const size_t off = (size_t)gr * H_U4 + tid;
  uint4 a = y0[off], b = y1[off], c = y2[off], d = y3[off];
  rs_out[(size_t)lr * H_U4 + tid] = make_uint4(
      add4_h2(a.x, b.x, c.x, d.x), add4_h2(a.y, b.y, c.y, d.y),
      add4_h2(a.z, b.z, c.z, d.z), add4_h2(a.w, b.w, c.w, d.w));
}

// Final Combine on receiving board: each GPU reads all 4 local peers' y_local + all 4 local peers'
// received remote slices (via NV2) and writes full Y_final [M, 2048] in ONE kernel launch!
__global__ void __launch_bounds__(256)
k_nv2_final_add5_allgather(
    const uint4* __restrict__ yl0,
    const uint4* __restrict__ yl1,
    const uint4* __restrict__ yl2,
    const uint4* __restrict__ yl3,
    const uint4* __restrict__ rem0,
    const uint4* __restrict__ rem1,
    const uint4* __restrict__ rem2,
    const uint4* __restrict__ rem3,
    uint4* __restrict__ y_final,
    int M) {
  const int rows_per = M / 4;
  const int r = blockIdx.x;
  const int tid = threadIdx.x;
  const int src_lane = r / rows_per;
  const int lr = r - src_lane * rows_per;
  const uint4* rp = (src_lane == 0) ? rem0 : (src_lane == 1) ? rem1 : (src_lane == 2) ? rem2 : rem3;
  const size_t off = (size_t)r * H_U4 + tid;
  uint4 a = yl0[off], b = yl1[off], c = yl2[off], d = yl3[off];
  uint4 e = rp[(size_t)lr * H_U4 + tid];
  y_final[off] = make_uint4(
      add5_h2(a.x, b.x, c.x, d.x, e.x), add5_h2(a.y, b.y, c.y, d.y, e.y),
      add5_h2(a.z, b.z, c.z, d.z, e.z), add5_h2(a.w, b.w, c.w, d.w, e.w));
}

// Pure-Lamport Fused Dispatch & Combine (ZERO __threadfence_system, ZERO cudaEvent, 100% single-stream!)
// Push: GPU r sanitizes and pushes its M/4 contiguous rows directly into cross-board peer r^4's x_mb[sl]!
__global__ void __launch_bounds__(256)
k_lp_xboard_push_rows(const uint4* __restrict__ x_local, uint4* __restrict__ peer_mb, int M, int my_lane) {
  const int rows_per = M / 4;
  const int lr = blockIdx.x;
  const int gr = my_lane * rows_per + lr;
  const int tid = threadIdx.x;
  uint4 v = x_local[(size_t)gr * H_U4 + tid];
  v.x = san_h2(v.x); v.y = san_h2(v.y); v.z = san_h2(v.z); v.w = san_h2(v.w);
  st_vol(peer_mb + (size_t)lr * H_U4 + tid, v);
}

// Recv+AllGather: each GPU polls ALL 4 intra-board GPUs' x_mb[sl] directly (own local HBM + 3 NV2 peers!)
// Wait: ONLY owner resets its own x_mb[sl]? Better: each GPU polls its OWN x_mb[sl] (fast local spin!)
// and immediately broadcasts to all 4 local peers' x_ag_mb[sl] — or simpler: GPU r polls own x_mb[sl],
// writes sanitized uint4 to all 4 NV2 peers' x_remote_mb[sl], then each GPU polls its own x_remote_mb[sl]!
__global__ void __launch_bounds__(256)
k_lp_recv_and_nv2_bcast(
    uint4* __restrict__ my_xb_mb,
    uint4* __restrict__ nv_mb0,
    uint4* __restrict__ nv_mb1,
    uint4* __restrict__ nv_mb2,
    uint4* __restrict__ nv_mb3,
    int M, int my_lane) {
  const int rows_per = M / 4;
  const int lr = blockIdx.x;
  const int gr = my_lane * rows_per + lr;
  const int tid = threadIdx.x;
  const size_t loff = (size_t)lr * H_U4 + tid;
  uint4 v = ld_vol(my_xb_mb + loff);
  if (has_sent(v)) {
    const unsigned long long t0 = gtime_ns();
    while (has_sent(v)) {
      if (gtime_ns() - t0 > TRAP_NS) asm("trap;");
      v = ld_vol(my_xb_mb + loff);
    }
  }
  const uint4 sent = make_uint4(SENT32, SENT32, SENT32, SENT32);
  st_vol(my_xb_mb + loff, sent);
  const size_t goff = (size_t)gr * H_U4 + tid;
  st_vol(nv_mb0 + goff, v);
  st_vol(nv_mb1 + goff, v);
  st_vol(nv_mb2 + goff, v);
  st_vol(nv_mb3 + goff, v);
}

__global__ void __launch_bounds__(256)
k_lp_drain_full(uint4* __restrict__ my_full_mb, uint4* __restrict__ dst, int M) {
  const int r = blockIdx.x;
  const int tid = threadIdx.x;
  const size_t off = (size_t)r * H_U4 + tid;
  uint4 v = ld_vol(my_full_mb + off);
  if (has_sent(v)) {
    const unsigned long long t0 = gtime_ns();
    while (has_sent(v)) {
      if (gtime_ns() - t0 > TRAP_NS) asm("trap;");
      v = ld_vol(my_full_mb + off);
    }
  }
  dst[off] = v;
  st_vol(my_full_mb + off, make_uint4(SENT32, SENT32, SENT32, SENT32));
}

// Fused Lamport Combine Push: NV2 Reduce-Scatter of y_remote -> direct Lamport PCIe push to peer_comb_mb!
__global__ void __launch_bounds__(256)
k_lp_nv2_rs_xboard_push(
    const uint4* __restrict__ y0,
    const uint4* __restrict__ y1,
    const uint4* __restrict__ y2,
    const uint4* __restrict__ y3,
    uint4* __restrict__ peer_comb_mb,
    int M, int my_lane) {
  const int rows_per = M / 4;
  const int lr = blockIdx.x;
  const int gr = my_lane * rows_per + lr;
  const int tid = threadIdx.x;
  const size_t off = (size_t)gr * H_U4 + tid;
  uint4 a = y0[off], b = y1[off], c = y2[off], d = y3[off];
  uint4 s = make_uint4(
      san_h2(add4_h2(a.x, b.x, c.x, d.x)), san_h2(add4_h2(a.y, b.y, c.y, d.y)),
      san_h2(add4_h2(a.z, b.z, c.z, d.z)), san_h2(add4_h2(a.w, b.w, c.w, d.w)));
  st_vol(peer_comb_mb + (size_t)lr * H_U4 + tid, s);
}

// Fused Lamport Combine Recv: poll own comb_mb -> add 4 local peers' y_local -> bcast NV2 full_mb!
__global__ void __launch_bounds__(256)
k_lp_comb_recv_add5_bcast(
    const uint4* __restrict__ yl0,
    const uint4* __restrict__ yl1,
    const uint4* __restrict__ yl2,
    const uint4* __restrict__ yl3,
    uint4* __restrict__ my_comb_mb,
    uint4* __restrict__ nv_fmb0,
    uint4* __restrict__ nv_fmb1,
    uint4* __restrict__ nv_fmb2,
    uint4* __restrict__ nv_fmb3,
    int M, int my_lane) {
  const int rows_per = M / 4;
  const int lr = blockIdx.x;
  const int gr = my_lane * rows_per + lr;
  const int tid = threadIdx.x;
  const size_t loff = (size_t)lr * H_U4 + tid;
  uint4 e = ld_vol(my_comb_mb + loff);
  if (has_sent(e)) {
    const unsigned long long t0 = gtime_ns();
    while (has_sent(e)) {
      if (gtime_ns() - t0 > TRAP_NS) asm("trap;");
      e = ld_vol(my_comb_mb + loff);
    }
  }
  st_vol(my_comb_mb + loff, make_uint4(SENT32, SENT32, SENT32, SENT32));
  const size_t goff = (size_t)gr * H_U4 + tid;
  uint4 a = yl0[goff], b = yl1[goff], c = yl2[goff], d = yl3[goff];
  uint4 s = make_uint4(
      san_h2(add5_h2(a.x, b.x, c.x, d.x, e.x)), san_h2(add5_h2(a.y, b.y, c.y, d.y, e.y)),
      san_h2(add5_h2(a.z, b.z, c.z, d.z, e.z)), san_h2(add5_h2(a.w, b.w, c.w, d.w, e.w)));
  st_vol(nv_fmb0 + goff, s);
  st_vol(nv_fmb1 + goff, s);
  st_vol(nv_fmb2 + goff, s);
  st_vol(nv_fmb3 + goff, s);
}

struct GpuCtx {
  cudaStream_t st;
  cudaStream_t st_ce;
  cudaEvent_t ev_disp[2];
  cudaEvent_t ev_comb[2];
  cudaEvent_t ev_rs[2];
  uint4* x_local;
  uint4* x_remote[2];
  uint4* y_local;
  uint4* y_remote;
  uint4* y_final[2];
  uint4* rs_tx[2];
  uint4* rs_rx[2];
  uint4* lp_xb_disp[2];
  uint4* lp_xb_comb[2];
  uint4* lp_nv_disp[2];
  uint4* lp_nv_comb[2];
};

static GpuCtx G[NGPU];

template <typename Fn>
void run_parallel_8(Fn&& fn) {
  std::thread th[NGPU];
  for (int r = 0; r < NGPU; r++) {
    th[r] = std::thread([r, &fn]() {
      CK(cudaSetDevice(r));
      fn(r);
    });
  }
  for (int r = 0; r < NGPU; r++) th[r].join();
}

int main() {
  for (int i = 0; i < NGPU; i++) {
    CK(cudaSetDevice(i));
    for (int j = 0; j < NGPU; j++) {
      if (i == j) continue;
      int can = 0; CK(cudaDeviceCanAccessPeer(&can, i, j));
      if (can) {
        cudaError_t e = cudaDeviceEnablePeerAccess(j, 0);
        if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) CK(e);
      }
    }
  }

  constexpr size_t ACT_B = (size_t)MAX_M * H_U4 * sizeof(uint4);
  constexpr size_t SL_B = ACT_B / 4;
  for (int d = 0; d < NGPU; d++) {
    CK(cudaSetDevice(d));
    CK(cudaStreamCreate(&G[d].st));
    CK(cudaStreamCreate(&G[d].st_ce));
    CK(cudaMalloc(&G[d].x_local, ACT_B));
    CK(cudaMalloc(&G[d].y_local, ACT_B));
    CK(cudaMalloc(&G[d].y_remote, ACT_B));
    CK(cudaMemset(G[d].x_local, 0x3C, ACT_B));
    CK(cudaMemset(G[d].y_local, 0x3C, ACT_B));
    CK(cudaMemset(G[d].y_remote, 0x3C, ACT_B));
    for (int s = 0; s < 2; s++) {
      CK(cudaEventCreateWithFlags(&G[d].ev_disp[s], cudaEventDisableTiming));
      CK(cudaEventCreateWithFlags(&G[d].ev_comb[s], cudaEventDisableTiming));
      CK(cudaEventCreateWithFlags(&G[d].ev_rs[s], cudaEventDisableTiming));
      CK(cudaMalloc(&G[d].x_remote[s], ACT_B));
      CK(cudaMalloc(&G[d].y_final[s], ACT_B));
      CK(cudaMalloc(&G[d].rs_tx[s], SL_B));
      CK(cudaMalloc(&G[d].rs_rx[s], SL_B));
      CK(cudaMalloc(&G[d].lp_xb_disp[s], SL_B));
      CK(cudaMalloc(&G[d].lp_xb_comb[s], SL_B));
      CK(cudaMalloc(&G[d].lp_nv_disp[s], ACT_B));
      CK(cudaMalloc(&G[d].lp_nv_comb[s], ACT_B));
      CK(cudaMemset(G[d].lp_xb_disp[s], 0x7F, SL_B));
      CK(cudaMemset(G[d].lp_xb_comb[s], 0x7F, SL_B));
      CK(cudaMemset(G[d].lp_nv_disp[s], 0x7F, ACT_B));
      CK(cudaMemset(G[d].lp_nv_comb[s], 0x7F, ACT_B));
    }
  }

  printf("=== ZERO-FENCE ROW-SHARDED EP8 COLLECTIVE SHOOTOUT (Lamport-SM vs CE+Event) ===\n");
  printf("  Regime (M0, M1)          | Lamport Total(us) 40L(ms) | CE+Event Total(us) 40L(ms)\n");

  struct Reg { const char* name; int m0; int m1; };
  std::vector<Reg> regs = {
    {"Single B=1  M=(8,0)     ", 8, 0},
    {"Single B=4  M=(16,0)    ", 16, 0},
    {"Single B=8  M=(32,0)    ", 32, 0},
    {"Single B=16 M=(64,0)    ", 64, 0},
    {"Single PF   M=(512,0)   ", 512, 0},
    {"Single PF   M=(2048,0)  ", 2048, 0},
    {"Dual   B=2  M=(8,8)     ", 8, 8},
    {"Dual   B=8  M=(16,16)   ", 16, 16},
    {"Dual   B=16 M=(32,32)   ", 32, 32},
    {"Dual   B=32 M=(64,64)   ", 64, 64},
    {"Dual   B=64 M=(128,128) ", 128, 128},
    {"Dual   PF   M=(512,512) ", 512, 512},
    {"Dual   PF   M=(1024,1024)", 1024, 1024},
  };

  for (auto& reg : regs) {
    int iters = (std::max(reg.m0, reg.m1) <= 64) ? 250 : (std::max(reg.m0, reg.m1) <= 512 ? 100 : 50);

    // 1. Pure-Lamport (8-thread parallel, zero fences, zero host sync!)
    auto run_lp = [&](int n) {
      run_parallel_8([&](int r) {
        int b = r / 4, lane = r % 4, b0 = b * 4;
        int m_send_d = (b == 0) ? reg.m0 : reg.m1;
        int m_recv_d = (b == 0) ? reg.m1 : reg.m0;
        for (int it = 0; it < n; it++) {
          int sl = it & 1;
          if (m_send_d > 0) {
            k_lp_xboard_push_rows<<<m_send_d / 4, 256, 0, G[r].st>>>(
                G[r].x_local, G[r ^ 4].lp_xb_disp[sl], m_send_d, lane);
          }
          if (m_recv_d > 0) {
            k_lp_recv_and_nv2_bcast<<<m_recv_d / 4, 256, 0, G[r].st>>>(
                G[r].lp_xb_disp[sl],
                G[b0+0].lp_nv_disp[sl], G[b0+1].lp_nv_disp[sl],
                G[b0+2].lp_nv_disp[sl], G[b0+3].lp_nv_disp[sl], m_recv_d, lane);
            k_lp_drain_full<<<m_recv_d, 256, 0, G[r].st>>>(
                G[r].lp_nv_disp[sl], G[r].x_remote[sl], m_recv_d);
            // Combine push back
            k_lp_nv2_rs_xboard_push<<<m_recv_d / 4, 256, 0, G[r].st>>>(
                G[b0+0].y_remote, G[b0+1].y_remote, G[b0+2].y_remote, G[b0+3].y_remote,
                G[r ^ 4].lp_xb_comb[sl], m_recv_d, lane);
          }
          if (m_send_d > 0) {
            k_lp_comb_recv_add5_bcast<<<m_send_d / 4, 256, 0, G[r].st>>>(
                G[b0+0].y_local, G[b0+1].y_local, G[b0+2].y_local, G[b0+3].y_local,
                G[r].lp_xb_comb[sl],
                G[b0+0].lp_nv_comb[sl], G[b0+1].lp_nv_comb[sl],
                G[b0+2].lp_nv_comb[sl], G[b0+3].lp_nv_comb[sl], m_send_d, lane);
            k_lp_drain_full<<<m_send_d, 256, 0, G[r].st>>>(
                G[r].lp_nv_comb[sl], G[r].y_final[sl], m_send_d);
          }
        }
        CK(cudaStreamSynchronize(G[r].st));
      });
    };
    run_lp(20);
    auto t0 = std::chrono::steady_clock::now();
    run_lp(iters);
    double lp_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;

    // 2. CE + cudaEvent (single coordinated enqueue per step so events are ordered cleanly)
    auto run_ce = [&](int n) {
      for (int it = 0; it < n; it++) {
        int sl = it & 1;
        // Dispatch CE push (all 8 GPUs)
        for (int r = 0; r < NGPU; r++) {
          int b = r / 4, lane = r % 4;
          int ms = (b == 0) ? reg.m0 : reg.m1;
          if (ms > 0) {
            CK(cudaSetDevice(r));
            size_t roff = (size_t)lane * (ms / 4) * H_U4;
            size_t bytes = (size_t)(ms / 4) * H_U4 * sizeof(uint4);
            CK(cudaMemcpyPeerAsync(G[r ^ 4].x_remote[sl] + roff, r ^ 4,
                                   G[r].x_local + roff, r, bytes, G[r].st_ce));
            CK(cudaEventRecord(G[r].ev_disp[sl], G[r].st_ce));
          }
        }
        // Dispatch NV2 Gather + Combine RS
        for (int r = 0; r < NGPU; r++) {
          int b = r / 4, lane = r % 4, b0 = b * 4, opp0 = (1 - b) * 4;
          int mr = (b == 0) ? reg.m1 : reg.m0;
          if (mr > 0) {
            CK(cudaSetDevice(r));
            for (int k = 0; k < 4; k++) CK(cudaStreamWaitEvent(G[r].st, G[opp0 + k].ev_disp[sl], 0));
            k_nv2_gather_rows<<<mr, 256, 0, G[r].st>>>(
                G[b0+0].x_remote[sl], G[b0+1].x_remote[sl],
                G[b0+2].x_remote[sl], G[b0+3].x_remote[sl], G[r].x_remote[sl], mr, lane);
            k_nv2_rs_rows<<<mr / 4, 256, 0, G[r].st>>>(
                G[b0+0].y_remote, G[b0+1].y_remote, G[b0+2].y_remote, G[b0+3].y_remote,
                G[r].rs_tx[sl], mr, lane);
            CK(cudaEventRecord(G[r].ev_rs[sl], G[r].st));
            CK(cudaStreamWaitEvent(G[r].st_ce, G[r].ev_rs[sl], 0));
            size_t bytes = (size_t)(mr / 4) * H_U4 * sizeof(uint4);
            CK(cudaMemcpyPeerAsync(G[r ^ 4].rs_rx[sl], r ^ 4, G[r].rs_tx[sl], r, bytes, G[r].st_ce));
            CK(cudaEventRecord(G[r].ev_comb[sl], G[r].st_ce));
          }
        }
        // Final Add5 + AllGather
        for (int r = 0; r < NGPU; r++) {
          int b = r / 4, b0 = b * 4, opp0 = (1 - b) * 4;
          int ms = (b == 0) ? reg.m0 : reg.m1;
          if (ms > 0) {
            CK(cudaSetDevice(r));
            for (int k = 0; k < 4; k++) CK(cudaStreamWaitEvent(G[r].st, G[opp0 + k].ev_comb[sl], 0));
            k_nv2_final_add5_allgather<<<ms, 256, 0, G[r].st>>>(
                G[b0+0].y_local, G[b0+1].y_local, G[b0+2].y_local, G[b0+3].y_local,
                G[b0+0].rs_rx[sl], G[b0+1].rs_rx[sl], G[b0+2].rs_rx[sl], G[b0+3].rs_rx[sl],
                G[r].y_final[sl], ms);
          }
        }
      }
      for (int r = 0; r < NGPU; r++) { CK(cudaSetDevice(r)); CK(cudaStreamSynchronize(G[r].st)); }
    };
    run_ce(20);
    t0 = std::chrono::steady_clock::now();
    run_ce(iters);
    double ce_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;

    printf("  %-25s | %17.2f %7.2f | %18.2f %7.2f\n",
           reg.name, lp_us, lp_us * 40.0 / 1000.0, ce_us, ce_us * 40.0 / 1000.0);
  }
  return 0;
}
