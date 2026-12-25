// SPDX-License-Identifier: Apache-2.0
// bench_ep8_p2p.cu - Zero-spill Volta (sm_70) 8-GPU GPUDirect PCIe P2P + 2-Level Hierarchical
// Column-Sharded EP8 Collective Microbenchmark & 4x8+2x16 vs 8x8 Calibration Suite.
//
// Compile:
//   nvcc -O3 -std=c++17 --use_fast_math -gencode=arch=compute_70,code=sm_70 -Xptxas=-v \
//        bench_ep8_p2p.cu -o bench_ep8_p2p -lpthread

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
constexpr int SLICE_H = H_DIM / 4;   // 512 fp16 = 1024 B per token per paired lane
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

__device__ __forceinline__ uint32_t sanitize_h2(uint32_t v) {
  uint32_t lo = v & 0xFFFFu;
  uint32_t hi = v >> 16;
  if (lo == SENT16) lo = SANIT16;
  if (hi == SENT16) hi = SANIT16;
  return lo | (hi << 16);
}

__device__ __forceinline__ bool has_sent16(const uint4& v) {
  return ((v.x & 0xFFFFu) == SENT16) || ((v.x >> 16) == SENT16) ||
         ((v.y & 0xFFFFu) == SENT16) || ((v.y >> 16) == SENT16) ||
         ((v.z & 0xFFFFu) == SENT16) || ((v.z >> 16) == SENT16) ||
         ((v.w & 0xFFFFu) == SENT16) || ((v.w >> 16) == SENT16);
}

__device__ __forceinline__ void st_vol_u4(uint4* p, const uint4& v) {
  asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};"
               :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

__device__ __forceinline__ void st_wt_u4(uint4* p, const uint4& v) {
  asm volatile("st.global.wt.v4.u32 [%0], {%1,%2,%3,%4};"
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

// ============================================================================
// 1. Raw P2P Posted-Write Kernels (Lamport sentinel vs Fence+Epoch)
// ============================================================================
__global__ void __launch_bounds__(256)
k_p2p_push_lamport(const uint4* __restrict__ src, uint4* __restrict__ peer_dst, int n_u4) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;
  for (int i = tid; i < n_u4; i += stride) {
    uint4 v = src[i];
    v.x = sanitize_h2(v.x);
    v.y = sanitize_h2(v.y);
    v.z = sanitize_h2(v.z);
    v.w = sanitize_h2(v.w);
    st_vol_u4(peer_dst + i, v);
  }
}

__global__ void __launch_bounds__(256)
k_p2p_recv_lamport(uint4* __restrict__ local_mb, uint4* __restrict__ dst, int n_u4) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;
  const uint4 sent = make_uint4(SENT32, SENT32, SENT32, SENT32);
  for (int i = tid; i < n_u4; i += stride) {
    uint4 v = ld_vol_u4(local_mb + i);
    if (has_sent16(v)) {
      const unsigned long long t0 = gtime_ns();
      while (has_sent16(v)) {
        if (gtime_ns() - t0 > TRAP_NS) asm("trap;");
        v = ld_vol_u4(local_mb + i);
      }
    }
    dst[i] = v;
    st_vol_u4(local_mb + i, sent);
  }
}

__global__ void __launch_bounds__(256)
k_p2p_push_epoch(
    const uint4* __restrict__ src,
    uint4* __restrict__ peer_dst,
    uint64_t* __restrict__ peer_flags,
    int n_u4,
    uint64_t epoch) {
  const int cta = blockIdx.x;
  const int ncta = gridDim.x;
  const int chunk = (n_u4 + ncta - 1) / ncta;
  const int beg = cta * chunk;
  const int end = min(n_u4, beg + chunk);
  for (int i = beg + threadIdx.x; i < end; i += blockDim.x) {
    st_wt_u4(peer_dst + i, src[i]);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence_system();
    st_vol_u64(peer_flags + cta, epoch);
  }
}

__global__ void __launch_bounds__(256)
k_p2p_recv_epoch(
    const uint4* __restrict__ local_mb,
    const uint64_t* __restrict__ local_flags,
    uint4* __restrict__ dst,
    int n_u4,
    uint64_t epoch) {
  const int cta = blockIdx.x;
  const int ncta = gridDim.x;
  const int chunk = (n_u4 + ncta - 1) / ncta;
  const int beg = cta * chunk;
  const int end = min(n_u4, beg + chunk);
  if (threadIdx.x == 0) {
    const unsigned long long t0 = gtime_ns();
    while (ld_vol_u64(local_flags + cta) < epoch) {
      if (gtime_ns() - t0 > TRAP_NS) asm("trap;");
    }
  }
  __syncthreads();
  for (int i = beg + threadIdx.x; i < end; i += blockDim.x) {
    dst[i] = local_mb[i];
  }
}

// ============================================================================
// 2. Column-Sharded 2-Level Hierarchical EP8 Dispatch & Combine Kernels
// ============================================================================
__global__ void __launch_bounds__(256)
k_ep8_xboard_push_fp16(
    const __half* __restrict__ x_full,
    uint4* __restrict__ peer_slice,
    uint64_t* __restrict__ peer_flags,
    int lane,
    int M,
    uint64_t epoch) {
  const int cta = blockIdx.x;
  const int ncta = gridDim.x;
  const int col_u4_off = lane * 64;
  const uint4* src_u4 = reinterpret_cast<const uint4*>(x_full);
  for (int r = cta; r < M; r += ncta) {
    const uint4* row_in = src_u4 + (size_t)r * 256 + col_u4_off;
    uint4* row_out = peer_slice + (size_t)r * 64;
    if (threadIdx.x < 64) {
      st_wt_u4(row_out + threadIdx.x, row_in[threadIdx.x]);
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence_system();
    st_vol_u64(peer_flags + cta, epoch);
  }
}

__global__ void __launch_bounds__(256)
k_ep8_xboard_push_i8(
    const __half* __restrict__ x_full,
    uint4* __restrict__ peer_i8_slice,
    uint64_t* __restrict__ peer_flags,
    int lane,
    int M,
    uint64_t epoch) {
  __shared__ float sm[8];
  const int cta = blockIdx.x;
  const int ncta = gridDim.x;
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lid = tid & 31;
  const __half* base = x_full + lane * SLICE_H;

  for (int r = cta; r < M; r += ncta) {
    const __half* row = base + (size_t)r * H_DIM;
    const __half2 h2 = *reinterpret_cast<const __half2*>(row + tid * 2);
    const float2 f2 = __half22float2(h2);
    float amax = fmaxf(fabsf(f2.x), fabsf(f2.y));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    if (lid == 0) sm[wid] = amax;
    __syncthreads();
    if (tid < 8) {
      float v = sm[tid];
#pragma unroll
      for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffu, v, off));
      if (tid == 0) sm[0] = v;
    }
    __syncthreads();
    const float maxv = sm[0];
    const float scale = (maxv > 1e-8f) ? (maxv / 127.0f) : 1.0f;
    const float inv_scale = (maxv > 1e-8f) ? (127.0f / maxv) : 0.0f;
    int q0 = max(-127, min(127, __float2int_rn(f2.x * inv_scale)));
    int q1 = max(-127, min(127, __float2int_rn(f2.y * inv_scale)));
    uint32_t b2 = ((uint32_t)(q0 & 0xFF)) | (((uint32_t)(q1 & 0xFF)) << 8);
    uint32_t b4 = b2 | (__shfl_xor_sync(0xffffffffu, b2, 1) << 16);
    uint32_t w0 = __shfl_sync(0xffffffffu, b4, (lid & ~7) + 0);
    uint32_t w1 = __shfl_sync(0xffffffffu, b4, (lid & ~7) + 2);
    uint32_t w2 = __shfl_sync(0xffffffffu, b4, (lid & ~7) + 4);
    uint32_t w3 = __shfl_sync(0xffffffffu, b4, (lid & ~7) + 6);
    uint4* out_row = peer_i8_slice + (size_t)r * 33;
    if ((lid & 7) == 0) {
      st_wt_u4(out_row + (tid >> 3), make_uint4(w0, w1, w2, w3));
    }
    if (tid == 0) {
      uint32_t sbits = __float_as_uint(scale);
      st_wt_u4(out_row + 32, make_uint4(sbits, 0u, 0u, 0u));
    }
  }
  __syncthreads();
  if (tid == 0) {
    __threadfence_system();
    st_vol_u64(peer_flags + cta, epoch);
  }
}

__global__ void __launch_bounds__(256)
k_ep8_nv2_allgather_fp16(
    const uint4* __restrict__ local_slice,
    const uint64_t* __restrict__ xboard_flags,
    uint4* __restrict__ nv_dst0,
    uint4* __restrict__ nv_dst1,
    uint4* __restrict__ nv_dst2,
    uint4* __restrict__ nv_dst3,
    uint64_t* __restrict__ nv_flag0,
    uint64_t* __restrict__ nv_flag1,
    uint64_t* __restrict__ nv_flag2,
    uint64_t* __restrict__ nv_flag3,
    int lane,
    int M,
    uint64_t epoch) {
  const int cta = blockIdx.x;
  const int ncta = gridDim.x;
  if (threadIdx.x == 0) {
    const unsigned long long t0 = gtime_ns();
    while (ld_vol_u64(xboard_flags + cta) < epoch) {
      if (gtime_ns() - t0 > TRAP_NS) asm("trap;");
    }
  }
  __syncthreads();
  const int col_u4_off = lane * 64;
  for (int r = cta; r < M; r += ncta) {
    if (threadIdx.x < 64) {
      const uint4 v = local_slice[(size_t)r * 64 + threadIdx.x];
      const size_t doff = (size_t)r * 256 + col_u4_off + threadIdx.x;
      nv_dst0[doff] = v;
      nv_dst1[doff] = v;
      nv_dst2[doff] = v;
      nv_dst3[doff] = v;
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence_system();
    const int fidx = lane * ncta + cta;
    st_vol_u64(nv_flag0 + fidx, epoch);
    st_vol_u64(nv_flag1 + fidx, epoch);
    st_vol_u64(nv_flag2 + fidx, epoch);
    st_vol_u64(nv_flag3 + fidx, epoch);
  }
}

__global__ void __launch_bounds__(256)
k_ep8_nv2_allgather_i8(
    const uint4* __restrict__ local_i8_slice,
    const uint64_t* __restrict__ xboard_flags,
    uint4* __restrict__ nv_dst0,
    uint4* __restrict__ nv_dst1,
    uint4* __restrict__ nv_dst2,
    uint4* __restrict__ nv_dst3,
    uint64_t* __restrict__ nv_flag0,
    uint64_t* __restrict__ nv_flag1,
    uint64_t* __restrict__ nv_flag2,
    uint64_t* __restrict__ nv_flag3,
    int lane,
    int M,
    uint64_t epoch) {
  const int cta = blockIdx.x;
  const int ncta = gridDim.x;
  const int tid = threadIdx.x;
  if (tid == 0) {
    const unsigned long long t0 = gtime_ns();
    while (ld_vol_u64(xboard_flags + cta) < epoch) {
      if (gtime_ns() - t0 > TRAP_NS) asm("trap;");
    }
  }
  __syncthreads();
  const int col_u4_off = lane * 64;
  for (int r = cta; r < M; r += ncta) {
    const uint4* row = local_i8_slice + (size_t)r * 33;
    const float scale = __uint_as_float(row[32].x);
    if (tid < 64) {
      const uint4 q16 = row[tid >> 1];
      uint32_t qlo = (tid & 1) ? q16.z : q16.x;
      uint32_t qhi = (tid & 1) ? q16.w : q16.y;
      auto deq2 = [scale](int8_t a, int8_t b) -> uint32_t {
        __half2 h = __floats2half2_rn((float)a * scale, (float)b * scale);
        return *reinterpret_cast<uint32_t*>(&h);
      };
      uint4 out_v;
      out_v.x = deq2((int8_t)(qlo & 0xFF), (int8_t)((qlo >> 8) & 0xFF));
      out_v.y = deq2((int8_t)((qlo >> 16) & 0xFF), (int8_t)((qlo >> 24) & 0xFF));
      out_v.z = deq2((int8_t)(qhi & 0xFF), (int8_t)((qhi >> 8) & 0xFF));
      out_v.w = deq2((int8_t)((qhi >> 16) & 0xFF), (int8_t)((qhi >> 24) & 0xFF));
      const size_t doff = (size_t)r * 256 + col_u4_off + tid;
      nv_dst0[doff] = out_v;
      nv_dst1[doff] = out_v;
      nv_dst2[doff] = out_v;
      nv_dst3[doff] = out_v;
    }
  }
  __syncthreads();
  if (tid == 0) {
    __threadfence_system();
    const int fidx = lane * ncta + cta;
    st_vol_u64(nv_flag0 + fidx, epoch);
    st_vol_u64(nv_flag1 + fidx, epoch);
    st_vol_u64(nv_flag2 + fidx, epoch);
    st_vol_u64(nv_flag3 + fidx, epoch);
  }
}

__global__ void __launch_bounds__(256)
k_ep8_nv2_wait_all(const uint64_t* __restrict__ nv_flags, int n_flags, uint64_t epoch) {
  const int tid = threadIdx.x;
  if (tid < n_flags) {
    const unsigned long long t0 = gtime_ns();
    while (ld_vol_u64(nv_flags + tid) < epoch) {
      if (gtime_ns() - t0 > TRAP_NS) asm("trap;");
    }
  }
}

__global__ void __launch_bounds__(256)
k_ep8_nv2_rs_and_xboard_push(
    const uint4* __restrict__ nv_y0,
    const uint4* __restrict__ nv_y1,
    const uint4* __restrict__ nv_y2,
    const uint4* __restrict__ nv_y3,
    uint4* __restrict__ peer_comb_slice,
    uint64_t* __restrict__ peer_flags,
    int lane,
    int M,
    uint64_t epoch) {
  const int cta = blockIdx.x;
  const int ncta = gridDim.x;
  const int tid = threadIdx.x;
  const int col_u4_off = lane * 64;
  auto add_u4 = [](const uint4& a, const uint4& b, const uint4& c, const uint4& d) -> uint4 {
    auto sum2 = [](uint32_t x, uint32_t y, uint32_t z, uint32_t w) -> uint32_t {
      float2 fx = __half22float2(*reinterpret_cast<const __half2*>(&x));
      float2 fy = __half22float2(*reinterpret_cast<const __half2*>(&y));
      float2 fz = __half22float2(*reinterpret_cast<const __half2*>(&z));
      float2 fw = __half22float2(*reinterpret_cast<const __half2*>(&w));
      __half2 r = __floats2half2_rn(fx.x + fy.x + fz.x + fw.x, fx.y + fy.y + fz.y + fw.y);
      return *reinterpret_cast<uint32_t*>(&r);
    };
    return make_uint4(sum2(a.x, b.x, c.x, d.x), sum2(a.y, b.y, c.y, d.y),
                      sum2(a.z, b.z, c.z, d.z), sum2(a.w, b.w, c.w, d.w));
  };
  for (int r = cta; r < M; r += ncta) {
    if (tid < 64) {
      const size_t soff = (size_t)r * 256 + col_u4_off + tid;
      uint4 sum = add_u4(nv_y0[soff], nv_y1[soff], nv_y2[soff], nv_y3[soff]);
      st_wt_u4(peer_comb_slice + (size_t)r * 64 + tid, sum);
    }
  }
  __syncthreads();
  if (tid == 0) {
    __threadfence_system();
    st_vol_u64(peer_flags + cta, epoch);
  }
}

__global__ void __launch_bounds__(256)
k_ep8_final_reduce_allgather(
    const uint4* __restrict__ nv_yl0,
    const uint4* __restrict__ nv_yl1,
    const uint4* __restrict__ nv_yl2,
    const uint4* __restrict__ nv_yl3,
    const uint4* __restrict__ xboard_comb_slice,
    const uint64_t* __restrict__ xboard_flags,
    uint4* __restrict__ nv_out0,
    uint4* __restrict__ nv_out1,
    uint4* __restrict__ nv_out2,
    uint4* __restrict__ nv_out3,
    uint64_t* __restrict__ nv_flag0,
    uint64_t* __restrict__ nv_flag1,
    uint64_t* __restrict__ nv_flag2,
    uint64_t* __restrict__ nv_flag3,
    int lane,
    int M,
    uint64_t epoch) {
  const int cta = blockIdx.x;
  const int ncta = gridDim.x;
  const int tid = threadIdx.x;
  if (tid == 0) {
    const unsigned long long t0 = gtime_ns();
    while (ld_vol_u64(xboard_flags + cta) < epoch) {
      if (gtime_ns() - t0 > TRAP_NS) asm("trap;");
    }
  }
  __syncthreads();
  const int col_u4_off = lane * 64;
  auto add5 = [](const uint4& a, const uint4& b, const uint4& c, const uint4& d, const uint4& e) -> uint4 {
    auto sum2 = [](uint32_t x, uint32_t y, uint32_t z, uint32_t w, uint32_t u) -> uint32_t {
      float2 fx = __half22float2(*reinterpret_cast<const __half2*>(&x));
      float2 fy = __half22float2(*reinterpret_cast<const __half2*>(&y));
      float2 fz = __half22float2(*reinterpret_cast<const __half2*>(&z));
      float2 fw = __half22float2(*reinterpret_cast<const __half2*>(&w));
      float2 fu = __half22float2(*reinterpret_cast<const __half2*>(&u));
      __half2 r = __floats2half2_rn(fx.x + fy.x + fz.x + fw.x + fu.x,
                                    fx.y + fy.y + fz.y + fw.y + fu.y);
      return *reinterpret_cast<uint32_t*>(&r);
    };
    return make_uint4(sum2(a.x, b.x, c.x, d.x, e.x), sum2(a.y, b.y, c.y, d.y, e.y),
                      sum2(a.z, b.z, c.z, d.z, e.z), sum2(a.w, b.w, c.w, d.w, e.w));
  };
  for (int r = cta; r < M; r += ncta) {
    if (tid < 64) {
      const size_t soff = (size_t)r * 256 + col_u4_off + tid;
      uint4 sum = add5(nv_yl0[soff], nv_yl1[soff], nv_yl2[soff], nv_yl3[soff],
                       xboard_comb_slice[(size_t)r * 64 + tid]);
      nv_out0[soff] = sum;
      nv_out1[soff] = sum;
      nv_out2[soff] = sum;
      nv_out3[soff] = sum;
    }
  }
  __syncthreads();
  if (tid == 0) {
    __threadfence_system();
    const int fidx = lane * ncta + cta;
    st_vol_u64(nv_flag0 + fidx, epoch);
    st_vol_u64(nv_flag1 + fidx, epoch);
    st_vol_u64(nv_flag2 + fidx, epoch);
    st_vol_u64(nv_flag3 + fidx, epoch);
  }
}

// ============================================================================
// 3. Host-UVA Read Contention Kernel
// ============================================================================
__global__ void __launch_bounds__(256)
k_host_uva_read(const uint4* __restrict__ host_ptr, uint32_t* __restrict__ sink, int n_u4) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;
  uint32_t acc = 0;
  for (int i = tid; i < n_u4; i += stride) {
    uint4 v = __ldg(host_ptr + i);
    acc ^= (v.x ^ v.y ^ v.z ^ v.w);
  }
  if (tid == 0) sink[blockIdx.x] = acc;
}

// ============================================================================
// Host Orchestration (with 2-slot double-buffered mailboxes & 8-thread launch)
// ============================================================================
struct GpuCtx {
  int dev;
  cudaStream_t st;
  cudaStream_t st_aux;
  uint4* src;
  uint4* dst;
  uint4* mb_lamport[2];
  uint4* mb_epoch[2];
  uint64_t* flags_xb;    // 128 flags
  uint64_t* flags_nv;    // 512 flags
  __half* x_local;       // [MAX_M, 2048]
  __half* x_remote[2];   // [MAX_M, 2048] x 2 slots
  __half* y_local;       // [MAX_M, 2048]
  __half* y_remote;      // [MAX_M, 2048]
  __half* y_final[2];    // [MAX_M, 2048] x 2 slots
  uint4* comb_slice[2];  // [MAX_M, 64] x 2 slots
  uint4* disp_slice[2];  // [MAX_M, 64] x 2 slots
  uint32_t* uva_sink;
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

void sync_all() {
  for (int d = 0; d < NGPU; d++) {
    CK(cudaSetDevice(d));
    CK(cudaStreamSynchronize(G[d].st));
  }
}

int main() {
  int ndev = 0;
  CK(cudaGetDeviceCount(&ndev));
  if (ndev < NGPU) {
    fprintf(stderr, "Need %d GPUs, found %d\n", NGPU, ndev);
    return 1;
  }

  int p2p_ok = 0;
  for (int i = 0; i < NGPU; i++) {
    CK(cudaSetDevice(i));
    for (int j = 0; j < NGPU; j++) {
      if (i == j) continue;
      int can = 0;
      CK(cudaDeviceCanAccessPeer(&can, i, j));
      if (can) {
        cudaError_t e = cudaDeviceEnablePeerAccess(j, 0);
        if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) CK(e);
        p2p_ok++;
      }
    }
  }
  printf("PeerAccess enabled: %d / %d directed pairs\n", p2p_ok, NGPU * (NGPU - 1));

  constexpr size_t MAX_BYTES = 8ull * 1024 * 1024;
  constexpr size_t ACT_BYTES = (size_t)MAX_M * H_DIM * sizeof(__half);
  for (int d = 0; d < NGPU; d++) {
    CK(cudaSetDevice(d));
    G[d].dev = d;
    CK(cudaStreamCreate(&G[d].st));
    CK(cudaStreamCreate(&G[d].st_aux));
    CK(cudaMalloc(&G[d].src, MAX_BYTES));
    CK(cudaMalloc(&G[d].dst, MAX_BYTES));
    for (int s = 0; s < 2; s++) {
      CK(cudaMalloc(&G[d].mb_lamport[s], MAX_BYTES));
      CK(cudaMalloc(&G[d].mb_epoch[s], MAX_BYTES));
      CK(cudaMalloc(&G[d].x_remote[s], ACT_BYTES));
      CK(cudaMalloc(&G[d].y_final[s], ACT_BYTES));
      CK(cudaMalloc(&G[d].comb_slice[s], (size_t)MAX_M * 64 * sizeof(uint4)));
      CK(cudaMalloc(&G[d].disp_slice[s], (size_t)MAX_M * 64 * sizeof(uint4)));
    }
    CK(cudaMalloc(&G[d].flags_xb, 128 * sizeof(uint64_t)));
    CK(cudaMalloc(&G[d].flags_nv, 512 * sizeof(uint64_t)));
    CK(cudaMalloc(&G[d].x_local, ACT_BYTES));
    CK(cudaMalloc(&G[d].y_local, ACT_BYTES));
    CK(cudaMalloc(&G[d].y_remote, ACT_BYTES));
    CK(cudaMalloc(&G[d].uva_sink, 256 * sizeof(uint32_t)));

    CK(cudaMemset(G[d].src, 0x3C, MAX_BYTES));
    CK(cudaMemset(G[d].mb_lamport[0], 0x7F, MAX_BYTES));
    CK(cudaMemset(G[d].mb_lamport[1], 0x7F, MAX_BYTES));
    CK(cudaMemset(G[d].flags_xb, 0, 128 * sizeof(uint64_t)));
    CK(cudaMemset(G[d].flags_nv, 0, 512 * sizeof(uint64_t)));
    std::vector<__half> init_h(MAX_M * H_DIM);
    for (size_t i = 0; i < init_h.size(); i++) {
      float v = 0.05f * (float)((d + 1) * ((int)(i % 17) - 8));
      init_h[i] = __float2half(v);
    }
    CK(cudaMemcpy(G[d].x_local, init_h.data(), ACT_BYTES, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(G[d].y_local, init_h.data(), ACT_BYTES, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(G[d].y_remote, init_h.data(), ACT_BYTES, cudaMemcpyHostToDevice));
  }
  sync_all();

  // --------------------------------------------------------------------------
  // BENCH A1 & A2: Asymmetry & PLX8747/8764 Contention (Copy Engine)
  // --------------------------------------------------------------------------
  printf("\n=== BENCH A1: Single-Pair & Dual-Pair Asymmetry (4x8 Board0 vs 2x16 PLX8747/8764 Board1) ===\n");
  struct PairCfg { const char* name; std::vector<std::pair<int,int>> edges; };
  std::vector<PairCfg> cfgs = {
    {"Uni  0->4 (x8 -> PLX8747 x16)", {{0,4}}},
    {"Uni  4->0 (PLX8747 x16 -> x8)", {{4,0}}},
    {"Uni  2->6 (x8 -> PLX8764 x16)", {{2,6}}},
    {"Uni  6->2 (PLX8764 x16 -> x8)", {{6,2}}},
    {"Uni  0->1 (NVLink2 intra-B0) ", {{0,1}}},
    {"Uni  4->5 (NVLink2 intra-B1) ", {{4,5}}},
    {"Bi   0<->4 (1 pair PLX8747)  ", {{0,4},{4,0}}},
    {"Bi   2<->6 (1 pair PLX8764)  ", {{2,6},{6,2}}},
    {"Dual SAME-PLX8747 (0<->4,1<->5)", {{0,4},{4,0},{1,5},{5,1}}},
    {"Dual SAME-PLX8764 (2<->6,3<->7)", {{2,6},{6,2},{3,7},{7,3}}},
    {"Dual CROSS-PLX    (0<->4,2<->6)", {{0,4},{4,0},{2,6},{6,2}}},
    {"ALL 4 PAIRS Full-Duplex (EP8)  ", {{0,4},{4,0},{1,5},{5,1},{2,6},{6,2},{3,7},{7,3}}},
  };
  std::vector<size_t> sizes = {4096, 8192, 32768, 65536, 262144, 1048576, 4194304};
  printf("%-32s | %10s %10s %10s %10s %10s %10s %10s\n",
         "Config (CE cudaMemcpyPeerAsync)", "4KB(us)", "8KB(us)", "32KB(us)", "64KB(us)", "256KB(GBs)", "1MB(GBs)", "4MB(GBs)");
  for (auto& cfg : cfgs) {
    printf("%-32s |", cfg.name);
    for (size_t sz : sizes) {
      int iters = (sz <= 65536) ? 400 : (sz <= 1048576 ? 150 : 60);
      for (int w = 0; w < 20; w++) {
        for (auto [s, d] : cfg.edges) {
          CK(cudaSetDevice(s));
          CK(cudaMemcpyPeerAsync(G[d].dst, d, G[s].src, s, sz, G[s].st));
        }
      }
      sync_all();
      auto t0 = std::chrono::steady_clock::now();
      for (int it = 0; it < iters; it++) {
        for (auto [s, d] : cfg.edges) {
          CK(cudaSetDevice(s));
          CK(cudaMemcpyPeerAsync(G[d].dst, d, G[s].src, s, sz, G[s].st));
        }
      }
      sync_all();
      double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
      double agg_gbs = ((double)sz * cfg.edges.size()) / (us * 1e3);
      if (sz <= 65536) printf(" %10.2f", us);
      else printf(" %10.2f", agg_gbs);
    }
    printf("\n");
  }

  // --------------------------------------------------------------------------
  // BENCH A3: 4-Pair Full-Duplex Primitive Shootout (8 parallel worker threads!)
  // --------------------------------------------------------------------------
  printf("\n=== BENCH A3: 4-Pair Full-Duplex (0<->4, 1<->5, 2<->6, 3<->7) Primitive Shootout (8-thread) ===\n");
  printf("  Payload/lane |  CE_us  (agg GB/s) | SM_Epoch_us (agg GB/s) | SM_Lamport_us (agg GB/s)\n");
  uint64_t base_ep = 100;
  for (size_t sz : {1024ul, 2048ul, 4096ul, 8192ul, 16384ul, 32768ul, 65536ul, 131072ul, 262144ul, 524288ul, 1048576ul, 2097152ul}) {
    int n_u4 = (int)(sz / 16);
    int ncta = std::min(32, std::max(1, (n_u4 + 255) / 256));
    int iters = (sz <= 65536) ? 400 : (sz <= 524288 ? 150 : 60);

    // 1. Copy Engine
    run_parallel_8([&](int r) {
      for (int w = 0; w < 20; w++) CK(cudaMemcpyPeerAsync(G[r ^ 4].dst, r ^ 4, G[r].src, r, sz, G[r].st));
      CK(cudaStreamSynchronize(G[r].st));
    });
    auto t0 = std::chrono::steady_clock::now();
    run_parallel_8([&](int r) {
      for (int it = 0; it < iters; it++) CK(cudaMemcpyPeerAsync(G[r ^ 4].dst, r ^ 4, G[r].src, r, sz, G[r].st));
      CK(cudaStreamSynchronize(G[r].st));
    });
    double ce_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;

    // 2. SM Epoch Push + Recv (2-slot double-buffered, zero race!)
    uint64_t ep_start = base_ep;
    base_ep += (iters + 40);
    run_parallel_8([&](int r) {
      for (int w = 0; w < 20; w++) {
        uint64_t ep = ep_start + w;
        int sl = (int)(ep & 1);
        k_p2p_push_epoch<<<ncta, 256, 0, G[r].st>>>(G[r].src, G[r ^ 4].mb_epoch[sl], G[r ^ 4].flags_xb, n_u4, ep);
        k_p2p_recv_epoch<<<ncta, 256, 0, G[r].st>>>(G[r].mb_epoch[sl], G[r].flags_xb, G[r].dst, n_u4, ep);
      }
      CK(cudaStreamSynchronize(G[r].st));
    });
    t0 = std::chrono::steady_clock::now();
    run_parallel_8([&](int r) {
      for (int it = 0; it < iters; it++) {
        uint64_t ep = ep_start + 20 + it;
        int sl = (int)(ep & 1);
        k_p2p_push_epoch<<<ncta, 256, 0, G[r].st>>>(G[r].src, G[r ^ 4].mb_epoch[sl], G[r ^ 4].flags_xb, n_u4, ep);
        k_p2p_recv_epoch<<<ncta, 256, 0, G[r].st>>>(G[r].mb_epoch[sl], G[r].flags_xb, G[r].dst, n_u4, ep);
      }
      CK(cudaStreamSynchronize(G[r].st));
    });
    double ep_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;

    // 3. SM Lamport Sentinel Push + Recv (self-resetting 2-slot)
    run_parallel_8([&](int r) {
      for (int w = 0; w < 20; w++) {
        int sl = w & 1;
        k_p2p_push_lamport<<<ncta, 256, 0, G[r].st>>>(G[r].src, G[r ^ 4].mb_lamport[sl], n_u4);
        k_p2p_recv_lamport<<<ncta, 256, 0, G[r].st>>>(G[r].mb_lamport[sl], G[r].dst, n_u4);
      }
      CK(cudaStreamSynchronize(G[r].st));
    });
    t0 = std::chrono::steady_clock::now();
    run_parallel_8([&](int r) {
      for (int it = 0; it < iters; it++) {
        int sl = it & 1;
        k_p2p_push_lamport<<<ncta, 256, 0, G[r].st>>>(G[r].src, G[r ^ 4].mb_lamport[sl], n_u4);
        k_p2p_recv_lamport<<<ncta, 256, 0, G[r].st>>>(G[r].mb_lamport[sl], G[r].dst, n_u4);
      }
      CK(cudaStreamSynchronize(G[r].st));
    });
    double lp_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;

    double tot_b = (double)sz * NGPU;
    printf(" %8zu KB  | %7.2f (%5.2f GB/s) | %10.2f (%5.2f GB/s) | %12.2f (%5.2f GB/s)\n",
           sz / 1024, ce_us, tot_b / (ce_us * 1e3), ep_us, tot_b / (ep_us * 1e3), lp_us, tot_b / (lp_us * 1e3));
  }

  // --------------------------------------------------------------------------
  // BENCH A5: Full 2-Level Hierarchical Column-Sharded EP8 Collective (8 parallel threads!)
  // --------------------------------------------------------------------------
  printf("\n=== BENCH A5: Full 2-Level Hierarchical EP8 Collective (Dispatch X + Combine Y, 8-thread) ===\n");
  printf("  Regime (M0, M1)          | FP16 Disp(us) Comb(us) Total(us) 40L(ms) | INT8-Disp(us) Total(us) 40L(ms)\n");

  auto launch_rank_hier = [&](int r, int m0, int m1, bool use_i8_disp, uint64_t ep_disp, uint64_t ep_comb,
                              bool do_disp, bool do_comb) {
    int ncta0 = std::min(32, std::max(1, m0));
    int ncta1 = std::min(32, std::max(1, m1));
    int b = r / 4, lane = r % 4, b0 = b * 4;
    if (do_disp) {
      int sl = (int)(ep_disp & 1);
      int m_send = (b == 0) ? m0 : m1;
      int m_recv = (b == 0) ? m1 : m0;
      int ncta_s = (b == 0) ? ncta0 : ncta1;
      int ncta_r = (b == 0) ? ncta1 : ncta0;
      if (m_send > 0) {
        if (use_i8_disp) {
          k_ep8_xboard_push_i8<<<ncta_s, 256, 0, G[r].st>>>(
              G[r].x_local, G[r ^ 4].disp_slice[sl], G[r ^ 4].flags_xb, lane, m_send, ep_disp);
        } else {
          k_ep8_xboard_push_fp16<<<ncta_s, 256, 0, G[r].st>>>(
              G[r].x_local, G[r ^ 4].disp_slice[sl], G[r ^ 4].flags_xb, lane, m_send, ep_disp);
        }
      }
      if (m_recv > 0) {
        if (use_i8_disp) {
          k_ep8_nv2_allgather_i8<<<ncta_r, 256, 0, G[r].st>>>(
              G[r].disp_slice[sl], G[r].flags_xb,
              reinterpret_cast<uint4*>(G[b0+0].x_remote[sl]), reinterpret_cast<uint4*>(G[b0+1].x_remote[sl]),
              reinterpret_cast<uint4*>(G[b0+2].x_remote[sl]), reinterpret_cast<uint4*>(G[b0+3].x_remote[sl]),
              G[b0+0].flags_nv, G[b0+1].flags_nv, G[b0+2].flags_nv, G[b0+3].flags_nv,
              lane, m_recv, ep_disp);
        } else {
          k_ep8_nv2_allgather_fp16<<<ncta_r, 256, 0, G[r].st>>>(
              G[r].disp_slice[sl], G[r].flags_xb,
              reinterpret_cast<uint4*>(G[b0+0].x_remote[sl]), reinterpret_cast<uint4*>(G[b0+1].x_remote[sl]),
              reinterpret_cast<uint4*>(G[b0+2].x_remote[sl]), reinterpret_cast<uint4*>(G[b0+3].x_remote[sl]),
              G[b0+0].flags_nv, G[b0+1].flags_nv, G[b0+2].flags_nv, G[b0+3].flags_nv,
              lane, m_recv, ep_disp);
        }
        k_ep8_nv2_wait_all<<<1, 256, 0, G[r].st>>>(G[r].flags_nv, 4 * ncta_r, ep_disp);
      }
    }
    if (do_comb) {
      int sl = (int)(ep_comb & 1);
      int m_send = (b == 0) ? m1 : m0;
      int m_recv = (b == 0) ? m0 : m1;
      int ncta_s = (b == 0) ? ncta1 : ncta0;
      int ncta_r = (b == 0) ? ncta0 : ncta1;
      if (m_send > 0) {
        k_ep8_nv2_rs_and_xboard_push<<<ncta_s, 256, 0, G[r].st>>>(
            reinterpret_cast<uint4*>(G[b0+0].y_remote), reinterpret_cast<uint4*>(G[b0+1].y_remote),
            reinterpret_cast<uint4*>(G[b0+2].y_remote), reinterpret_cast<uint4*>(G[b0+3].y_remote),
            G[r ^ 4].comb_slice[sl], G[r ^ 4].flags_xb, lane, m_send, ep_comb);
      }
      if (m_recv > 0) {
        k_ep8_final_reduce_allgather<<<ncta_r, 256, 0, G[r].st>>>(
            reinterpret_cast<uint4*>(G[b0+0].y_local), reinterpret_cast<uint4*>(G[b0+1].y_local),
            reinterpret_cast<uint4*>(G[b0+2].y_local), reinterpret_cast<uint4*>(G[b0+3].y_local),
            G[r].comb_slice[sl], G[r].flags_xb,
            reinterpret_cast<uint4*>(G[b0+0].y_final[sl]), reinterpret_cast<uint4*>(G[b0+1].y_final[sl]),
            reinterpret_cast<uint4*>(G[b0+2].y_final[sl]), reinterpret_cast<uint4*>(G[b0+3].y_final[sl]),
            G[b0+0].flags_nv, G[b0+1].flags_nv, G[b0+2].flags_nv, G[b0+3].flags_nv,
            lane, m_recv, ep_comb);
        k_ep8_nv2_wait_all<<<1, 256, 0, G[r].st>>>(G[r].flags_nv, 4 * ncta_r, ep_comb);
      }
    }
  };

  // Parity check
  {
    uint64_t ep1 = ++base_ep, ep2 = ++base_ep;
    run_parallel_8([&](int r) {
      launch_rank_hier(r, 8, 8, false, ep1, ep2, true, true);
      CK(cudaStreamSynchronize(G[r].st));
    });
    std::vector<__half> got_x(8 * H_DIM), got_y(8 * H_DIM);
    CK(cudaSetDevice(4));
    CK(cudaMemcpy(got_x.data(), G[4].x_remote[ep1 & 1], 8 * H_DIM * 2, cudaMemcpyDeviceToHost));
    CK(cudaSetDevice(0));
    CK(cudaMemcpy(got_y.data(), G[0].y_final[ep2 & 1], 8 * H_DIM * 2, cudaMemcpyDeviceToHost));
    float max_x_err = 0.f, max_y_err = 0.f;
    for (size_t i = 0; i < got_x.size(); i++) {
      int lane = (i % H_DIM) / SLICE_H;
      float ref_v = 0.05f * (float)((lane + 1) * ((int)(i % 17) - 8));
      max_x_err = fmaxf(max_x_err, fabsf(__half2float(got_x[i]) - ref_v));
      float ref_y = 36.0f * 0.05f * (float)((int)(i % 17) - 8);
      max_y_err = fmaxf(max_y_err, fabsf(__half2float(got_y[i]) - ref_y));
    }
    uint64_t ep3 = ++base_ep;
    run_parallel_8([&](int r) {
      launch_rank_hier(r, 8, 8, true, ep3, 0, true, false);
      CK(cudaStreamSynchronize(G[r].st));
    });
    CK(cudaSetDevice(4));
    CK(cudaMemcpy(got_x.data(), G[4].x_remote[ep3 & 1], 8 * H_DIM * 2, cudaMemcpyDeviceToHost));
    double dot = 0, na = 0, nb = 0;
    for (size_t i = 0; i < got_x.size(); i++) {
      int lane = (i % H_DIM) / SLICE_H;
      float ref_v = 0.05f * (float)((lane + 1) * ((int)(i % 17) - 8));
      float gv = __half2float(got_x[i]);
      dot += (double)ref_v * gv; na += (double)ref_v * ref_v; nb += (double)gv * gv;
    }
    printf("  [PARITY CHECK M=(8,8)] FP16 disp max_err=%.6f, comb max_err=%.5f | INT8 disp cos=%.6f\n",
           max_x_err, max_y_err, dot / (sqrt(na) * sqrt(nb)));
  }

  struct Regime { const char* name; int m0; int m1; };
  std::vector<Regime> regimes = {
    {"Single B=1  M=(1,0)     ", 1, 0},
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

  for (auto& reg : regimes) {
    int iters = (std::max(reg.m0, reg.m1) <= 64) ? 300 : (std::max(reg.m0, reg.m1) <= 512 ? 120 : 50);
    auto bench_mode = [&](bool i8, bool do_d, bool do_c) -> double {
      uint64_t ep0 = base_ep;
      base_ep += (iters + 30) * 2;
      run_parallel_8([&](int r) {
        for (int w = 0; w < 20; w++) {
          launch_rank_hier(r, reg.m0, reg.m1, i8, ep0 + 2*w, ep0 + 2*w + 1, do_d, do_c);
        }
        CK(cudaStreamSynchronize(G[r].st));
      });
      auto t0 = std::chrono::steady_clock::now();
      run_parallel_8([&](int r) {
        for (int it = 0; it < iters; it++) {
          launch_rank_hier(r, reg.m0, reg.m1, i8, ep0 + 40 + 2*it, ep0 + 40 + 2*it + 1, do_d, do_c);
        }
        CK(cudaStreamSynchronize(G[r].st));
      });
      return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
    };
    double d_fp16 = bench_mode(false, true, false);
    double c_fp16 = bench_mode(false, false, true);
    double t_fp16 = bench_mode(false, true, true);
    double d_i8   = bench_mode(true,  true, false);
    double t_i8   = bench_mode(true,  true, true);
    printf("  %-25s | %9.2f %8.2f %9.2f %7.2f | %12.2f %9.2f %7.2f\n",
           reg.name, d_fp16, c_fp16, t_fp16, t_fp16 * 40.0 / 1000.0, d_i8, t_i8, t_i8 * 40.0 / 1000.0);
  }

  // --------------------------------------------------------------------------
  // BENCH A6: Host-DRAM UVA Read Contention (00:01.1 Root & 02:08.0 Station Audit)
  // --------------------------------------------------------------------------
  printf("\n=== BENCH A6: Host-DRAM UVA Contention (00:01.1 Root & 02:08.0 Station Audit) ===\n");
  constexpr size_t UVA_BYTES = 32ull * 1024 * 1024;
  void* host_slab = nullptr;
  CK(cudaHostAlloc(&host_slab, UVA_BYTES, cudaHostAllocMapped | cudaHostAllocPortable));
  memset(host_slab, 0x5A, UVA_BYTES);
  int uva_u4 = (int)(UVA_BYTES / 16);

  auto bench_uva = [&](const char* label, std::vector<int> uva_gpus, bool with_p2p) {
    int iters = 30;
    size_t p2p_sz = 1048576;
    auto run_once = [&]() {
      for (int d : uva_gpus) {
        CK(cudaSetDevice(d));
        k_host_uva_read<<<32, 256, 0, G[d].st>>>(reinterpret_cast<uint4*>(host_slab), G[d].uva_sink, uva_u4);
      }
      if (with_p2p) {
        for (int r = 0; r < NGPU; r++) {
          CK(cudaSetDevice(r));
          CK(cudaMemcpyPeerAsync(G[r ^ 4].dst, r ^ 4, G[r].src, r, p2p_sz, G[r].st_aux));
        }
      }
      for (int d = 0; d < NGPU; d++) { CK(cudaSetDevice(d)); CK(cudaDeviceSynchronize()); }
    };
    for (int w = 0; w < 5; w++) run_once();
    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < iters; it++) run_once();
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iters;
    double uva_gbs = ((double)UVA_BYTES * uva_gpus.size()) / (ms * 1e6);
    printf("  %-46s | %6.2f ms | Host-UVA agg = %6.2f GB/s (%5.2f GB/s/GPU)\n",
           label, ms, uva_gbs, uva_gbs / std::max(1, (int)uva_gpus.size()));
  };
  bench_uva("Board 0 only (GPUs 0-3, 4x8 direct)", {0,1,2,3}, false);
  bench_uva("Board 1 only (GPUs 4-7, 2x16 PLX)", {4,5,6,7}, false);
  bench_uva("All 8 GPUs simultaneous (shared 00:01.1)", {0,1,2,3,4,5,6,7}, false);
  bench_uva("Board 0 UVA + 4-pair P2P concurrent", {0,1,2,3}, true);
  bench_uva("Board 1 UVA + 4-pair P2P concurrent (02:08!)", {4,5,6,7}, true);

  CK(cudaFreeHost(host_slab));
  printf("\nSTEP 1 BENCHMARK COMPLETE.\n");
  return 0;
}
