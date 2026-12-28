// SPDX-License-Identifier: Apache-2.0
// q4s_ep4_prefill_common.cuh - Shared Volta (sm_70) EP=4 prefill MoE utility kernels & helpers.
//
// Shared by `q4s_ep4_prefill.cu` (NVFP4 QPN) and `q4s_ep4_gguf_prefill.cu` (GGUF Q8_0/Q6_K/VQ8/VQ6).
// Preserves exact PTX instructions, template instantiations, and __launch_bounds__.

#pragma once

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <utility>

#ifndef CUDA_CHECK
#define CUDA_CHECK(call)                                                                 \
  do {                                                                                   \
    cudaError_t _err = (call);                                                           \
    TORCH_CHECK(_err == cudaSuccess, "CUDA error: ", cudaGetErrorString(_err));          \
  } while (0)
#endif

#ifndef CUBLAS_CHECK
#define CUBLAS_CHECK(call)                                                               \
  do {                                                                                   \
    cublasStatus_t _st = (call);                                                         \
    TORCH_CHECK(_st == CUBLAS_STATUS_SUCCESS, "cuBLAS error code: ", (int)_st);          \
  } while (0)
#endif

namespace q4s_ep4_prefill_common {

constexpr int MAX_DEVS = 32;
constexpr int MAX_E_LOCAL = 128;
constexpr int MAX_TOPK = 32;

// ---------------------------------------------------------------------------
// Low-level Volta sm_70 HMMA.884 & shared device helpers
// ---------------------------------------------------------------------------

__device__ __forceinline__ void mma884(
    float* d, unsigned a0, unsigned a1, unsigned b0, unsigned b1) {
  asm("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

__device__ __forceinline__ unsigned hmul2u(unsigned a, unsigned b) {
  const __half2 ha = *reinterpret_cast<const __half2*>(&a);
  const __half2 hb = *reinterpret_cast<const __half2*>(&b);
  const __half2 r = __hmul2(ha, hb);
  return *reinterpret_cast<const unsigned*>(&r);
}

__device__ __forceinline__ uint2 ldg_u2_na(const void* p) {
  uint2 v;
  asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];"
               : "=r"(v.x), "=r"(v.y)
               : "l"(p));
  return v;
}

// Exact standard SwiGLU * route_weight in FP32 (sm_70-safe IEEE expf/__fdiv_rn, no softcap).
__device__ __forceinline__ float swiglu_weighted(float g, float u, float gamma) {
  const float sig = __fdiv_rn(1.0f, 1.0f + expf(-g));
  return ((g * sig) * u) * gamma;
}

// ---------------------------------------------------------------------------
// Zero-Sync Tile Builders (Single-BM, 2-Bucket, and Exact-Fit 3-Bucket)
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256, 4)
k_prepare_prefill_tiles_single(
    const int32_t* __restrict__ perm,
    const int32_t* __restrict__ gids,
    const int32_t* __restrict__ goff,
    int32_t* __restrict__ inv_perm,
    int4* __restrict__ tile_desc,
    int32_t* __restrict__ tile_count,
    int max_g,
    int BM) {
  const int n_local = goff[max_g];
  if (inv_perm != nullptr) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx < n_local) {
      inv_perm[perm[idx]] = idx;
    }
  }
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    // Longest-expert-first tile emission in 3 descending row-count bands
    // so full BM-row tiles launch upfront instead of becoming wave-tail stragglers.
    const int half_bm = BM >> 1;
    int nt = 0;
    // Pass 0: full tiles (rows == BM)
    for (int g = 0; g < max_g; ++g) {
      const int s0 = goff[g];
      const int m = goff[g + 1] - s0;
      if (m < BM) continue;
      const int e = gids[g];
      for (int r0 = 0; r0 + BM <= m; r0 += BM) {
        tile_desc[nt++] = make_int4(e, s0 + r0, BM, 0);
      }
    }
    // Pass 1: upper-half partial tiles (BM / 2 < rows < BM)
    for (int g = 0; g < max_g; ++g) {
      const int s0 = goff[g];
      const int m = goff[g + 1] - s0;
      if (m <= 0) continue;
      const int rem = m % BM;
      if (rem > half_bm) {
        tile_desc[nt++] = make_int4(gids[g], s0 + (m - rem), rem, 0);
      }
    }
    // Pass 2: small remainder tiles (0 < rows <= BM / 2)
    for (int g = 0; g < max_g; ++g) {
      const int s0 = goff[g];
      const int m = goff[g + 1] - s0;
      if (m <= 0) continue;
      const int rem = m % BM;
      if (rem > 0 && rem <= half_bm) {
        tile_desc[nt++] = make_int4(gids[g], s0 + (m - rem), rem, 0);
      }
    }
    tile_count[0] = nt;
  }
}

__global__ void __launch_bounds__(256, 4)
k_prepare_small_tiles_2b(
    const int32_t* __restrict__ perm,
    const int32_t* __restrict__ gids,
    const int32_t* __restrict__ goff,
    int32_t* __restrict__ inv_perm,
    int4* __restrict__ tiles_16,
    int4* __restrict__ tiles_8,
    int32_t* __restrict__ counts2,
    int max_g) {
  const int n_local = goff[max_g];
  if (inv_perm != nullptr) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx < n_local) {
      inv_perm[perm[idx]] = idx;
    }
  }
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    // Longest-expert-first emission inside both buckets:
    //   tiles_16: full 16-row tiles first, then 9..15-row partial tiles
    //   tiles_8 : 5..8-row tiles first, then 1..4-row small tiles
    int n16 = 0, n8 = 0;
    // Pass 0: full 16-row tiles (-> tiles_16) and upper-half 5..8-row tiles (-> tiles_8)
    for (int g = 0; g < max_g; ++g) {
      const int s0 = goff[g];
      const int m = goff[g + 1] - s0;
      if (m <= 0) continue;
      const int e = gids[g];
      const int full16 = m & ~15;
      for (int r0 = 0; r0 < full16; r0 += 16) {
        tiles_16[n16++] = make_int4(e, s0 + r0, 16, 0);
      }
      const int rem = m & 15;
      if (rem >= 5 && rem <= 8) {
        tiles_8[n8++] = make_int4(e, s0 + full16, rem, 0);
      }
    }
    // Pass 1: partial 9..15-row tiles (-> tiles_16) and small 1..4-row tiles (-> tiles_8)
    for (int g = 0; g < max_g; ++g) {
      const int s0 = goff[g];
      const int m = goff[g + 1] - s0;
      if (m <= 0) continue;
      const int e = gids[g];
      const int full16 = m & ~15;
      const int rem = m & 15;
      if (rem > 8) {
        tiles_16[n16++] = make_int4(e, s0 + full16, rem, 0);
      } else if (rem > 0 && rem <= 4) {
        tiles_8[n8++] = make_int4(e, s0 + full16, rem, 0);
      }
    }
    counts2[0] = n16;
    counts2[1] = n8;
  }
}

__global__ void __launch_bounds__(256, 4)
k_prepare_prefill_tiles_multi(
    const int32_t* __restrict__ perm,
    const int32_t* __restrict__ gids,
    const int32_t* __restrict__ goff,
    int32_t* __restrict__ inv_perm,
    int4* __restrict__ tiles_64,
    int4* __restrict__ tiles_32,
    int4* __restrict__ tiles_16,
    int32_t* __restrict__ counts3,
    int max_g) {
  const int n_local = goff[max_g];
  if (inv_perm != nullptr) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx < n_local) {
      inv_perm[perm[idx]] = idx;
    }
  }
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    // Longest-expert-first emission inside every bucket:
    //   tiles_64: full 64-row tiles first, then 33..63-row partial tiles
    //   tiles_32: full 32-row tiles first, then 17..31-row partial tiles
    //   tiles_16: 9..16-row tiles first, then 1..8-row small tiles
    int n64 = 0, n32 = 0, n16 = 0;
    // Pass 0: full 64-row (-> tiles_64), full 32-row (-> tiles_32), and 9..16-row (-> tiles_16)
    for (int g = 0; g < max_g; ++g) {
      const int s0 = goff[g];
      const int m = goff[g + 1] - s0;
      if (m <= 0) continue;
      const int e = gids[g];
      const int full64 = m & ~63;
      for (int r0 = 0; r0 < full64; r0 += 64) {
        tiles_64[n64++] = make_int4(e, s0 + r0, 64, 0);
      }
      const int rem = m & 63;
      if (rem == 32) {
        tiles_32[n32++] = make_int4(e, s0 + full64, 32, 0);
      } else if (rem >= 9 && rem <= 16) {
        tiles_16[n16++] = make_int4(e, s0 + full64, rem, 0);
      }
    }
    // Pass 1: partial 33..63-row (-> tiles_64), 17..31-row (-> tiles_32), and 1..8-row (-> tiles_16)
    for (int g = 0; g < max_g; ++g) {
      const int s0 = goff[g];
      const int m = goff[g + 1] - s0;
      if (m <= 0) continue;
      const int e = gids[g];
      const int full64 = m & ~63;
      const int rem = m & 63;
      if (rem > 32) {
        tiles_64[n64++] = make_int4(e, s0 + full64, rem, 0);
      } else if (rem > 16 && rem < 32) {
        tiles_32[n32++] = make_int4(e, s0 + full64, rem, 0);
      } else if (rem > 0 && rem <= 8) {
        tiles_16[n16++] = make_int4(e, s0 + full64, rem, 0);
      }
    }
    counts3[0] = n64;
    counts3[1] = n32;
    counts3[2] = n16;
  }
}

// ---------------------------------------------------------------------------
// Routing Fallback, Gather, Stacked SwiGLU, Atomic-Free Combine, Scatter
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256, 4)
k_route_ids_count(
    const int32_t* __restrict__ ids,
    int32_t* __restrict__ rank_buf,
    int32_t* __restrict__ counts,
    int S) {
  const int idx = blockIdx.x * 256 + threadIdx.x;
  if (idx >= S) return;
  const int el = ids[idx];
  rank_buf[idx] = (el >= 0) ? atomicAdd(&counts[el], 1) : -1;
}

__global__ void __launch_bounds__(64, 1)
k_route_ids_scan(
    int32_t* __restrict__ counts,
    int32_t* __restrict__ base,
    int32_t* __restrict__ gids,
    int32_t* __restrict__ goff,
    int E_local,
    int max_g) {
  if (threadIdx.x != 0) return;
  int n_active = 0;
  int off = 0;
  for (int e = 0; e < E_local; ++e) {
    const int c = counts[e];
    counts[e] = 0;
    base[e] = off;
    if (c > 0) {
      gids[n_active] = e;
      goff[n_active] = off;
      n_active++;
      off += c;
    }
  }
  for (int g = n_active; g < max_g; ++g) gids[g] = 0;
  for (int g = n_active; g <= max_g; ++g) goff[g] = off;
}

__global__ void __launch_bounds__(256, 4)
k_route_ids_scatter_perm(
    const int32_t* __restrict__ ids,
    const int32_t* __restrict__ rank_buf,
    const int32_t* __restrict__ base,
    int32_t* __restrict__ perm,
    int S) {
  const int idx = blockIdx.x * 256 + threadIdx.x;
  if (idx >= S) return;
  const int el = ids[idx];
  if (el >= 0) {
    perm[base[el] + rank_buf[idx]] = idx;
  }
}

__global__ void __launch_bounds__(256, 4)
k_gather_tokens(
    const uint4* __restrict__ x_u4,
    const int32_t* __restrict__ perm,
    int32_t* __restrict__ inv_perm,
    uint4* __restrict__ x_sorted_u4,
    int n_local,
    int topk,
    int H8) {
  const int row = blockIdx.x;
  if (row >= n_local) return;
  const int slot = perm[row];
  if (threadIdx.x == 0 && inv_perm != nullptr) {
    inv_perm[slot] = row;
  }
  const int tok = slot / topk;
  const uint4* src = x_u4 + static_cast<size_t>(tok) * static_cast<size_t>(H8);
  uint4* dst = x_sorted_u4 + static_cast<size_t>(row) * static_cast<size_t>(H8);
  for (int c = threadIdx.x; c < H8; c += blockDim.x) {
    dst[c] = __ldg(src + c);
  }
}

__global__ void __launch_bounds__(256, 4)
k_swiglu_stacked_sorted(
    const uint4* __restrict__ y13_u4,
    const float* __restrict__ weights,
    const int32_t* __restrict__ perm,
    uint4* __restrict__ inter_u4,
    int n_rows,
    int I8) {
  const int row = blockIdx.x;
  if (row >= n_rows) return;
  const float gamma = __ldg(weights + perm[row]);
  const uint4* gate_src = y13_u4 + static_cast<size_t>(row) * static_cast<size_t>(2 * I8);
  const uint4* up_src = gate_src + static_cast<size_t>(I8);
  uint4* dst = inter_u4 + static_cast<size_t>(row) * static_cast<size_t>(I8);

  auto eval_h2 = [&](unsigned g_u, unsigned u_u) -> unsigned {
    const float2 gf = __half22float2(*reinterpret_cast<const __half2*>(&g_u));
    const float2 uf = __half22float2(*reinterpret_cast<const __half2*>(&u_u));
    const __half2 r = __floats2half2_rn(
        swiglu_weighted(gf.x, uf.x, gamma),
        swiglu_weighted(gf.y, uf.y, gamma));
    return *reinterpret_cast<const unsigned*>(&r);
  };

  for (int c = threadIdx.x; c < I8; c += blockDim.x) {
    const uint4 gv = gate_src[c];
    const uint4 uv = up_src[c];
    uint4 o;
    o.x = eval_h2(gv.x, uv.x);
    o.y = eval_h2(gv.y, uv.y);
    o.z = eval_h2(gv.z, uv.z);
    o.w = eval_h2(gv.w, uv.w);
    dst[c] = o;
  }
}

// Atomic-free slot-order token combine.
// WITH_EPILOGUE=false: exact NVFP4 combine (+ optional shared_out).
// WITH_EPILOGUE=true:  adds optional deferred sigmoid(shared_gate_logits), out_scale (RS-IPC),
//                      and padded tail zeroing for tok in [T, padded_T).
template <bool WITH_EPILOGUE>
__global__ void __launch_bounds__(256, 4)
k_combine_from_sorted(
    const uint4* __restrict__ y2_u4,
    const int32_t* __restrict__ inv_perm,
    const uint4* __restrict__ shared_u4,
    const void* __restrict__ shared_gate_logits,
    int gate_is_f32,
    int T_shared,
    uint4* __restrict__ out_u4,
    int T,
    int padded_T,
    int topk,
    int H8,
    float out_scale) {
  __shared__ int sh_row[MAX_TOPK];
  const int tok = blockIdx.x;
  if constexpr (WITH_EPILOGUE) {
    if (tok >= padded_T) return;
    if (tok >= T) {
      const uint4 z = make_uint4(0u, 0u, 0u, 0u);
      for (int c = threadIdx.x; c < H8; c += blockDim.x) {
        out_u4[static_cast<size_t>(tok) * static_cast<size_t>(H8) + c] = z;
      }
      return;
    }
  } else {
    (void)shared_gate_logits;
    (void)gate_is_f32;
    (void)padded_T;
    (void)out_scale;
    if (tok >= T) return;
  }

  if (threadIdx.x < topk) {
    sh_row[threadIdx.x] = inv_perm[tok * topk + threadIdx.x];
  }
  __syncthreads();

  const bool has_sh_tok = (shared_u4 != nullptr && tok < T_shared);
  float sh_gate = 1.0f;
  if constexpr (WITH_EPILOGUE) {
    if (has_sh_tok && shared_gate_logits != nullptr) {
      const float gl = gate_is_f32
                           ? __ldg(reinterpret_cast<const float*>(shared_gate_logits) + tok)
                           : __half2float(__ldg(reinterpret_cast<const __half*>(shared_gate_logits) + tok));
      sh_gate = __fdiv_rn(1.0f, 1.0f + expf(-gl));
    }
  } else {
    (void)sh_gate;
  }

  for (int c = threadIdx.x; c < H8; c += blockDim.x) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (int k = 0; k < topk; ++k) {
      const int r = sh_row[k];
      if (r >= 0) {
        const uint4 v = __ldg(y2_u4 + static_cast<size_t>(r) * static_cast<size_t>(H8) + c);
        const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
        const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
        const float2 f45 = __half22float2(*reinterpret_cast<const __half2*>(&v.z));
        const float2 f67 = __half22float2(*reinterpret_cast<const __half2*>(&v.w));
        a0 += f01.x; a1 += f01.y;
        a2 += f23.x; a3 += f23.y;
        a4 += f45.x; a5 += f45.y;
        a6 += f67.x; a7 += f67.y;
      }
    }
    if (has_sh_tok) {
      const uint4 sv = __ldg(shared_u4 + static_cast<size_t>(tok) * static_cast<size_t>(H8) + c);
      const float2 s01 = __half22float2(*reinterpret_cast<const __half2*>(&sv.x));
      const float2 s23 = __half22float2(*reinterpret_cast<const __half2*>(&sv.y));
      const float2 s45 = __half22float2(*reinterpret_cast<const __half2*>(&sv.z));
      const float2 s67 = __half22float2(*reinterpret_cast<const __half2*>(&sv.w));
      if constexpr (WITH_EPILOGUE) {
        a0 = __fmaf_rn(s01.x, sh_gate, a0); a1 = __fmaf_rn(s01.y, sh_gate, a1);
        a2 = __fmaf_rn(s23.x, sh_gate, a2); a3 = __fmaf_rn(s23.y, sh_gate, a3);
        a4 = __fmaf_rn(s45.x, sh_gate, a4); a5 = __fmaf_rn(s45.y, sh_gate, a5);
        a6 = __fmaf_rn(s67.x, sh_gate, a6); a7 = __fmaf_rn(s67.y, sh_gate, a7);
      } else {
        a0 += s01.x; a1 += s01.y;
        a2 += s23.x; a3 += s23.y;
        a4 += s45.x; a5 += s45.y;
        a6 += s67.x; a7 += s67.y;
      }
    }
    if constexpr (WITH_EPILOGUE) {
      if (out_scale != 1.0f) {
        a0 *= out_scale; a1 *= out_scale; a2 *= out_scale; a3 *= out_scale;
        a4 *= out_scale; a5 *= out_scale; a6 *= out_scale; a7 *= out_scale;
      }
    }
    const __half2 h01 = __floats2half2_rn(a0, a1);
    const __half2 h23 = __floats2half2_rn(a2, a3);
    const __half2 h45 = __floats2half2_rn(a4, a5);
    const __half2 h67 = __floats2half2_rn(a6, a7);
    uint4 o;
    o.x = *reinterpret_cast<const unsigned*>(&h01);
    o.y = *reinterpret_cast<const unsigned*>(&h23);
    o.z = *reinterpret_cast<const unsigned*>(&h45);
    o.w = *reinterpret_cast<const unsigned*>(&h67);
    out_u4[static_cast<size_t>(tok) * static_cast<size_t>(H8) + c] = o;
  }
}

__global__ void __launch_bounds__(256, 4)
k_scatter_rows(
    const uint4* __restrict__ y2_u4,
    const int32_t* __restrict__ perm,
    uint4* __restrict__ down_u4,
    int n_local,
    int H8) {
  const int row = blockIdx.x;
  if (row >= n_local) return;
  const int dst_row = perm[row];
  const uint4* src = y2_u4 + static_cast<size_t>(row) * static_cast<size_t>(H8);
  uint4* dst = down_u4 + static_cast<size_t>(dst_row) * static_cast<size_t>(H8);
  for (int c = threadIdx.x; c < H8; c += blockDim.x) {
    dst[c] = src[c];
  }
}

// ---------------------------------------------------------------------------
// Shared Host Helpers (Device State, Thread Selection, cuBLAS TN GEMM, Route)
// ---------------------------------------------------------------------------

struct DevState {
  bool inited = false;
  int32_t* h_meta_pinned = nullptr;
};

inline DevState& get_dev_state(int dev) {
  static std::mutex g_dev_mu;
  static DevState g_dev_state[MAX_DEVS];
  TORCH_CHECK(dev >= 0 && dev < MAX_DEVS, "Device index out of range: ", dev);
  std::lock_guard<std::mutex> lk(g_dev_mu);
  DevState& st = g_dev_state[dev];
  if (!st.inited) {
    CUDA_CHECK(cudaMallocHost(&st.h_meta_pinned, (2 * MAX_E_LOCAL + 2) * sizeof(int32_t)));
    st.inited = true;
  }
  return st;
}

inline int pick_row_threads(int n_vecs) {
  if (n_vecs <= 256 && (n_vecs % 32 == 0) && n_vecs > 0) return n_vecs;
  return 256;
}

inline void cublas_tn_gemm_f16(
    cublasHandle_t handle,
    const __half* a_row_mk,
    const __half* b_row_nk,
    __half* c_row_mn,
    int M,
    int N,
    int K) {
  const float alpha = 1.0f;
  const float beta = 0.0f;
  CUBLAS_CHECK(cublasGemmEx(
      handle,
      CUBLAS_OP_T,
      CUBLAS_OP_N,
      N, M, K,
      &alpha,
      b_row_nk, CUDA_R_16F, K,
      a_row_mk, CUDA_R_16F, K,
      &beta,
      c_row_mn, CUDA_R_16F, N,
      CUBLAS_COMPUTE_32F,
      CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

inline void route_from_ids_impl(
    torch::Tensor ids,
    torch::Tensor perm,
    torch::Tensor gids,
    torch::Tensor goff,
    torch::Tensor scratch_counts,
    torch::Tensor scratch_base,
    torch::Tensor scratch_rank,
    int64_t E_local) {
  TORCH_CHECK(ids.is_cuda() && ids.is_contiguous() && ids.scalar_type() == torch::kInt32);
  const int S = static_cast<int>(ids.numel());
  if (S == 0) return;
  TORCH_CHECK(E_local > 0 && E_local <= MAX_E_LOCAL);
  const int max_g = std::min(S, static_cast<int>(E_local));

  const at::cuda::CUDAGuard guard(ids.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int blocks = (S + 255) / 256;
  k_route_ids_count<<<blocks, 256, 0, stream>>>(
      ids.data_ptr<int32_t>(), scratch_rank.data_ptr<int32_t>(),
      scratch_counts.data_ptr<int32_t>(), S);
  k_route_ids_scan<<<1, 64, 0, stream>>>(
      scratch_counts.data_ptr<int32_t>(), scratch_base.data_ptr<int32_t>(),
      gids.data_ptr<int32_t>(), goff.data_ptr<int32_t>(), static_cast<int>(E_local), max_g);
  k_route_ids_scatter_perm<<<blocks, 256, 0, stream>>>(
      ids.data_ptr<int32_t>(), scratch_rank.data_ptr<int32_t>(), scratch_base.data_ptr<int32_t>(),
      perm.data_ptr<int32_t>(), S);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace q4s_ep4_prefill_common
