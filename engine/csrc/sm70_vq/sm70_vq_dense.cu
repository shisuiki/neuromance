// SPDX-License-Identifier: Apache-2.0
// sm70_vq_dense.cu - Zero-spill Volta (sm_70) VoltaQ68 (VQ8 & VQ6) dense linear,
// embedding, dequant, and packing CUDA engine for NEUROMANCE.
//
// Volta-native 16-byte aligned split-plane formats (G in {32, 64}, default G = 64):
//
//   1. VQ8 (symmetric signed int8, 8.25 bpw @ G=64, 8.50 bpw @ G=32):
//        - q_i8   [N, K]        int8    contiguous (16B aligned for K % 16 == 0)
//        - d_f16  [N, K/G]      float16 contiguous
//        Exact dequant: w[n, k] = int8(q_i8[n, k]) * float16(d_f16[n, k / G])
//
//   2. VQ6 (asymmetric centered uint6, 6.50 bpw @ G=64, 7.00 bpw @ G=32):
//        - q4     [N, K/2]      uint8   contiguous (low nibble = even col, high nibble = odd col)
//        - q2     [N, K/4]      uint8   contiguous (2 bits/col, LSB-first: cols 4b+0..4b+3)
//        - dm_f16 [N, K/G, 2]   float16 contiguous (packed __half2 = {d, m}, 1 single 32-bit load)
//        Exact dequant for u6 in [0, 63]:
//          w[n, k] = (u6 - 32) * float16(d[n, k / G]) + float16(m[n, k / G])
//        Centered midpoint m keeps |m| small for full FP16 mantissa precision and makes
//        symmetric groups exact with m = 0, while unpacking in 2 FP16x2 instructions
//        (HSUB2 1056.0h + HFMA2 d, m) with zero branch and zero register spills.
//
// Three performance regimes (FP16 input/output, FP32 accumulation, 0 register spills,
// 0 host sync, 100% CUDA-graph safe, all static <= 24 KB SMEM):
//   - Regime A (Decode / Small-Batch GEMV, M = 1..8):
//       * gemv_k128    : K < 512 && K % 128 == 0 (8 lanes/row, 4 rows/warp)
//       * gemv_coop_k  : N <= 512, K >= 512 && K % 64 == 0 (4 warps/CTA coop split-K)
//       * gemv_wide    : N > 512, K >= 512 && K % 64 == 0 (RN=1/2/4 rows/warp, handles K % 512 != 0
//                        like Muse-Glimmer TP4 down_proj K=4992 at full speed via predicated tail!)
//       * gemv_generic : arbitrary K % G == 0 & arbitrary M fallback
//   - Regime B (Medium Batch / Spec-Verify Direct 1-Pass Volta HMMA.884 GEMM):
//       * hmma_splitk        : BM in {8,16,32} x BN=32 x BK=32, WK=4 (0 __syncthreads in K-loop)
//       * hmma_wn2_wk2       : BM in {8,16,32} x BN=64 x BK=32, WN=2, WK=2 (2x A-reuse)
//       * hmma_2d            : 64x64x32 (4 warps) and 64x128x32 (8 warps) double-buffered 2D HMMA
//       * hmma_2d_64x128_cb2 : 64x128x32 (4 warps, 2x A-reuse & 4x B-reuse in registers)
//   - Regime C (Prefill Dequant + cuBLAS):
//       * dequant_to_fp16    : 900+ GB/s coalesced split-plane -> FP16 into reusable scratch
//   - Embedding & Packing:
//       * vq8_embedding / vq6_embedding : coalesced row lookup straight to FP16
//       * pack_u6_to_vq6                : fast GPU packer [N, K] u8 (0..63) -> (q4, q2)

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>

namespace {

// ===========================================================================
// Low-level Volta (sm_70) Primitives
// ===========================================================================
__device__ __forceinline__ void mma884(
    float* d, unsigned a0, unsigned a1, unsigned b0, unsigned b1) {
  asm("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
        "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint4 ldg16na(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

__device__ __forceinline__ uint2 ldg8na(const void* p) {
  uint2 v;
  asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];"
               : "=r"(v.x), "=r"(v.y)
               : "l"(p));
  return v;
}

__device__ __forceinline__ uint32_t ldg4na(const void* p) {
  uint32_t v;
  asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];"
               : "=r"(v)
               : "l"(p));
  return v;
}

__device__ __forceinline__ uint4 ldg16nc(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

__device__ __forceinline__ uint2 ldg8nc(const void* p) {
  uint2 v;
  asm volatile("ld.global.nc.v2.u32 {%0,%1}, [%2];"
               : "=r"(v.x), "=r"(v.y)
               : "l"(p));
  return v;
}

__device__ __forceinline__ void bar_sync_n(int id, int n) {
  asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory");
}

__device__ __forceinline__ float4 load_h4_as_f4(const __half* p) {
  const uint2 v = ldg8nc(p);
  const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
  const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
  return make_float4(f0.x, f0.y, f1.x, f1.y);
}

__device__ __forceinline__ float dot4(const float4& a, const float4& b, float acc) {
  acc = fmaf(a.x, b.x, acc);
  acc = fmaf(a.y, b.y, acc);
  acc = fmaf(a.z, b.z, acc);
  acc = fmaf(a.w, b.w, acc);
  return acc;
}

__device__ __forceinline__ float sum4(const float4& a) {
  return (a.x + a.y) + (a.z + a.w);
}

__device__ __forceinline__ uint32_t q_word(const uint4& q, int s) {
  return (s == 0) ? q.x : (s == 1) ? q.y : (s == 2) ? q.z : q.w;
}

// ===========================================================================
// Bit-Exact Unpackers: VQ8 (signed int8) & VQ6 (asymmetric centered uint6)
// ===========================================================================

// Exact bit-level signed int8x4 -> float4 via IEEE-754 FP32 magic bias 2^23 + 128 = 8388736.0f.
__device__ __forceinline__ float4 unpack_i8x4_to_f4(uint32_t u) {
  const uint32_t x = u ^ 0x80808080u;
  constexpr float kBias = 8388736.0f;
  const uint32_t f0 = __byte_perm(x, 0x4B000000u, 0x7650u);
  const uint32_t f1 = __byte_perm(x, 0x4B000000u, 0x7651u);
  const uint32_t f2 = __byte_perm(x, 0x4B000000u, 0x7652u);
  const uint32_t f3 = __byte_perm(x, 0x4B000000u, 0x7653u);
  return make_float4(
      __uint_as_float(f0) - kBias,
      __uint_as_float(f1) - kBias,
      __uint_as_float(f2) - kBias,
      __uint_as_float(f3) - kBias);
}

// Exact bit-level signed int8x8 -> 4 x __half2 (scaled by d2) via FP16 magic bias 1152.0h.
__device__ __forceinline__ uint4 unpack_i8x8_to_h8(uint32_t u0, uint32_t u1, __half2 d2) {
  const uint32_t bias_u = 0x64806480u;  // {1152.0h, 1152.0h}
  const __half2 bias = *reinterpret_cast<const __half2*>(&bias_u);

  const uint32_t x0 = u0 ^ 0x80808080u;
  const uint32_t x1 = u1 ^ 0x80808080u;

  const uint32_t a0 = __byte_perm(x0, 0x00006464u, 0x5140u);
  const uint32_t a1 = __byte_perm(x0, 0x00006464u, 0x5342u);
  const uint32_t a2 = __byte_perm(x1, 0x00006464u, 0x5140u);
  const uint32_t a3 = __byte_perm(x1, 0x00006464u, 0x5342u);

  const __half2 h0 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&a0), bias), d2);
  const __half2 h1 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&a1), bias), d2);
  const __half2 h2 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&a2), bias), d2);
  const __half2 h3 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&a3), bias), d2);

  uint4 out;
  out.x = *reinterpret_cast<const uint32_t*>(&h0);
  out.y = *reinterpret_cast<const uint32_t*>(&h1);
  out.z = *reinterpret_cast<const uint32_t*>(&h2);
  out.w = *reinterpret_cast<const uint32_t*>(&h3);
  return out;
}

// Exact bit-level VQ6 4 weights (2 q4 bytes + 1 q2 byte) -> float4 of (u6 - 32) in [-32, +31].
__device__ __forceinline__ float4 unpack_vq6x4_to_f4(uint32_t ql2, uint32_t qh1) {
  constexpr float kBias = 8388640.0f;  // 2^23 + 32
  const uint32_t u0 = (ql2 & 0x0Fu) | ((qh1 & 0x03u) << 4);
  const uint32_t u1 = ((ql2 >> 4) & 0x0Fu) | ((qh1 & 0x0Cu) << 2);
  const uint32_t u2 = ((ql2 >> 8) & 0x0Fu) | (qh1 & 0x30u);
  const uint32_t u3 = ((ql2 >> 12) & 0x0Fu) | ((qh1 & 0xC0u) >> 2);
  return make_float4(
      __uint_as_float(0x4B000000u | u0) - kBias,
      __uint_as_float(0x4B000000u | u1) - kBias,
      __uint_as_float(0x4B000000u | u2) - kBias,
      __uint_as_float(0x4B000000u | u3) - kBias);
}

// Exact bit-level VQ6 8 weights (4 q4 bytes + 2 q2 bytes) -> 4 x __half2: (u6 - 32) * d + m.
__device__ __forceinline__ uint4 unpack_vq6x8_to_h8(
    uint32_t ql4, uint32_t qh2, __half2 d2, __half2 m2) {
  const uint32_t bias_u = 0x64206420u;  // {1056.0h, 1056.0h} = 1024 + 32
  const __half2 bias = *reinterpret_cast<const __half2*>(&bias_u);

  const uint32_t ql_b0 = ql4 & 0xFFu;
  const uint32_t ql_b1 = (ql4 >> 8) & 0xFFu;
  const uint32_t ql_b2 = (ql4 >> 16) & 0xFFu;
  const uint32_t ql_b3 = (ql4 >> 24) & 0xFFu;
  const uint32_t qh_b0 = qh2 & 0xFFu;
  const uint32_t qh_b1 = (qh2 >> 8) & 0xFFu;

  const uint32_t p01 = 0x64006400u | (ql_b0 & 0x0Fu) | ((ql_b0 & 0xF0u) << 12) |
                       ((qh_b0 & 0x03u) << 4) | ((qh_b0 & 0x0Cu) << 18);
  const uint32_t p23 = 0x64006400u | (ql_b1 & 0x0Fu) | ((ql_b1 & 0xF0u) << 12) |
                       (qh_b0 & 0x30u) | ((qh_b0 & 0xC0u) << 14);
  const uint32_t p45 = 0x64006400u | (ql_b2 & 0x0Fu) | ((ql_b2 & 0xF0u) << 12) |
                       ((qh_b1 & 0x03u) << 4) | ((qh_b1 & 0x0Cu) << 18);
  const uint32_t p67 = 0x64006400u | (ql_b3 & 0x0Fu) | ((ql_b3 & 0xF0u) << 12) |
                       (qh_b1 & 0x30u) | ((qh_b1 & 0xC0u) << 14);

  const __half2 h0 = __hfma2(__hsub2(*reinterpret_cast<const __half2*>(&p01), bias), d2, m2);
  const __half2 h1 = __hfma2(__hsub2(*reinterpret_cast<const __half2*>(&p23), bias), d2, m2);
  const __half2 h2 = __hfma2(__hsub2(*reinterpret_cast<const __half2*>(&p45), bias), d2, m2);
  const __half2 h3 = __hfma2(__hsub2(*reinterpret_cast<const __half2*>(&p67), bias), d2, m2);

  uint4 out;
  out.x = *reinterpret_cast<const uint32_t*>(&h0);
  out.y = *reinterpret_cast<const uint32_t*>(&h1);
  out.z = *reinterpret_cast<const uint32_t*>(&h2);
  out.w = *reinterpret_cast<const uint32_t*>(&h3);
  return out;
}

__device__ __forceinline__ uint32_t vq6_ql2_slice(const uint2& q4, int s) {
  const uint32_t w = (s < 2) ? q4.x : q4.y;
  return ((s & 1) == 0) ? (w & 0xFFFFu) : (w >> 16);
}

__device__ __forceinline__ uint32_t vq6_qh1_slice(uint32_t q2, int s) {
  return (q2 >> (s << 3)) & 0xFFu;
}

// ===========================================================================
// 1. Packing & Coalesced Dequantization Kernels
// ===========================================================================
// Pack u6 [N, K] uint8 (values in 0..63) -> q4 [N, K/2] uint8, q2 [N, K/4] uint8.
// Each thread packs 4 consecutive columns (1 byte of q2, 2 bytes of q4).
__global__ void __launch_bounds__(256, 4)
k_pack_u6_to_vq6(
    const uint8_t* __restrict__ u6,
    uint8_t* __restrict__ q4,
    uint8_t* __restrict__ q2,
    int64_t total_quads) {
  const int64_t stride = (int64_t)gridDim.x * blockDim.x;
  for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
       idx < total_quads;
       idx += stride) {
    const uint32_t v = reinterpret_cast<const uint32_t*>(u6)[idx];
    const uint32_t c0 = v & 0x3Fu;
    const uint32_t c1 = (v >> 8) & 0x3Fu;
    const uint32_t c2 = (v >> 16) & 0x3Fu;
    const uint32_t c3 = (v >> 24) & 0x3Fu;
    const uint16_t b4 = static_cast<uint16_t>(
        (c0 & 0x0Fu) | ((c1 & 0x0Fu) << 4) |
        ((c2 & 0x0Fu) << 8) | ((c3 & 0x0Fu) << 12));
    const uint8_t b2 = static_cast<uint8_t>(
        ((c0 >> 4) & 0x03u) |
        (((c1 >> 4) & 0x03u) << 2) |
        (((c2 >> 4) & 0x03u) << 4) |
        (((c3 >> 4) & 0x03u) << 6));
    reinterpret_cast<uint16_t*>(q4)[idx] = b4;
    q2[idx] = b2;
  }
}

template <int G_SHIFT>
__global__ void __launch_bounds__(256, 4)
k_vq8_dequant_to_fp16(
    const int8_t* __restrict__ q_i8,
    const __half* __restrict__ d_f16,
    __half* __restrict__ out_fp16,
    int64_t total_chunks8) {
  const int64_t stride = (int64_t)gridDim.x * blockDim.x;
  for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
       idx < total_chunks8;
       idx += stride) {
    const uint2 q8 = ldg8na(q_i8 + idx * 8);
    const __half d = __ldg(d_f16 + (idx >> (G_SHIFT - 3)));
    const uint4 h8 = unpack_i8x8_to_h8(q8.x, q8.y, __half2half2(d));
    reinterpret_cast<uint4*>(out_fp16)[idx] = h8;
  }
}

template <int G_SHIFT>
__global__ void __launch_bounds__(256, 4)
k_vq6_dequant_to_fp16(
    const uint8_t* __restrict__ q4,
    const uint8_t* __restrict__ q2,
    const __half2* __restrict__ dm_f16,
    __half* __restrict__ out_fp16,
    int64_t total_chunks8) {
  const int64_t stride = (int64_t)gridDim.x * blockDim.x;
  for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
       idx < total_chunks8;
       idx += stride) {
    const uint32_t ql4 = ldg4na(q4 + idx * 4);
    const uint32_t qh2 = static_cast<uint32_t>(
        __ldg(reinterpret_cast<const uint16_t*>(q2) + idx));
    const __half2 dm = __ldg(dm_f16 + (idx >> (G_SHIFT - 3)));
    const uint4 h8 = unpack_vq6x8_to_h8(ql4, qh2, __low2half2(dm), __high2half2(dm));
    reinterpret_cast<uint4*>(out_fp16)[idx] = h8;
  }
}

// Coalesced Embedding Lookup Kernels (1 warp per token row, 8 weights/lane/step -> FP16)
template <int G_SHIFT>
__global__ void __launch_bounds__(128, 4)
k_vq8_embedding(
    const int64_t* __restrict__ indices,
    const int8_t* __restrict__ q_i8,
    const __half* __restrict__ d_f16,
    __half* __restrict__ out_fp16,
    int64_t num_tokens,
    int64_t vocab_size,
    int64_t H) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t tok = (int64_t)blockIdx.x * 4 + warp;
  if (tok >= num_tokens) return;

  const int64_t row = indices[tok];
  const int64_t NG = H >> G_SHIFT;
  const int64_t chunks8 = H >> 3;
  uint4* dst = reinterpret_cast<uint4*>(out_fp16 + tok * H);

  if (row < 0 || row >= vocab_size) {
    const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
    for (int64_t c = lane; c < chunks8; c += 32) dst[c] = zero;
    return;
  }

  const int8_t* q_row = q_i8 + row * H;
  const __half* d_row = d_f16 + row * NG;
  for (int64_t c = lane; c < chunks8; c += 32) {
    const uint2 q8 = ldg8na(q_row + c * 8);
    const __half d = __ldg(d_row + (c >> (G_SHIFT - 3)));
    dst[c] = unpack_i8x8_to_h8(q8.x, q8.y, __half2half2(d));
  }
}

template <int G_SHIFT>
__global__ void __launch_bounds__(128, 4)
k_vq6_embedding(
    const int64_t* __restrict__ indices,
    const uint8_t* __restrict__ q4,
    const uint8_t* __restrict__ q2,
    const __half2* __restrict__ dm_f16,
    __half* __restrict__ out_fp16,
    int64_t num_tokens,
    int64_t vocab_size,
    int64_t H) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t tok = (int64_t)blockIdx.x * 4 + warp;
  if (tok >= num_tokens) return;

  const int64_t row = indices[tok];
  const int64_t NG = H >> G_SHIFT;
  const int64_t chunks8 = H >> 3;
  uint4* dst = reinterpret_cast<uint4*>(out_fp16 + tok * H);

  if (row < 0 || row >= vocab_size) {
    const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
    for (int64_t c = lane; c < chunks8; c += 32) dst[c] = zero;
    return;
  }

  const uint8_t* q4_row = q4 + row * (H >> 1);
  const uint16_t* q2_row = reinterpret_cast<const uint16_t*>(q2 + row * (H >> 2));
  const __half2* dm_row = dm_f16 + row * NG;
  for (int64_t c = lane; c < chunks8; c += 32) {
    const uint32_t ql4 = ldg4na(q4_row + c * 4);
    const uint32_t qh2 = static_cast<uint32_t>(__ldg(q2_row + c));
    const __half2 dm = __ldg(dm_row + (c >> (G_SHIFT - 3)));
    dst[c] = unpack_vq6x8_to_h8(ql4, qh2, __low2half2(dm), __high2half2(dm));
  }
}

// ===========================================================================
// 2. Regime A: VQ8 Decode / Small-Batch GEMV (M = 1..8, G in {32, 64})
// ===========================================================================
template <int G_SHIFT, int M_FIXED, int RN, int MIN_BLOCKS>
__global__ void __launch_bounds__(128, MIN_BLOCKS)
k_vq8_gemv_wide(
    const __half* __restrict__ X,
    const int8_t* __restrict__ Q,
    const __half* __restrict__ D,
    __half* __restrict__ Y,
    int N,
    int K) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row0 = ((int)blockIdx.x * 4 + warp) * RN;
  if (row0 >= N) return;

  const int NG = K >> G_SHIFT;
  const int lane_grp = lane >> (G_SHIFT - 4);
  const int lane_off = lane << 4;
  const int K_main = K & ~511;

  float acc[RN][M_FIXED];
#pragma unroll
  for (int r = 0; r < RN; r++) {
#pragma unroll
    for (int m = 0; m < M_FIXED; m++) acc[r][m] = 0.f;
  }

  auto step_512 = [&](int k) {
    const int gk = (k >> G_SHIFT) + lane_grp;
    uint4 qv[RN];
    float dv[RN];
#pragma unroll
    for (int r = 0; r < RN; r++) {
      const int row = min(row0 + r, N - 1);
      qv[r] = ldg16na(Q + (size_t)row * K + k + lane_off);
      dv[r] = __half2float(__ldg(D + (size_t)row * NG + gk));
    }

    if constexpr (M_FIXED <= 2) {
      float4 xf[M_FIXED][4];
#pragma unroll
      for (int m = 0; m < M_FIXED; m++) {
        const __half* xp = X + (size_t)m * K + k + lane_off;
#pragma unroll
        for (int s = 0; s < 4; s++) {
          xf[m][s] = load_h4_as_f4(xp + s * 4);
        }
      }
#pragma unroll
      for (int r = 0; r < RN; r++) {
        float blk[M_FIXED];
#pragma unroll
        for (int m = 0; m < M_FIXED; m++) blk[m] = 0.f;
#pragma unroll
        for (int s = 0; s < 4; s++) {
          const float4 qf = unpack_i8x4_to_f4(q_word(qv[r], s));
#pragma unroll
          for (int m = 0; m < M_FIXED; m++) {
            blk[m] = dot4(xf[m][s], qf, blk[m]);
          }
        }
#pragma unroll
        for (int m = 0; m < M_FIXED; m++) {
          acc[r][m] = fmaf(blk[m], dv[r], acc[r][m]);
        }
      }
    } else {
#pragma unroll
      for (int s = 0; s < 4; s++) {
        float4 xf[M_FIXED];
#pragma unroll
        for (int m = 0; m < M_FIXED; m++) {
          xf[m] = load_h4_as_f4(X + (size_t)m * K + k + lane_off + s * 4);
        }
#pragma unroll
        for (int r = 0; r < RN; r++) {
          const float4 qf0 = unpack_i8x4_to_f4(q_word(qv[r], s));
          const float sc = dv[r];
          const float4 qf = make_float4(qf0.x * sc, qf0.y * sc, qf0.z * sc, qf0.w * sc);
#pragma unroll
          for (int m = 0; m < M_FIXED; m++) {
            acc[r][m] = dot4(xf[m], qf, acc[r][m]);
          }
        }
      }
    }
  };

  for (int k = 0; k < K_main; k += 512) {
    step_512(k);
  }
  if (K_main < K && (K_main + lane_off) < K) {
    step_512(K_main);
  }

#pragma unroll
  for (int r = 0; r < RN; r++) {
    const int row = row0 + r;
    if (row >= N) break;
#pragma unroll
    for (int m = 0; m < M_FIXED; m++) {
      float v = acc[r][m];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
      }
      if (lane == 0) {
        Y[(size_t)m * N + row] = __float2half_rn(v);
      }
    }
  }
}

template <int G_SHIFT, int M_FIXED, int NW_K>
__global__ void __launch_bounds__(NW_K * 32, 4)
k_vq8_gemv_coop_k(
    const __half* __restrict__ X,
    const int8_t* __restrict__ Q,
    const __half* __restrict__ D,
    __half* __restrict__ Y,
    int N,
    int K) {
  __shared__ float red[NW_K * M_FIXED];
  const int row = (int)blockIdx.x;
  if (row >= N) return;

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int NG = K >> G_SHIFT;
  const int lane_grp = lane >> (G_SHIFT - 4);
  const int lane_off = lane << 4;

  float acc[M_FIXED];
#pragma unroll
  for (int m = 0; m < M_FIXED; m++) acc[m] = 0.f;

  const int8_t* q_row = Q + (size_t)row * K;
  const __half* d_row = D + (size_t)row * NG;

  for (int k = warp * 512; k < K; k += NW_K * 512) {
    if (k + lane_off < K) {
      const uint4 qv = ldg16na(q_row + k + lane_off);
      const float dv = __half2float(__ldg(d_row + (k >> G_SHIFT) + lane_grp));
      float blk[M_FIXED];
#pragma unroll
      for (int m = 0; m < M_FIXED; m++) blk[m] = 0.f;
#pragma unroll
      for (int s = 0; s < 4; s++) {
        const float4 qf = unpack_i8x4_to_f4(q_word(qv, s));
#pragma unroll
        for (int m = 0; m < M_FIXED; m++) {
          const float4 xf = load_h4_as_f4(X + (size_t)m * K + k + lane_off + s * 4);
          blk[m] = dot4(xf, qf, blk[m]);
        }
      }
#pragma unroll
      for (int m = 0; m < M_FIXED; m++) {
        acc[m] = fmaf(blk[m], dv, acc[m]);
      }
    }
  }

#pragma unroll
  for (int m = 0; m < M_FIXED; m++) {
    float v = acc[m];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    if (lane == 0) red[warp * M_FIXED + m] = v;
  }
  __syncthreads();

  if (threadIdx.x < M_FIXED) {
    const int m = threadIdx.x;
    float sum = 0.f;
#pragma unroll
    for (int w = 0; w < NW_K; w++) sum += red[w * M_FIXED + m];
    Y[(size_t)m * N + row] = __float2half_rn(sum);
  }
}

template <int G_SHIFT, int M_FIXED>
__global__ void __launch_bounds__(128, 4)
k_vq8_gemv_k128(
    const __half* __restrict__ X,
    const int8_t* __restrict__ Q,
    const __half* __restrict__ D,
    __half* __restrict__ Y,
    int N,
    int K) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int sub_row = lane >> 3;
  const int sub_lane = lane & 7;
  const int row = ((int)blockIdx.x * 4 + warp) * 4 + sub_row;
  if (row >= N) return;

  const int NG = K >> G_SHIFT;
  const int sub_grp = sub_lane >> (G_SHIFT - 4);
  const int sub_off = sub_lane << 4;

  float acc[M_FIXED];
#pragma unroll
  for (int m = 0; m < M_FIXED; m++) acc[m] = 0.f;

  const int8_t* q_row = Q + (size_t)row * K;
  const __half* d_row = D + (size_t)row * NG;

  for (int k = 0; k < K; k += 128) {
    const uint4 qv = ldg16na(q_row + k + sub_off);
    const float dv = __half2float(__ldg(d_row + (k >> G_SHIFT) + sub_grp));
    float blk[M_FIXED];
#pragma unroll
    for (int m = 0; m < M_FIXED; m++) blk[m] = 0.f;
#pragma unroll
    for (int s = 0; s < 4; s++) {
      const float4 qf = unpack_i8x4_to_f4(q_word(qv, s));
#pragma unroll
      for (int m = 0; m < M_FIXED; m++) {
        const float4 xf = load_h4_as_f4(X + (size_t)m * K + k + sub_off + s * 4);
        blk[m] = dot4(xf, qf, blk[m]);
      }
    }
#pragma unroll
    for (int m = 0; m < M_FIXED; m++) {
      acc[m] = fmaf(blk[m], dv, acc[m]);
    }
  }

#pragma unroll
  for (int m = 0; m < M_FIXED; m++) {
    float v = acc[m];
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    if (sub_lane == 0) {
      Y[(size_t)m * N + row] = __float2half_rn(v);
    }
  }
}

template <int G_SHIFT>
__global__ void __launch_bounds__(128, 4)
k_vq8_gemv_generic(
    const __half* __restrict__ X,
    const int8_t* __restrict__ Q,
    const __half* __restrict__ D,
    __half* __restrict__ Y,
    int M,
    int N,
    int K) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = (int)blockIdx.x * 4 + warp;
  if (row >= N) return;

  const int NG = K >> G_SHIFT;
  const int8_t* q_row = Q + (size_t)row * K;
  const __half* d_row = D + (size_t)row * NG;

  for (int m = 0; m < M; m++) {
    const __half* x_row = X + (size_t)m * K;
    float acc = 0.f;
    for (int k = lane * 16; k < K; k += 512) {
      const uint4 qv = ldg16na(q_row + k);
      const float dv = __half2float(__ldg(d_row + (k >> G_SHIFT)));
      float blk = 0.f;
#pragma unroll
      for (int s = 0; s < 4; s++) {
        const float4 qf = unpack_i8x4_to_f4(q_word(qv, s));
        const float4 xf = load_h4_as_f4(x_row + k + s * 4);
        blk = dot4(xf, qf, blk);
      }
      acc = fmaf(blk, dv, acc);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      acc += __shfl_xor_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) {
      Y[(size_t)m * N + row] = __float2half_rn(acc);
    }
  }
}

// ===========================================================================
// 3. Regime A: VQ6 Decode / Small-Batch GEMV (M = 1..8, G in {32, 64})
//    Factored asymmetric inner product: d * sum(x * (u6 - 32)) + m * sum(x),
//    sharing sum(x) across all RN output rows in the warp!
// ===========================================================================
template <int G_SHIFT, int M_FIXED, int RN, int MIN_BLOCKS>
__global__ void __launch_bounds__(128, MIN_BLOCKS)
k_vq6_gemv_wide(
    const __half* __restrict__ X,
    const uint8_t* __restrict__ Q4,
    const uint8_t* __restrict__ Q2,
    const __half2* __restrict__ DM,
    __half* __restrict__ Y,
    int N,
    int K) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row0 = ((int)blockIdx.x * 4 + warp) * RN;
  if (row0 >= N) return;

  const int NG = K >> G_SHIFT;
  const int K4 = K >> 1;
  const int K2 = K >> 2;
  const int lane_grp = lane >> (G_SHIFT - 4);
  const int lane_off = lane << 4;
  const int lane_off4 = lane << 3;
  const int lane_off2 = lane << 2;
  const int K_main = K & ~511;

  float acc[RN][M_FIXED];
#pragma unroll
  for (int r = 0; r < RN; r++) {
#pragma unroll
    for (int m = 0; m < M_FIXED; m++) acc[r][m] = 0.f;
  }

  auto step_512 = [&](int k) {
    const int gk = (k >> G_SHIFT) + lane_grp;
    const int k4 = (k >> 1) + lane_off4;
    const int k2 = (k >> 2) + lane_off2;

    uint2 q4v[RN];
    uint32_t q2v[RN];
    float dv[RN];
    float mv[RN];
#pragma unroll
    for (int r = 0; r < RN; r++) {
      const int row = min(row0 + r, N - 1);
      q4v[r] = ldg8na(Q4 + (size_t)row * K4 + k4);
      q2v[r] = ldg4na(Q2 + (size_t)row * K2 + k2);
      const float2 dmf = __half22float2(__ldg(DM + (size_t)row * NG + gk));
      dv[r] = dmf.x;
      mv[r] = dmf.y;
    }

    if constexpr (M_FIXED <= 2) {
      float4 xf[M_FIXED][4];
      float sx[M_FIXED];
#pragma unroll
      for (int m = 0; m < M_FIXED; m++) {
        const __half* xp = X + (size_t)m * K + k + lane_off;
        float s_acc = 0.f;
#pragma unroll
        for (int s = 0; s < 4; s++) {
          xf[m][s] = load_h4_as_f4(xp + s * 4);
          s_acc += sum4(xf[m][s]);
        }
        sx[m] = s_acc;
      }
#pragma unroll
      for (int r = 0; r < RN; r++) {
        float blk[M_FIXED];
#pragma unroll
        for (int m = 0; m < M_FIXED; m++) blk[m] = 0.f;
#pragma unroll
        for (int s = 0; s < 4; s++) {
          const float4 qf = unpack_vq6x4_to_f4(
              vq6_ql2_slice(q4v[r], s), vq6_qh1_slice(q2v[r], s));
#pragma unroll
          for (int m = 0; m < M_FIXED; m++) {
            blk[m] = dot4(xf[m][s], qf, blk[m]);
          }
        }
#pragma unroll
        for (int m = 0; m < M_FIXED; m++) {
          acc[r][m] = fmaf(blk[m], dv[r], fmaf(sx[m], mv[r], acc[r][m]));
        }
      }
    } else {
      float sx[M_FIXED];
#pragma unroll
      for (int m = 0; m < M_FIXED; m++) sx[m] = 0.f;
#pragma unroll
      for (int s = 0; s < 4; s++) {
        float4 xf[M_FIXED];
#pragma unroll
        for (int m = 0; m < M_FIXED; m++) {
          xf[m] = load_h4_as_f4(X + (size_t)m * K + k + lane_off + s * 4);
          sx[m] += sum4(xf[m]);
        }
#pragma unroll
        for (int r = 0; r < RN; r++) {
          const float4 qf0 = unpack_vq6x4_to_f4(
              vq6_ql2_slice(q4v[r], s), vq6_qh1_slice(q2v[r], s));
          const float sc = dv[r];
          const float4 qf = make_float4(qf0.x * sc, qf0.y * sc, qf0.z * sc, qf0.w * sc);
#pragma unroll
          for (int m = 0; m < M_FIXED; m++) {
            acc[r][m] = dot4(xf[m], qf, acc[r][m]);
          }
        }
      }
#pragma unroll
      for (int r = 0; r < RN; r++) {
#pragma unroll
        for (int m = 0; m < M_FIXED; m++) {
          acc[r][m] = fmaf(sx[m], mv[r], acc[r][m]);
        }
      }
    }
  };

  for (int k = 0; k < K_main; k += 512) {
    step_512(k);
  }
  if (K_main < K && (K_main + lane_off) < K) {
    step_512(K_main);
  }

#pragma unroll
  for (int r = 0; r < RN; r++) {
    const int row = row0 + r;
    if (row >= N) break;
#pragma unroll
    for (int m = 0; m < M_FIXED; m++) {
      float v = acc[r][m];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
      }
      if (lane == 0) {
        Y[(size_t)m * N + row] = __float2half_rn(v);
      }
    }
  }
}

template <int G_SHIFT, int M_FIXED, int NW_K>
__global__ void __launch_bounds__(NW_K * 32, 4)
k_vq6_gemv_coop_k(
    const __half* __restrict__ X,
    const uint8_t* __restrict__ Q4,
    const uint8_t* __restrict__ Q2,
    const __half2* __restrict__ DM,
    __half* __restrict__ Y,
    int N,
    int K) {
  __shared__ float red[NW_K * M_FIXED];
  const int row = (int)blockIdx.x;
  if (row >= N) return;

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int NG = K >> G_SHIFT;
  const int lane_grp = lane >> (G_SHIFT - 4);
  const int lane_off = lane << 4;

  float acc[M_FIXED];
#pragma unroll
  for (int m = 0; m < M_FIXED; m++) acc[m] = 0.f;

  const uint8_t* q4_row = Q4 + (size_t)row * (K >> 1);
  const uint8_t* q2_row = Q2 + (size_t)row * (K >> 2);
  const __half2* dm_row = DM + (size_t)row * NG;

  for (int k = warp * 512; k < K; k += NW_K * 512) {
    if (k + lane_off < K) {
      const uint2 q4v = ldg8na(q4_row + ((k + lane_off) >> 1));
      const uint32_t q2v = ldg4na(q2_row + ((k + lane_off) >> 2));
      const float2 dmf = __half22float2(__ldg(dm_row + (k >> G_SHIFT) + lane_grp));
      float blk[M_FIXED];
      float sx[M_FIXED];
#pragma unroll
      for (int m = 0; m < M_FIXED; m++) {
        blk[m] = 0.f;
        sx[m] = 0.f;
      }
#pragma unroll
      for (int s = 0; s < 4; s++) {
        const float4 qf = unpack_vq6x4_to_f4(
            vq6_ql2_slice(q4v, s), vq6_qh1_slice(q2v, s));
#pragma unroll
        for (int m = 0; m < M_FIXED; m++) {
          const float4 xf = load_h4_as_f4(X + (size_t)m * K + k + lane_off + s * 4);
          blk[m] = dot4(xf, qf, blk[m]);
          sx[m] += sum4(xf);
        }
      }
#pragma unroll
      for (int m = 0; m < M_FIXED; m++) {
        acc[m] = fmaf(blk[m], dmf.x, fmaf(sx[m], dmf.y, acc[m]));
      }
    }
  }

#pragma unroll
  for (int m = 0; m < M_FIXED; m++) {
    float v = acc[m];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    if (lane == 0) red[warp * M_FIXED + m] = v;
  }
  __syncthreads();

  if (threadIdx.x < M_FIXED) {
    const int m = threadIdx.x;
    float sum = 0.f;
#pragma unroll
    for (int w = 0; w < NW_K; w++) sum += red[w * M_FIXED + m];
    Y[(size_t)m * N + row] = __float2half_rn(sum);
  }
}

template <int G_SHIFT, int M_FIXED>
__global__ void __launch_bounds__(128, 4)
k_vq6_gemv_k128(
    const __half* __restrict__ X,
    const uint8_t* __restrict__ Q4,
    const uint8_t* __restrict__ Q2,
    const __half2* __restrict__ DM,
    __half* __restrict__ Y,
    int N,
    int K) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int sub_row = lane >> 3;
  const int sub_lane = lane & 7;
  const int row = ((int)blockIdx.x * 4 + warp) * 4 + sub_row;
  if (row >= N) return;

  const int NG = K >> G_SHIFT;
  const int sub_grp = sub_lane >> (G_SHIFT - 4);
  const int sub_off = sub_lane << 4;

  float acc[M_FIXED];
#pragma unroll
  for (int m = 0; m < M_FIXED; m++) acc[m] = 0.f;

  const uint8_t* q4_row = Q4 + (size_t)row * (K >> 1);
  const uint8_t* q2_row = Q2 + (size_t)row * (K >> 2);
  const __half2* dm_row = DM + (size_t)row * NG;

  for (int k = 0; k < K; k += 128) {
    const uint2 q4v = ldg8na(q4_row + ((k + sub_off) >> 1));
    const uint32_t q2v = ldg4na(q2_row + ((k + sub_off) >> 2));
    const float2 dmf = __half22float2(__ldg(dm_row + (k >> G_SHIFT) + sub_grp));
    float blk[M_FIXED];
    float sx[M_FIXED];
#pragma unroll
    for (int m = 0; m < M_FIXED; m++) {
      blk[m] = 0.f;
      sx[m] = 0.f;
    }
#pragma unroll
    for (int s = 0; s < 4; s++) {
      const float4 qf = unpack_vq6x4_to_f4(
          vq6_ql2_slice(q4v, s), vq6_qh1_slice(q2v, s));
#pragma unroll
      for (int m = 0; m < M_FIXED; m++) {
        const float4 xf = load_h4_as_f4(X + (size_t)m * K + k + sub_off + s * 4);
        blk[m] = dot4(xf, qf, blk[m]);
        sx[m] += sum4(xf);
      }
    }
#pragma unroll
    for (int m = 0; m < M_FIXED; m++) {
      acc[m] = fmaf(blk[m], dmf.x, fmaf(sx[m], dmf.y, acc[m]));
    }
  }

#pragma unroll
  for (int m = 0; m < M_FIXED; m++) {
    float v = acc[m];
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    if (sub_lane == 0) {
      Y[(size_t)m * N + row] = __float2half_rn(v);
    }
  }
}

template <int G_SHIFT>
__global__ void __launch_bounds__(128, 4)
k_vq6_gemv_generic(
    const __half* __restrict__ X,
    const uint8_t* __restrict__ Q4,
    const uint8_t* __restrict__ Q2,
    const __half2* __restrict__ DM,
    __half* __restrict__ Y,
    int M,
    int N,
    int K) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = (int)blockIdx.x * 4 + warp;
  if (row >= N) return;

  const int NG = K >> G_SHIFT;
  const uint8_t* q4_row = Q4 + (size_t)row * (K >> 1);
  const uint8_t* q2_row = Q2 + (size_t)row * (K >> 2);
  const __half2* dm_row = DM + (size_t)row * NG;

  for (int m = 0; m < M; m++) {
    const __half* x_row = X + (size_t)m * K;
    float acc = 0.f;
    for (int k = lane * 16; k < K; k += 512) {
      const uint2 q4v = ldg8na(q4_row + (k >> 1));
      const uint32_t q2v = ldg4na(q2_row + (k >> 2));
      const float2 dmf = __half22float2(__ldg(dm_row + (k >> G_SHIFT)));
      float blk = 0.f;
      float sx = 0.f;
#pragma unroll
      for (int s = 0; s < 4; s++) {
        const float4 qf = unpack_vq6x4_to_f4(
            vq6_ql2_slice(q4v, s), vq6_qh1_slice(q2v, s));
        const float4 xf = load_h4_as_f4(x_row + k + s * 4);
        blk = dot4(xf, qf, blk);
        sx += sum4(xf);
      }
      acc = fmaf(blk, dmf.x, fmaf(sx, dmf.y, acc));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      acc += __shfl_xor_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) {
      Y[(size_t)m * N + row] = __float2half_rn(acc);
    }
  }
}

// ===========================================================================
// 4. Regime B: Shared Volta HMMA.884 Core (0 Spill, 0 Bank Conflicts)
// ===========================================================================
__device__ __forceinline__ int swiz_a(int r, int jj) {
  return r ^ ((jj & 3) << 1);
}

__device__ __forceinline__ int swiz_b(int r, int jj) {
  return r ^ ((((r >> 3) ^ (jj >> 1)) & 1) << 2);
}

template <int RB, int CB, int BM_STRIDE>
__device__ __forceinline__ void warp_mma_tile_cb(
    const uint4* __restrict__ sm_a_base,
    int m_warp_off,
    const uint4 (*sm_b_tiles)[4 * 32],
    int rin,
    int lc,
    float (&acc)[RB][CB][8]) {
#pragma unroll
  for (int jj = 0; jj < 4; jj++) {
    uint4 b[CB];
#pragma unroll
    for (int cb = 0; cb < CB; cb++) {
      b[cb] = sm_b_tiles[cb][jj * 32 + swiz_b(lc, jj)];
    }
    uint4 a_cur = sm_a_base[jj * BM_STRIDE + swiz_a(m_warp_off + rin, jj)];
#pragma unroll
    for (int rb = 0; rb < RB; rb++) {
      uint4 a_nxt;
      if (rb + 1 < RB) {
        a_nxt = sm_a_base[jj * BM_STRIDE + swiz_a(m_warp_off + (rb + 1) * 8 + rin, jj)];
      }
#pragma unroll
      for (int cb = 0; cb < CB; cb++) {
        mma884(acc[rb][cb], a_cur.x, a_cur.y, b[cb].x, b[cb].y);
        mma884(acc[rb][cb], a_cur.z, a_cur.w, b[cb].z, b[cb].w);
      }
      if (rb + 1 < RB) a_cur = a_nxt;
    }
  }
}

template <int RB, int BM_STRIDE>
__device__ __forceinline__ void warp_mma_tile(
    const uint4* __restrict__ sm_a_base,
    int m_warp_off,
    const uint4* __restrict__ sm_b_base,
    int rin,
    int lc,
    float (&acc)[RB][8]) {
#pragma unroll
  for (int jj = 0; jj < 4; jj++) {
    const uint4 b = sm_b_base[jj * 32 + swiz_b(lc, jj)];
    uint4 a_cur = sm_a_base[jj * BM_STRIDE + swiz_a(m_warp_off + rin, jj)];
#pragma unroll
    for (int rb = 0; rb < RB; rb++) {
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
// 4A. VQ8 HMMA.884 Kernels (G in {32, 64})
// ===========================================================================
template <int G_SHIFT>
__device__ __forceinline__ void warp_load_vq8_tile32_regs(
    const int8_t* __restrict__ Q,
    const __half* __restrict__ D,
    int n0,
    int bk,
    int N,
    int K,
    int NG,
    int lane,
    uint4 (&q_reg)[2],
    __half2 (&d_reg)[2]) {
  const int half_idx = lane & 1;
  const int r_in = lane >> 1;
  const int k0 = (bk << 5) + (half_idx << 4);
  const int gk = bk >> (G_SHIFT - 5);
#pragma unroll
  for (int p = 0; p < 2; p++) {
    const int r = p * 16 + r_in;
    const int g_row = min(n0 + r, N - 1);
    q_reg[p] = ldg16na(Q + (size_t)g_row * K + k0);
    d_reg[p] = __half2half2(__ldg(D + (size_t)g_row * NG + gk));
  }
}

__device__ __forceinline__ void warp_unpack_store_vq8_b32(
    const uint4 (&q_reg)[2],
    const __half2 (&d_reg)[2],
    int lane,
    uint4* __restrict__ sm_b_base) {
  const int half_idx = lane & 1;
  const int r_in = lane >> 1;
  const int jj0 = half_idx << 1;
  const int jj1 = jj0 + 1;
#pragma unroll
  for (int p = 0; p < 2; p++) {
    const int r = p * 16 + r_in;
    const uint4 h0 = unpack_i8x8_to_h8(q_reg[p].x, q_reg[p].y, d_reg[p]);
    const uint4 h1 = unpack_i8x8_to_h8(q_reg[p].z, q_reg[p].w, d_reg[p]);
    sm_b_base[jj0 * 32 + swiz_b(r, jj0)] = h0;
    sm_b_base[jj1 * 32 + swiz_b(r, jj1)] = h1;
  }
}

template <int G_SHIFT, int BM, int WK, int MIN_BLOCKS>
__global__ void __launch_bounds__(WK * 32, MIN_BLOCKS)
k_vq8_hmma_splitk(
    const __half* __restrict__ X,
    const int8_t* __restrict__ Q,
    const __half* __restrict__ D,
    __half* __restrict__ Y,
    int M,
    int N,
    int K) {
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

  const int m0 = (int)blockIdx.y * BM;
  const int n0 = (int)blockIdx.x * 32;
  if (m0 >= M || n0 >= N) return;

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int rin = (lane & 3) + 4 * (lane >> 4);
  const int lc = 8 * ((lane >> 2) & 3) + rin;
  const int NB = K >> 5;
  const int NG = K >> G_SHIFT;

  float acc[RB][8];
#pragma unroll
  for (int rb = 0; rb < RB; rb++) {
#pragma unroll
    for (int e = 0; e < 8; e++) acc[rb][e] = 0.f;
  }

  uint4* sm_a = sm.stg.a[warp];
  uint4* sm_b = sm.stg.b[warp];

  if (warp < NB) {
    uint4 a_reg[N_A_LOADS];
    uint4 q_reg[2];
    __half2 d_reg[2];

    auto prefetch = [&](int bk) {
      const int k0 = bk << 5;
#pragma unroll
      for (int p = 0; p < N_A_LOADS; p++) {
        const int u = p * 32 + lane;
        const int r = u >> 2;
        const int jj = u & 3;
        const int g_m = min(m0 + r, M - 1);
        a_reg[p] = ldg16nc(X + (size_t)g_m * K + k0 + (jj << 3));
      }
      warp_load_vq8_tile32_regs<G_SHIFT>(Q, D, n0, bk, N, K, NG, lane, q_reg, d_reg);
    };

    auto commit = [&]() {
#pragma unroll
      for (int p = 0; p < N_A_LOADS; p++) {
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
  for (int rb = 0; rb < RB; rb++) {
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
  const int total_pairs = m_rem * 16;
  for (int idx = threadIdx.x; idx < total_pairs; idx += WK * 32) {
    const int r = idx >> 4;
    const int c = (idx & 15) << 1;
    const int gn = n0 + c;
    if (gn >= N) continue;
    float v0 = sm.red[0][r][c];
    float v1 = sm.red[0][r][c + 1];
#pragma unroll
    for (int w = 1; w < WK; w++) {
      v0 += sm.red[w][r][c];
      v1 += sm.red[w][r][c + 1];
    }
    __half* yp = Y + (size_t)(m0 + r) * N + gn;
    if (gn + 1 < N) {
      *reinterpret_cast<__half2*>(yp) = __floats2half2_rn(v0, v1);
    } else {
      yp[0] = __float2half_rn(v0);
    }
  }
}

template <int G_SHIFT, int BM, int MIN_BLOCKS>
__global__ void __launch_bounds__(128, MIN_BLOCKS)
k_vq8_hmma_wn2_wk2(
    const __half* __restrict__ X,
    const int8_t* __restrict__ Q,
    const __half* __restrict__ D,
    __half* __restrict__ Y,
    int M,
    int N,
    int K) {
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

  const int m0 = (int)blockIdx.y * BM;
  const int n0 = (int)blockIdx.x * 64;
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
  for (int rb = 0; rb < RB; rb++) {
#pragma unroll
    for (int e = 0; e < 8; e++) acc[rb][e] = 0.f;
  }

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
      for (int p = 0; p < N_A_LOADS; p++) {
        const int u = p * 64 + grp_tid;
        if (u < BM * 4) {
          const int r = u >> 2;
          const int jj = u & 3;
          const int g_m = min(m0 + r, M - 1);
          a_reg[p] = ldg16nc(X + (size_t)g_m * K + k0 + (jj << 3));
        }
      }
      warp_load_vq8_tile32_regs<G_SHIFT>(Q, D, n_warp, bk, N, K, NG, lane, q_reg, d_reg);
    };

    auto commit = [&]() {
#pragma unroll
      for (int p = 0; p < N_A_LOADS; p++) {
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
  for (int rb = 0; rb < RB; rb++) {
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

  const int m_rem = min(BM, M - m0);
  const int total_pairs = m_rem * 32;
  for (int idx = threadIdx.x; idx < total_pairs; idx += 128) {
    const int r = idx >> 5;
    const int c = (idx & 31) << 1;
    const int gn = n0 + c;
    if (gn >= N) continue;
    const float v0 = sm.red[0][r][c] + sm.red[1][r][c];
    const float v1 = sm.red[0][r][c + 1] + sm.red[1][r][c + 1];
    __half* yp = Y + (size_t)(m0 + r) * N + gn;
    if (gn + 1 < N) {
      *reinterpret_cast<__half2*>(yp) = __floats2half2_rn(v0, v1);
    } else {
      yp[0] = __float2half_rn(v0);
    }
  }
}

template <int G_SHIFT, int BM, int BN, int WM, int WN, int MIN_BLOCKS>
__global__ void __launch_bounds__(WM * WN * 32, MIN_BLOCKS)
k_vq8_hmma_2d(
    const __half* __restrict__ X,
    const int8_t* __restrict__ Q,
    const __half* __restrict__ D,
    __half* __restrict__ Y,
    int M,
    int N,
    int K) {
  constexpr int NTH = WM * WN * 32;
  constexpr int RB = (BM / WM) / 8;
  constexpr int N_A_LOADS = (BM * 4) / NTH;
  constexpr int N_Q_LOADS = (BN * 2) / NTH;

  __shared__ uint4 sm_a[2][4 * BM];
  __shared__ uint4 sm_b[2][WN][4 * 32];

  const int m0 = (int)blockIdx.y * BM;
  const int n0 = (int)blockIdx.x * BN;
  if (m0 >= M || n0 >= N) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp / WN;
  const int wn = warp % WN;
  const int m_warp_off = wm * (BM / WM);
  const int rin = (lane & 3) + 4 * (lane >> 4);
  const int lc = 8 * ((lane >> 2) & 3) + rin;
  const int NB = K >> 5;
  const int NG = K >> G_SHIFT;

  float acc[RB][8];
#pragma unroll
  for (int rb = 0; rb < RB; rb++) {
#pragma unroll
    for (int e = 0; e < 8; e++) acc[rb][e] = 0.f;
  }

  uint4 a_reg[N_A_LOADS];
  uint4 q_reg[N_Q_LOADS];
  __half2 d_reg[N_Q_LOADS];

  auto prefetch = [&](int bk) {
    const int k0 = bk << 5;
    const int gk = bk >> (G_SHIFT - 5);
#pragma unroll
    for (int p = 0; p < N_A_LOADS; p++) {
      const int u = p * NTH + tid;
      const int r = u >> 2;
      const int jj = u & 3;
      const int g_m = min(m0 + r, M - 1);
      a_reg[p] = ldg16nc(X + (size_t)g_m * K + k0 + (jj << 3));
    }
#pragma unroll
    for (int p = 0; p < N_Q_LOADS; p++) {
      const int u = p * NTH + tid;
      const int r_tot = u >> 1;
      const int half_idx = u & 1;
      const int g_n = min(n0 + r_tot, N - 1);
      q_reg[p] = ldg16na(Q + (size_t)g_n * K + k0 + (half_idx << 4));
      d_reg[p] = __half2half2(__ldg(D + (size_t)g_n * NG + gk));
    }
  };

  auto commit = [&](int stg) {
#pragma unroll
    for (int p = 0; p < N_A_LOADS; p++) {
      const int u = p * NTH + tid;
      const int r = u >> 2;
      const int jj = u & 3;
      sm_a[stg][jj * BM + swiz_a(r, jj)] = a_reg[p];
    }
#pragma unroll
    for (int p = 0; p < N_Q_LOADS; p++) {
      const int u = p * NTH + tid;
      const int r_tot = u >> 1;
      const int half_idx = u & 1;
      const int w_tile = r_tot >> 5;
      const int r_loc = r_tot & 31;
      const int jj0 = half_idx << 1;
      const int jj1 = jj0 + 1;
      const uint4 h0 = unpack_i8x8_to_h8(q_reg[p].x, q_reg[p].y, d_reg[p]);
      const uint4 h1 = unpack_i8x8_to_h8(q_reg[p].z, q_reg[p].w, d_reg[p]);
      sm_b[stg][w_tile][jj0 * 32 + swiz_b(r_loc, jj0)] = h0;
      sm_b[stg][w_tile][jj1 * 32 + swiz_b(r_loc, jj1)] = h1;
    }
  };

  if (NB > 0) {
    prefetch(0);
    commit(0);
    __syncthreads();

    for (int bk = 0; bk < NB; ++bk) {
      const int cur = bk & 1;
      const int nxt = cur ^ 1;
      if (bk + 1 < NB) prefetch(bk + 1);
      warp_mma_tile<RB, BM>(sm_a[cur], m_warp_off, sm_b[cur][wn], rin, lc, acc);
      if (bk + 1 < NB) {
        commit(nxt);
        __syncthreads();
      }
    }
  }

  const int q_grp = (lane >> 2) & 3;
  const int r_base = m0 + m_warp_off + ((lane & 1) | ((lane >> 4) << 2));
  const int c_base = n0 + wn * 32 + ((q_grp << 3) | (lane & 2));

  auto write_pair = [&](int gr, int gc, float v0, float v1) {
    if (gr < M && gc < N) {
      __half* yp = Y + (size_t)gr * N + gc;
      if (gc + 1 < N) {
        *reinterpret_cast<__half2*>(yp) = __floats2half2_rn(v0, v1);
      } else {
        yp[0] = __float2half_rn(v0);
      }
    }
  };

#pragma unroll
  for (int rb = 0; rb < RB; rb++) {
    const int gr0 = r_base + rb * 8;
    const int gr2 = gr0 + 2;
    write_pair(gr0, c_base + 0, acc[rb][0], acc[rb][1]);
    write_pair(gr2, c_base + 0, acc[rb][2], acc[rb][3]);
    write_pair(gr0, c_base + 4, acc[rb][4], acc[rb][5]);
    write_pair(gr2, c_base + 4, acc[rb][6], acc[rb][7]);
  }
}

template <int G_SHIFT, int MIN_BLOCKS>
__global__ void __launch_bounds__(128, MIN_BLOCKS)
k_vq8_hmma_2d_64x128_cb2(
    const __half* __restrict__ X,
    const int8_t* __restrict__ Q,
    const __half* __restrict__ D,
    __half* __restrict__ Y,
    int M,
    int N,
    int K) {
  constexpr int BM = 64;
  constexpr int BN = 128;
  constexpr int NTH = 128;
  constexpr int RB = 4;
  constexpr int CB = 2;

  __shared__ uint4 sm_a[2][4 * BM];
  __shared__ uint4 sm_b[2][4][4 * 32];

  const int m0 = (int)blockIdx.y * BM;
  const int n0 = (int)blockIdx.x * BN;
  if (m0 >= M || n0 >= N) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 1;
  const int wn = warp & 1;
  const int m_warp_off = wm * 32;
  const int rin = (lane & 3) + 4 * (lane >> 4);
  const int lc = 8 * ((lane >> 2) & 3) + rin;
  const int NB = K >> 5;
  const int NG = K >> G_SHIFT;

  float acc[RB][CB][8];
#pragma unroll
  for (int rb = 0; rb < RB; rb++) {
#pragma unroll
    for (int cb = 0; cb < CB; cb++) {
#pragma unroll
      for (int e = 0; e < 8; e++) acc[rb][cb][e] = 0.f;
    }
  }

  uint4 a_reg[2];
  uint4 q_reg[2];
  __half2 d_reg[2];

  auto prefetch = [&](int bk) {
    const int k0 = bk << 5;
    const int gk = bk >> (G_SHIFT - 5);
#pragma unroll
    for (int p = 0; p < 2; p++) {
      const int u = p * NTH + tid;
      const int r = u >> 2;
      const int jj = u & 3;
      const int g_m = min(m0 + r, M - 1);
      a_reg[p] = ldg16nc(X + (size_t)g_m * K + k0 + (jj << 3));
    }
#pragma unroll
    for (int p = 0; p < 2; p++) {
      const int u = p * NTH + tid;
      const int r_tot = u >> 1;
      const int half_idx = u & 1;
      const int g_n = min(n0 + r_tot, N - 1);
      q_reg[p] = ldg16na(Q + (size_t)g_n * K + k0 + (half_idx << 4));
      d_reg[p] = __half2half2(__ldg(D + (size_t)g_n * NG + gk));
    }
  };

  auto commit = [&](int stg) {
#pragma unroll
    for (int p = 0; p < 2; p++) {
      const int u = p * NTH + tid;
      const int r = u >> 2;
      const int jj = u & 3;
      sm_a[stg][jj * BM + swiz_a(r, jj)] = a_reg[p];
    }
#pragma unroll
    for (int p = 0; p < 2; p++) {
      const int u = p * NTH + tid;
      const int r_tot = u >> 1;
      const int half_idx = u & 1;
      const int w_tile = r_tot >> 5;
      const int r_loc = r_tot & 31;
      const int jj0 = half_idx << 1;
      const int jj1 = jj0 + 1;
      const uint4 h0 = unpack_i8x8_to_h8(q_reg[p].x, q_reg[p].y, d_reg[p]);
      const uint4 h1 = unpack_i8x8_to_h8(q_reg[p].z, q_reg[p].w, d_reg[p]);
      sm_b[stg][w_tile][jj0 * 32 + swiz_b(r_loc, jj0)] = h0;
      sm_b[stg][w_tile][jj1 * 32 + swiz_b(r_loc, jj1)] = h1;
    }
  };

  if (NB > 0) {
    prefetch(0);
    commit(0);
    __syncthreads();

    for (int bk = 0; bk < NB; ++bk) {
      const int cur = bk & 1;
      const int nxt = cur ^ 1;
      if (bk + 1 < NB) prefetch(bk + 1);
      warp_mma_tile_cb<RB, CB, BM>(sm_a[cur], m_warp_off, &sm_b[cur][wn * 2], rin, lc, acc);
      if (bk + 1 < NB) {
        commit(nxt);
        __syncthreads();
      }
    }
  }

  const int q_grp = (lane >> 2) & 3;
  const int r_base = m0 + m_warp_off + ((lane & 1) | ((lane >> 4) << 2));
  const int c_off = (q_grp << 3) | (lane & 2);

  auto write_pair = [&](int gr, int gc, float v0, float v1) {
    if (gr < M && gc < N) {
      __half* yp = Y + (size_t)gr * N + gc;
      if (gc + 1 < N) {
        *reinterpret_cast<__half2*>(yp) = __floats2half2_rn(v0, v1);
      } else {
        yp[0] = __float2half_rn(v0);
      }
    }
  };

#pragma unroll
  for (int rb = 0; rb < RB; rb++) {
    const int gr0 = r_base + rb * 8;
    const int gr2 = gr0 + 2;
#pragma unroll
    for (int cb = 0; cb < CB; cb++) {
      const int c_base = n0 + (wn * 2 + cb) * 32 + c_off;
      write_pair(gr0, c_base + 0, acc[rb][cb][0], acc[rb][cb][1]);
      write_pair(gr2, c_base + 0, acc[rb][cb][2], acc[rb][cb][3]);
      write_pair(gr0, c_base + 4, acc[rb][cb][4], acc[rb][cb][5]);
      write_pair(gr2, c_base + 4, acc[rb][cb][6], acc[rb][cb][7]);
    }
  }
}

// ===========================================================================
// 4B. VQ6 HMMA.884 Kernels (G in {32, 64}, asymmetric centered uint6)
// ===========================================================================
// 1 warp (32 lanes) loads a [32, 32] VQ6 tile (1 full row/lane: 16B q4 + 8B q2 + 4B dm).
template <int G_SHIFT>
__device__ __forceinline__ void warp_load_vq6_tile32_regs(
    const uint8_t* __restrict__ Q4,
    const uint8_t* __restrict__ Q2,
    const __half2* __restrict__ DM,
    int n0,
    int bk,
    int N,
    int K,
    int NG,
    int lane,
    uint4& q4_reg,
    uint2& q2_reg,
    __half2& dm_reg) {
  const int g_row = min(n0 + lane, N - 1);
  const int gk = bk >> (G_SHIFT - 5);
  q4_reg = ldg16na(Q4 + (size_t)g_row * (K >> 1) + (bk << 4));
  q2_reg = ldg8na(Q2 + (size_t)g_row * (K >> 2) + (bk << 3));
  dm_reg = __ldg(DM + (size_t)g_row * NG + gk);
}

__device__ __forceinline__ void warp_unpack_store_vq6_b32(
    const uint4& q4_reg,
    const uint2& q2_reg,
    __half2 dm_reg,
    int lane,
    uint4* __restrict__ sm_b_base) {
  const __half2 d2 = __low2half2(dm_reg);
  const __half2 m2 = __high2half2(dm_reg);
  sm_b_base[0 * 32 + swiz_b(lane, 0)] = unpack_vq6x8_to_h8(q4_reg.x, q2_reg.x & 0xFFFFu, d2, m2);
  sm_b_base[1 * 32 + swiz_b(lane, 1)] = unpack_vq6x8_to_h8(q4_reg.y, q2_reg.x >> 16, d2, m2);
  sm_b_base[2 * 32 + swiz_b(lane, 2)] = unpack_vq6x8_to_h8(q4_reg.z, q2_reg.y & 0xFFFFu, d2, m2);
  sm_b_base[3 * 32 + swiz_b(lane, 3)] = unpack_vq6x8_to_h8(q4_reg.w, q2_reg.y >> 16, d2, m2);
}

template <int G_SHIFT, int BM, int WK, int MIN_BLOCKS>
__global__ void __launch_bounds__(WK * 32, MIN_BLOCKS)
k_vq6_hmma_splitk(
    const __half* __restrict__ X,
    const uint8_t* __restrict__ Q4,
    const uint8_t* __restrict__ Q2,
    const __half2* __restrict__ DM,
    __half* __restrict__ Y,
    int M,
    int N,
    int K) {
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

  const int m0 = (int)blockIdx.y * BM;
  const int n0 = (int)blockIdx.x * 32;
  if (m0 >= M || n0 >= N) return;

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int rin = (lane & 3) + 4 * (lane >> 4);
  const int lc = 8 * ((lane >> 2) & 3) + rin;
  const int NB = K >> 5;
  const int NG = K >> G_SHIFT;

  float acc[RB][8];
#pragma unroll
  for (int rb = 0; rb < RB; rb++) {
#pragma unroll
    for (int e = 0; e < 8; e++) acc[rb][e] = 0.f;
  }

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
      for (int p = 0; p < N_A_LOADS; p++) {
        const int u = p * 32 + lane;
        const int r = u >> 2;
        const int jj = u & 3;
        const int g_m = min(m0 + r, M - 1);
        a_reg[p] = ldg16nc(X + (size_t)g_m * K + k0 + (jj << 3));
      }
      warp_load_vq6_tile32_regs<G_SHIFT>(Q4, Q2, DM, n0, bk, N, K, NG, lane, q4_reg, q2_reg, dm_reg);
    };

    auto commit = [&]() {
#pragma unroll
      for (int p = 0; p < N_A_LOADS; p++) {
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
  for (int rb = 0; rb < RB; rb++) {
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
  const int total_pairs = m_rem * 16;
  for (int idx = threadIdx.x; idx < total_pairs; idx += WK * 32) {
    const int r = idx >> 4;
    const int c = (idx & 15) << 1;
    const int gn = n0 + c;
    if (gn >= N) continue;
    float v0 = sm.red[0][r][c];
    float v1 = sm.red[0][r][c + 1];
#pragma unroll
    for (int w = 1; w < WK; w++) {
      v0 += sm.red[w][r][c];
      v1 += sm.red[w][r][c + 1];
    }
    __half* yp = Y + (size_t)(m0 + r) * N + gn;
    if (gn + 1 < N) {
      *reinterpret_cast<__half2*>(yp) = __floats2half2_rn(v0, v1);
    } else {
      yp[0] = __float2half_rn(v0);
    }
  }
}

template <int G_SHIFT, int BM, int MIN_BLOCKS>
__global__ void __launch_bounds__(128, MIN_BLOCKS)
k_vq6_hmma_wn2_wk2(
    const __half* __restrict__ X,
    const uint8_t* __restrict__ Q4,
    const uint8_t* __restrict__ Q2,
    const __half2* __restrict__ DM,
    __half* __restrict__ Y,
    int M,
    int N,
    int K) {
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

  const int m0 = (int)blockIdx.y * BM;
  const int n0 = (int)blockIdx.x * 64;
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
  for (int rb = 0; rb < RB; rb++) {
#pragma unroll
    for (int e = 0; e < 8; e++) acc[rb][e] = 0.f;
  }

  uint4* sm_a = sm.stg.a[wk];
  uint4* sm_b = sm.stg.b[wk][wn];
  const int n_warp = n0 + wn * 32;

  if (wk < NB) {
    uint4 a_reg[N_A_LOADS];
    uint4 q4_reg;
    uint2 q2_reg;
    __half2 dm_reg;

    auto prefetch = [&](int bk) {
      const int k0 = bk << 5;
#pragma unroll
      for (int p = 0; p < N_A_LOADS; p++) {
        const int u = p * 64 + grp_tid;
        if (u < BM * 4) {
          const int r = u >> 2;
          const int jj = u & 3;
          const int g_m = min(m0 + r, M - 1);
          a_reg[p] = ldg16nc(X + (size_t)g_m * K + k0 + (jj << 3));
        }
      }
      warp_load_vq6_tile32_regs<G_SHIFT>(Q4, Q2, DM, n_warp, bk, N, K, NG, lane, q4_reg, q2_reg, dm_reg);
    };

    auto commit = [&]() {
#pragma unroll
      for (int p = 0; p < N_A_LOADS; p++) {
        const int u = p * 64 + grp_tid;
        if (u < BM * 4) {
          const int r = u >> 2;
          const int jj = u & 3;
          sm_a[jj * BM + swiz_a(r, jj)] = a_reg[p];
        }
      }
      warp_unpack_store_vq6_b32(q4_reg, q2_reg, dm_reg, lane, sm_b);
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
  for (int rb = 0; rb < RB; rb++) {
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

  const int m_rem = min(BM, M - m0);
  const int total_pairs = m_rem * 32;
  for (int idx = threadIdx.x; idx < total_pairs; idx += 128) {
    const int r = idx >> 5;
    const int c = (idx & 31) << 1;
    const int gn = n0 + c;
    if (gn >= N) continue;
    const float v0 = sm.red[0][r][c] + sm.red[1][r][c];
    const float v1 = sm.red[0][r][c + 1] + sm.red[1][r][c + 1];
    __half* yp = Y + (size_t)(m0 + r) * N + gn;
    if (gn + 1 < N) {
      *reinterpret_cast<__half2*>(yp) = __floats2half2_rn(v0, v1);
    } else {
      yp[0] = __float2half_rn(v0);
    }
  }
}

template <int G_SHIFT, int BM, int BN, int WM, int WN, int MIN_BLOCKS>
__global__ void __launch_bounds__(WM * WN * 32, MIN_BLOCKS)
k_vq6_hmma_2d(
    const __half* __restrict__ X,
    const uint8_t* __restrict__ Q4,
    const uint8_t* __restrict__ Q2,
    const __half2* __restrict__ DM,
    __half* __restrict__ Y,
    int M,
    int N,
    int K) {
  constexpr int NTH = WM * WN * 32;
  constexpr int RB = (BM / WM) / 8;
  constexpr int N_A_LOADS = (BM * 4) / NTH;
  constexpr int N_Q_LOADS = (BN * 2) / NTH;  // 1 for both 64x64 (128th) and 64x128 (256th)

  __shared__ uint4 sm_a[2][4 * BM];
  __shared__ uint4 sm_b[2][WN][4 * 32];

  const int m0 = (int)blockIdx.y * BM;
  const int n0 = (int)blockIdx.x * BN;
  if (m0 >= M || n0 >= N) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp / WN;
  const int wn = warp % WN;
  const int m_warp_off = wm * (BM / WM);
  const int rin = (lane & 3) + 4 * (lane >> 4);
  const int lc = 8 * ((lane >> 2) & 3) + rin;
  const int NB = K >> 5;
  const int NG = K >> G_SHIFT;

  float acc[RB][8];
#pragma unroll
  for (int rb = 0; rb < RB; rb++) {
#pragma unroll
    for (int e = 0; e < 8; e++) acc[rb][e] = 0.f;
  }

  uint4 a_reg[N_A_LOADS];
  uint2 q4_reg[N_Q_LOADS];
  uint32_t q2_reg[N_Q_LOADS];
  __half2 dm_reg[N_Q_LOADS];

  auto prefetch = [&](int bk) {
    const int k0 = bk << 5;
    const int gk = bk >> (G_SHIFT - 5);
#pragma unroll
    for (int p = 0; p < N_A_LOADS; p++) {
      const int u = p * NTH + tid;
      const int r = u >> 2;
      const int jj = u & 3;
      const int g_m = min(m0 + r, M - 1);
      a_reg[p] = ldg16nc(X + (size_t)g_m * K + k0 + (jj << 3));
    }
#pragma unroll
    for (int p = 0; p < N_Q_LOADS; p++) {
      const int u = p * NTH + tid;
      const int r_tot = u >> 1;
      const int half_idx = u & 1;
      const int g_n = min(n0 + r_tot, N - 1);
      q4_reg[p] = ldg8na(Q4 + (size_t)g_n * (K >> 1) + (bk << 4) + (half_idx << 3));
      q2_reg[p] = ldg4na(Q2 + (size_t)g_n * (K >> 2) + (bk << 3) + (half_idx << 2));
      dm_reg[p] = __ldg(DM + (size_t)g_n * NG + gk);
    }
  };

  auto commit = [&](int stg) {
#pragma unroll
    for (int p = 0; p < N_A_LOADS; p++) {
      const int u = p * NTH + tid;
      const int r = u >> 2;
      const int jj = u & 3;
      sm_a[stg][jj * BM + swiz_a(r, jj)] = a_reg[p];
    }
#pragma unroll
    for (int p = 0; p < N_Q_LOADS; p++) {
      const int u = p * NTH + tid;
      const int r_tot = u >> 1;
      const int half_idx = u & 1;
      const int w_tile = r_tot >> 5;
      const int r_loc = r_tot & 31;
      const int jj0 = half_idx << 1;
      const int jj1 = jj0 + 1;
      const __half2 d2 = __low2half2(dm_reg[p]);
      const __half2 m2 = __high2half2(dm_reg[p]);
      const uint4 h0 = unpack_vq6x8_to_h8(q4_reg[p].x, q2_reg[p] & 0xFFFFu, d2, m2);
      const uint4 h1 = unpack_vq6x8_to_h8(q4_reg[p].y, q2_reg[p] >> 16, d2, m2);
      sm_b[stg][w_tile][jj0 * 32 + swiz_b(r_loc, jj0)] = h0;
      sm_b[stg][w_tile][jj1 * 32 + swiz_b(r_loc, jj1)] = h1;
    }
  };

  if (NB > 0) {
    prefetch(0);
    commit(0);
    __syncthreads();

    for (int bk = 0; bk < NB; ++bk) {
      const int cur = bk & 1;
      const int nxt = cur ^ 1;
      if (bk + 1 < NB) prefetch(bk + 1);
      warp_mma_tile<RB, BM>(sm_a[cur], m_warp_off, sm_b[cur][wn], rin, lc, acc);
      if (bk + 1 < NB) {
        commit(nxt);
        __syncthreads();
      }
    }
  }

  const int q_grp = (lane >> 2) & 3;
  const int r_base = m0 + m_warp_off + ((lane & 1) | ((lane >> 4) << 2));
  const int c_base = n0 + wn * 32 + ((q_grp << 3) | (lane & 2));

  auto write_pair = [&](int gr, int gc, float v0, float v1) {
    if (gr < M && gc < N) {
      __half* yp = Y + (size_t)gr * N + gc;
      if (gc + 1 < N) {
        *reinterpret_cast<__half2*>(yp) = __floats2half2_rn(v0, v1);
      } else {
        yp[0] = __float2half_rn(v0);
      }
    }
  };

#pragma unroll
  for (int rb = 0; rb < RB; rb++) {
    const int gr0 = r_base + rb * 8;
    const int gr2 = gr0 + 2;
    write_pair(gr0, c_base + 0, acc[rb][0], acc[rb][1]);
    write_pair(gr2, c_base + 0, acc[rb][2], acc[rb][3]);
    write_pair(gr0, c_base + 4, acc[rb][4], acc[rb][5]);
    write_pair(gr2, c_base + 4, acc[rb][6], acc[rb][7]);
  }
}

template <int G_SHIFT, int MIN_BLOCKS>
__global__ void __launch_bounds__(128, MIN_BLOCKS)
k_vq6_hmma_2d_64x128_cb2(
    const __half* __restrict__ X,
    const uint8_t* __restrict__ Q4,
    const uint8_t* __restrict__ Q2,
    const __half2* __restrict__ DM,
    __half* __restrict__ Y,
    int M,
    int N,
    int K) {
  constexpr int BM = 64;
  constexpr int BN = 128;
  constexpr int NTH = 128;
  constexpr int RB = 4;
  constexpr int CB = 2;

  __shared__ uint4 sm_a[2][4 * BM];
  __shared__ uint4 sm_b[2][4][4 * 32];

  const int m0 = (int)blockIdx.y * BM;
  const int n0 = (int)blockIdx.x * BN;
  if (m0 >= M || n0 >= N) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 1;
  const int wn = warp & 1;
  const int m_warp_off = wm * 32;
  const int rin = (lane & 3) + 4 * (lane >> 4);
  const int lc = 8 * ((lane >> 2) & 3) + rin;
  const int NB = K >> 5;
  const int NG = K >> G_SHIFT;

  float acc[RB][CB][8];
#pragma unroll
  for (int rb = 0; rb < RB; rb++) {
#pragma unroll
    for (int cb = 0; cb < CB; cb++) {
#pragma unroll
      for (int e = 0; e < 8; e++) acc[rb][cb][e] = 0.f;
    }
  }

  uint4 a_reg[2];
  uint4 q4_reg;
  uint2 q2_reg;
  __half2 dm_reg;

  auto prefetch = [&](int bk) {
    const int k0 = bk << 5;
    const int gk = bk >> (G_SHIFT - 5);
#pragma unroll
    for (int p = 0; p < 2; p++) {
      const int u = p * NTH + tid;
      const int r = u >> 2;
      const int jj = u & 3;
      const int g_m = min(m0 + r, M - 1);
      a_reg[p] = ldg16nc(X + (size_t)g_m * K + k0 + (jj << 3));
    }
    // Each of the 128 threads loads 1 full row (32 cols) of BN=128: LDG.128 + LDG.64 + LDG.32!
    const int g_n = min(n0 + tid, N - 1);
    q4_reg = ldg16na(Q4 + (size_t)g_n * (K >> 1) + (bk << 4));
    q2_reg = ldg8na(Q2 + (size_t)g_n * (K >> 2) + (bk << 3));
    dm_reg = __ldg(DM + (size_t)g_n * NG + gk);
  };

  auto commit = [&](int stg) {
#pragma unroll
    for (int p = 0; p < 2; p++) {
      const int u = p * NTH + tid;
      const int r = u >> 2;
      const int jj = u & 3;
      sm_a[stg][jj * BM + swiz_a(r, jj)] = a_reg[p];
    }
    const int w_tile = tid >> 5;
    const int r_loc = tid & 31;
    const __half2 d2 = __low2half2(dm_reg);
    const __half2 m2 = __high2half2(dm_reg);
    sm_b[stg][w_tile][0 * 32 + swiz_b(r_loc, 0)] = unpack_vq6x8_to_h8(q4_reg.x, q2_reg.x & 0xFFFFu, d2, m2);
    sm_b[stg][w_tile][1 * 32 + swiz_b(r_loc, 1)] = unpack_vq6x8_to_h8(q4_reg.y, q2_reg.x >> 16, d2, m2);
    sm_b[stg][w_tile][2 * 32 + swiz_b(r_loc, 2)] = unpack_vq6x8_to_h8(q4_reg.z, q2_reg.y & 0xFFFFu, d2, m2);
    sm_b[stg][w_tile][3 * 32 + swiz_b(r_loc, 3)] = unpack_vq6x8_to_h8(q4_reg.w, q2_reg.y >> 16, d2, m2);
  };

  if (NB > 0) {
    prefetch(0);
    commit(0);
    __syncthreads();

    for (int bk = 0; bk < NB; ++bk) {
      const int cur = bk & 1;
      const int nxt = cur ^ 1;
      if (bk + 1 < NB) prefetch(bk + 1);
      warp_mma_tile_cb<RB, CB, BM>(sm_a[cur], m_warp_off, &sm_b[cur][wn * 2], rin, lc, acc);
      if (bk + 1 < NB) {
        commit(nxt);
        __syncthreads();
      }
    }
  }

  const int q_grp = (lane >> 2) & 3;
  const int r_base = m0 + m_warp_off + ((lane & 1) | ((lane >> 4) << 2));
  const int c_off = (q_grp << 3) | (lane & 2);

  auto write_pair = [&](int gr, int gc, float v0, float v1) {
    if (gr < M && gc < N) {
      __half* yp = Y + (size_t)gr * N + gc;
      if (gc + 1 < N) {
        *reinterpret_cast<__half2*>(yp) = __floats2half2_rn(v0, v1);
      } else {
        yp[0] = __float2half_rn(v0);
      }
    }
  };

#pragma unroll
  for (int rb = 0; rb < RB; rb++) {
    const int gr0 = r_base + rb * 8;
    const int gr2 = gr0 + 2;
#pragma unroll
    for (int cb = 0; cb < CB; cb++) {
      const int c_base = n0 + (wn * 2 + cb) * 32 + c_off;
      write_pair(gr0, c_base + 0, acc[rb][cb][0], acc[rb][cb][1]);
      write_pair(gr2, c_base + 0, acc[rb][cb][2], acc[rb][cb][3]);
      write_pair(gr0, c_base + 4, acc[rb][cb][4], acc[rb][cb][5]);
      write_pair(gr2, c_base + 4, acc[rb][cb][6], acc[rb][cb][7]);
    }
  }
}

// ===========================================================================
// 5. Extended Coalesced BK=128 VQ6, Fused Gated SiLU*Up, WK=8 VQ8, DirectPush
// ===========================================================================
#include "sm70_vq_fused_ext.cuh"

// ===========================================================================
// 6. Host Dispatch Helpers & PyTorch Wrappers
// ===========================================================================
inline int auto_hmma_cfg_vq8(int M, int N, int K) {
  if (K < 512) {
    if (M <= 8) return 0;
    if (M <= 16) return 6;
    if (M <= 32) return 1;
    if (M <= 192) return 3;
    if (M <= 256) return 8;
    return 4;
  }
  if (N <= 512) {
    if (M <= 80) return 0;
    if (M <= 96) return 1;
    return 2;
  }
  if (N >= 16384) {
    if (M > 96 && M <= 128) return 5;
    return 2;
  }
  // Narrow-N wide-K (e.g. Muse-Glimmer qkvg N=2304, K=6656): WK=8 (cfg 9..11) doubles
  // SM occupancy across the 72 N-tiles (+30..49% faster at M=5..32).
  if (N <= 3072 && K >= 4096) {
    if (M <= 8) return 9;
    if (M <= 16) return 10;
    if (M <= 32) return 11;
    if (M <= 96) return 2;
    if (M <= 192) return 3;
    return 5;
  }
  // Wide-N short-K (e.g. Muse-Glimmer o_proj N=6656, K=1024).
  if (N >= 4096 && K <= 2048) {
    if (M <= 8) return 0;
    if (M <= 16) return 1;
    if (M <= 32) return 2;
    if (M <= 48) return 6;
    if (M <= 96) return 3;
    if (M <= 128) return 4;
    return 8;
  }
  if (M <= 8) return 0;
  if (M <= 16) return 1;
  if (M <= 32) return 2;
  if (M <= 96) return (N >= 4096) ? 3 : 2;
  if (M <= 128) {
    if (N >= 4096) return 4;
    return (N >= 2000) ? 3 : 2;
  }
  if (M <= 192) {
    if (N >= 4096) return (K >= 3072) ? 5 : 8;
    return (N >= 2000) ? 3 : 2;
  }
  if (N >= 4096) return (K >= 3072) ? 5 : 8;
  return (N >= 2000) ? 5 : 3;
}

inline int auto_hmma_cfg_vq6(int M, int N, int K) {
  if (K < 512) {
    if (M <= 16) return 1;
    if (M <= 32) return 2;
    if (M <= 192) return 3;
    return 4;
  }
  if (N <= 512) {
    if (M <= 80) return 0;
    if (M <= 96) return 1;
    return 2;
  }
  if (N >= 16384) {
    if (M <= 160) return 2;
    return 5;
  }
  // Coalesced BK=128 VQ6 HMMA (cfg 10..14) eliminates 2.4x HBM sector waste on wide shapes!
  if ((K % 128) == 0 && N >= 8192) {
    if (M <= 8) return 10;
    if (M <= 16) return 11;
    if (M <= 32) return 12;
    if (M <= 48) return 13;
    if (M <= 64) return 14;
    if (M <= 128) return 5;
    return 13;
  }
  if ((K % 128) == 0 && N >= 4096) {
    if (M <= 8) return 10;
    if (M <= 16) return 1;
    if (M <= 32) return 2;
    if (M <= 48) return 13;
    if (M <= 64) return 4;
    if (M <= 96) return 13;
    if (M <= 128) return 14;
    return 5;
  }
  if (M <= 16) return (N >= 8192 && M > 8) ? 6 : 1;
  if (M <= 32) return (N >= 8192) ? 3 : 2;
  if (M <= 64) return (N >= 6144) ? 4 : 3;
  if (M <= 128) {
    if (N >= 8192) return 5;
    if (N >= 6144) return 4;
    return (M <= 96) ? 3 : 4;
  }
  return (N >= 8192) ? 5 : 4;
}

template <int G_SHIFT, int M_FIXED>
void dispatch_vq8_gemv_m(
    const __half* X,
    const int8_t* Q,
    const __half* D,
    __half* Y,
    int N,
    int K,
    int mode,
    cudaStream_t st) {
  if ((mode == 12 || (mode == 0 && K < 512 && (K % 128) == 0)) && (K % 128) == 0) {
    const int grid = (N + 15) / 16;
    k_vq8_gemv_k128<G_SHIFT, M_FIXED><<<grid, 128, 0, st>>>(X, Q, D, Y, N, K);
    return;
  }
  if (K < 512 || (K % 64) != 0) {
    const int grid = (N + 3) / 4;
    k_vq8_gemv_generic<G_SHIFT><<<grid, 128, 0, st>>>(X, Q, D, Y, M_FIXED, N, K);
    return;
  }
  if (mode == 10 || (mode == 0 && N <= 512)) {
    k_vq8_gemv_coop_k<G_SHIFT, M_FIXED, 4><<<N, 128, 0, st>>>(X, Q, D, Y, N, K);
    return;
  }
  int rn = mode;
  if (rn == 0) {
    if constexpr (M_FIXED <= 2) {
      rn = 2;
    } else if constexpr (M_FIXED <= 4) {
      rn = (N >= 2048) ? 4 : 2;
    } else {
      rn = 2;
    }
  }
  if (rn == 1) {
    const int grid = (N + 3) / 4;
    k_vq8_gemv_wide<G_SHIFT, M_FIXED, 1, 4><<<grid, 128, 0, st>>>(X, Q, D, Y, N, K);
  } else if (rn == 2) {
    const int grid = (N + 7) / 8;
    constexpr int mb = (M_FIXED <= 4) ? 4 : 2;
    k_vq8_gemv_wide<G_SHIFT, M_FIXED, 2, mb><<<grid, 128, 0, st>>>(X, Q, D, Y, N, K);
  } else {
    if constexpr (M_FIXED <= 4) {
      const int grid = (N + 15) / 16;
      k_vq8_gemv_wide<G_SHIFT, M_FIXED, 4, 4><<<grid, 128, 0, st>>>(X, Q, D, Y, N, K);
    } else {
      const int grid = (N + 7) / 8;
      k_vq8_gemv_wide<G_SHIFT, M_FIXED, 2, 2><<<grid, 128, 0, st>>>(X, Q, D, Y, N, K);
    }
  }
}

template <int G_SHIFT, int M_FIXED>
void dispatch_vq6_gemv_m(
    const __half* X,
    const uint8_t* Q4,
    const uint8_t* Q2,
    const __half2* DM,
    __half* Y,
    int N,
    int K,
    int mode,
    cudaStream_t st) {
  if ((mode == 12 || (mode == 0 && K < 512 && (K % 128) == 0)) && (K % 128) == 0) {
    const int grid = (N + 15) / 16;
    k_vq6_gemv_k128<G_SHIFT, M_FIXED><<<grid, 128, 0, st>>>(X, Q4, Q2, DM, Y, N, K);
    return;
  }
  if (K < 512 || (K % 64) != 0) {
    const int grid = (N + 3) / 4;
    k_vq6_gemv_generic<G_SHIFT><<<grid, 128, 0, st>>>(X, Q4, Q2, DM, Y, M_FIXED, N, K);
    return;
  }
  if (mode == 10 || (mode == 0 && N <= 512)) {
    k_vq6_gemv_coop_k<G_SHIFT, M_FIXED, 4><<<N, 128, 0, st>>>(X, Q4, Q2, DM, Y, N, K);
    return;
  }
  int rn = mode;
  if (rn == 0) {
    if constexpr (M_FIXED <= 2) {
      rn = 2;
    } else if constexpr (M_FIXED <= 4) {
      rn = (N >= 2048) ? 4 : 2;
    } else {
      rn = 2;
    }
  }
  if (rn == 1) {
    const int grid = (N + 3) / 4;
    k_vq6_gemv_wide<G_SHIFT, M_FIXED, 1, 4><<<grid, 128, 0, st>>>(X, Q4, Q2, DM, Y, N, K);
  } else if (rn == 2) {
    const int grid = (N + 7) / 8;
    constexpr int mb = (M_FIXED <= 4) ? 4 : 2;
    k_vq6_gemv_wide<G_SHIFT, M_FIXED, 2, mb><<<grid, 128, 0, st>>>(X, Q4, Q2, DM, Y, N, K);
  } else {
    if constexpr (M_FIXED <= 4) {
      const int grid = (N + 15) / 16;
      k_vq6_gemv_wide<G_SHIFT, M_FIXED, 4, 4><<<grid, 128, 0, st>>>(X, Q4, Q2, DM, Y, N, K);
    } else {
      const int grid = (N + 7) / 8;
      k_vq6_gemv_wide<G_SHIFT, M_FIXED, 2, 2><<<grid, 128, 0, st>>>(X, Q4, Q2, DM, Y, N, K);
    }
  }
}

template <int G_SHIFT>
void launch_vq8_gemv(
    const __half* Xp, const int8_t* Qp, const __half* Dp, __half* Yp,
    int M, int N, int K, int mode, cudaStream_t st) {
  switch (M) {
    case 1: dispatch_vq8_gemv_m<G_SHIFT, 1>(Xp, Qp, Dp, Yp, N, K, mode, st); return;
    case 2: dispatch_vq8_gemv_m<G_SHIFT, 2>(Xp, Qp, Dp, Yp, N, K, mode, st); return;
    case 3: dispatch_vq8_gemv_m<G_SHIFT, 3>(Xp, Qp, Dp, Yp, N, K, mode, st); return;
    case 4: dispatch_vq8_gemv_m<G_SHIFT, 4>(Xp, Qp, Dp, Yp, N, K, mode, st); return;
    case 5: dispatch_vq8_gemv_m<G_SHIFT, 5>(Xp, Qp, Dp, Yp, N, K, mode, st); return;
    case 6: dispatch_vq8_gemv_m<G_SHIFT, 6>(Xp, Qp, Dp, Yp, N, K, mode, st); return;
    case 7: dispatch_vq8_gemv_m<G_SHIFT, 7>(Xp, Qp, Dp, Yp, N, K, mode, st); return;
    case 8: dispatch_vq8_gemv_m<G_SHIFT, 8>(Xp, Qp, Dp, Yp, N, K, mode, st); return;
    default: {
      const int grid = (N + 3) / 4;
      k_vq8_gemv_generic<G_SHIFT><<<grid, 128, 0, st>>>(Xp, Qp, Dp, Yp, M, N, K);
      return;
    }
  }
}

template <int G_SHIFT>
void launch_vq6_gemv(
    const __half* Xp, const uint8_t* Q4p, const uint8_t* Q2p, const __half2* DMp, __half* Yp,
    int M, int N, int K, int mode, cudaStream_t st) {
  switch (M) {
    case 1: dispatch_vq6_gemv_m<G_SHIFT, 1>(Xp, Q4p, Q2p, DMp, Yp, N, K, mode, st); return;
    case 2: dispatch_vq6_gemv_m<G_SHIFT, 2>(Xp, Q4p, Q2p, DMp, Yp, N, K, mode, st); return;
    case 3: dispatch_vq6_gemv_m<G_SHIFT, 3>(Xp, Q4p, Q2p, DMp, Yp, N, K, mode, st); return;
    case 4: dispatch_vq6_gemv_m<G_SHIFT, 4>(Xp, Q4p, Q2p, DMp, Yp, N, K, mode, st); return;
    case 5: dispatch_vq6_gemv_m<G_SHIFT, 5>(Xp, Q4p, Q2p, DMp, Yp, N, K, mode, st); return;
    case 6: dispatch_vq6_gemv_m<G_SHIFT, 6>(Xp, Q4p, Q2p, DMp, Yp, N, K, mode, st); return;
    case 7: dispatch_vq6_gemv_m<G_SHIFT, 7>(Xp, Q4p, Q2p, DMp, Yp, N, K, mode, st); return;
    case 8: dispatch_vq6_gemv_m<G_SHIFT, 8>(Xp, Q4p, Q2p, DMp, Yp, N, K, mode, st); return;
    default: {
      const int grid = (N + 3) / 4;
      k_vq6_gemv_generic<G_SHIFT><<<grid, 128, 0, st>>>(Xp, Q4p, Q2p, DMp, Yp, M, N, K);
      return;
    }
  }
}

template <int G_SHIFT>
void launch_vq8_hmma(
    const __half* Xp, const int8_t* Qp, const __half* Dp, __half* Yp,
    int M, int N, int K, int cfg, cudaStream_t st) {
  switch (cfg) {
    case 0: {
      dim3 grid((N + 31) / 32, (M + 7) / 8);
      k_vq8_hmma_splitk<G_SHIFT, 8, 4, 4><<<grid, 128, 0, st>>>(Xp, Qp, Dp, Yp, M, N, K);
      return;
    }
    case 1: {
      dim3 grid((N + 31) / 32, (M + 15) / 16);
      k_vq8_hmma_splitk<G_SHIFT, 16, 4, 4><<<grid, 128, 0, st>>>(Xp, Qp, Dp, Yp, M, N, K);
      return;
    }
    case 2: {
      dim3 grid((N + 31) / 32, (M + 31) / 32);
      k_vq8_hmma_splitk<G_SHIFT, 32, 4, 2><<<grid, 128, 0, st>>>(Xp, Qp, Dp, Yp, M, N, K);
      return;
    }
    case 3: {
      dim3 grid((N + 63) / 64, (M + 31) / 32);
      k_vq8_hmma_wn2_wk2<G_SHIFT, 32, 2><<<grid, 128, 0, st>>>(Xp, Qp, Dp, Yp, M, N, K);
      return;
    }
    case 4: {
      dim3 grid((N + 63) / 64, (M + 63) / 64);
      k_vq8_hmma_2d<G_SHIFT, 64, 64, 2, 2, 4><<<grid, 128, 0, st>>>(Xp, Qp, Dp, Yp, M, N, K);
      return;
    }
    case 5: {
      dim3 grid((N + 127) / 128, (M + 63) / 64);
      k_vq8_hmma_2d<G_SHIFT, 64, 128, 2, 4, 2><<<grid, 256, 0, st>>>(Xp, Qp, Dp, Yp, M, N, K);
      return;
    }
    case 6: {
      dim3 grid((N + 63) / 64, (M + 15) / 16);
      k_vq8_hmma_wn2_wk2<G_SHIFT, 16, 4><<<grid, 128, 0, st>>>(Xp, Qp, Dp, Yp, M, N, K);
      return;
    }
    case 7: {
      dim3 grid((N + 63) / 64, (M + 7) / 8);
      k_vq8_hmma_wn2_wk2<G_SHIFT, 8, 4><<<grid, 128, 0, st>>>(Xp, Qp, Dp, Yp, M, N, K);
      return;
    }
    case 8: {
      dim3 grid((N + 127) / 128, (M + 63) / 64);
      k_vq8_hmma_2d_64x128_cb2<G_SHIFT, 2><<<grid, 128, 0, st>>>(Xp, Qp, Dp, Yp, M, N, K);
      return;
    }
    case 9:
    case 10:
    case 11:
      launch_vq8_hmma_wk8<G_SHIFT>(Xp, Qp, Dp, Yp, M, N, K, cfg, st);
      return;
    default:
      TORCH_CHECK(false, "vq8_hmma_gemm: invalid cfg ", cfg);
  }
}

template <int G_SHIFT>
void launch_vq6_hmma(
    const __half* Xp, const uint8_t* Q4p, const uint8_t* Q2p, const __half2* DMp, __half* Yp,
    int M, int N, int K, int cfg, cudaStream_t st) {
  switch (cfg) {
    case 0: {
      dim3 grid((N + 31) / 32, (M + 7) / 8);
      k_vq6_hmma_splitk<G_SHIFT, 8, 4, 4><<<grid, 128, 0, st>>>(Xp, Q4p, Q2p, DMp, Yp, M, N, K);
      return;
    }
    case 1: {
      dim3 grid((N + 31) / 32, (M + 15) / 16);
      k_vq6_hmma_splitk<G_SHIFT, 16, 4, 4><<<grid, 128, 0, st>>>(Xp, Q4p, Q2p, DMp, Yp, M, N, K);
      return;
    }
    case 2: {
      dim3 grid((N + 31) / 32, (M + 31) / 32);
      k_vq6_hmma_splitk<G_SHIFT, 32, 4, 2><<<grid, 128, 0, st>>>(Xp, Q4p, Q2p, DMp, Yp, M, N, K);
      return;
    }
    case 3: {
      dim3 grid((N + 63) / 64, (M + 31) / 32);
      k_vq6_hmma_wn2_wk2<G_SHIFT, 32, 2><<<grid, 128, 0, st>>>(Xp, Q4p, Q2p, DMp, Yp, M, N, K);
      return;
    }
    case 4: {
      dim3 grid((N + 63) / 64, (M + 63) / 64);
      k_vq6_hmma_2d<G_SHIFT, 64, 64, 2, 2, 4><<<grid, 128, 0, st>>>(Xp, Q4p, Q2p, DMp, Yp, M, N, K);
      return;
    }
    case 5: {
      dim3 grid((N + 127) / 128, (M + 63) / 64);
      k_vq6_hmma_2d<G_SHIFT, 64, 128, 2, 4, 2><<<grid, 256, 0, st>>>(Xp, Q4p, Q2p, DMp, Yp, M, N, K);
      return;
    }
    case 6: {
      dim3 grid((N + 63) / 64, (M + 15) / 16);
      k_vq6_hmma_wn2_wk2<G_SHIFT, 16, 4><<<grid, 128, 0, st>>>(Xp, Q4p, Q2p, DMp, Yp, M, N, K);
      return;
    }
    case 7: {
      dim3 grid((N + 63) / 64, (M + 7) / 8);
      k_vq6_hmma_wn2_wk2<G_SHIFT, 8, 4><<<grid, 128, 0, st>>>(Xp, Q4p, Q2p, DMp, Yp, M, N, K);
      return;
    }
    case 8: {
      dim3 grid((N + 127) / 128, (M + 63) / 64);
      k_vq6_hmma_2d_64x128_cb2<G_SHIFT, 2><<<grid, 128, 0, st>>>(Xp, Q4p, Q2p, DMp, Yp, M, N, K);
      return;
    }
    case 10:
    case 11:
    case 12:
    case 13:
    case 14:
      TORCH_CHECK((K % 128) == 0, "vq6_hmma_gemm BK=128 cfg requires K % 128 == 0");
      launch_vq6_hmma_bk128<G_SHIFT>(Xp, Q4p, Q2p, DMp, Yp, M, N, K, cfg, st);
      return;
    default:
      TORCH_CHECK(false, "vq6_hmma_gemm: invalid cfg ", cfg);
  }
}

void pack_u6_to_vq6_out(
    const torch::Tensor& u6,
    torch::Tensor& q4,
    torch::Tensor& q2) {
  TORCH_CHECK(u6.is_cuda() && u6.dtype() == torch::kUInt8 && u6.is_contiguous() && u6.dim() == 2);
  const int64_t N = u6.size(0);
  const int64_t K = u6.size(1);
  TORCH_CHECK(K % 64 == 0, "VQ6 requires K % 64 == 0, got ", K);
  TORCH_CHECK(q4.is_cuda() && q4.dtype() == torch::kUInt8 && q4.is_contiguous() &&
                  q4.sizes() == torch::IntArrayRef({N, K / 2}),
              "q4 shape/dtype mismatch");
  TORCH_CHECK(q2.is_cuda() && q2.dtype() == torch::kUInt8 && q2.is_contiguous() &&
                  q2.sizes() == torch::IntArrayRef({N, K / 4}),
              "q2 shape/dtype mismatch");
  const int64_t total_quads = (N * K) / 4;
  if (total_quads == 0) return;

  const at::cuda::OptionalCUDAGuard guard(u6.device());
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const int64_t grid = std::min<int64_t>((total_quads + 255) / 256, 65535);
  k_pack_u6_to_vq6<<<(unsigned)grid, 256, 0, st>>>(
      u6.data_ptr<uint8_t>(), q4.data_ptr<uint8_t>(), q2.data_ptr<uint8_t>(), total_quads);
}

void vq8_dequant_to_fp16_out(
    const torch::Tensor& q_i8,
    const torch::Tensor& d_f16,
    torch::Tensor& out_fp16,
    int group_size) {
  TORCH_CHECK(q_i8.is_cuda() && q_i8.dtype() == torch::kInt8 && q_i8.is_contiguous() && q_i8.dim() == 2);
  TORCH_CHECK(d_f16.is_cuda() && d_f16.dtype() == torch::kFloat16 && d_f16.is_contiguous() && d_f16.dim() == 2);
  TORCH_CHECK(out_fp16.is_cuda() && out_fp16.dtype() == torch::kFloat16 && out_fp16.is_contiguous() && out_fp16.dim() == 2);
  TORCH_CHECK(group_size == 32 || group_size == 64, "VQ8 group_size must be 32 or 64");
  const int64_t N = q_i8.size(0);
  const int64_t K = q_i8.size(1);
  TORCH_CHECK(K % group_size == 0 && d_f16.size(0) == N && d_f16.size(1) == K / group_size &&
                  out_fp16.size(0) == N && out_fp16.size(1) == K,
              "vq8_dequant_to_fp16 shape mismatch");
  const int64_t total_chunks8 = (N * K) / 8;
  if (total_chunks8 == 0) return;

  const at::cuda::OptionalCUDAGuard guard(q_i8.device());
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const int64_t grid = std::min<int64_t>((total_chunks8 + 255) / 256, 65535);
  if (group_size == 64) {
    k_vq8_dequant_to_fp16<6><<<(unsigned)grid, 256, 0, st>>>(
        q_i8.data_ptr<int8_t>(),
        reinterpret_cast<const __half*>(d_f16.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(out_fp16.data_ptr<at::Half>()),
        total_chunks8);
  } else {
    k_vq8_dequant_to_fp16<5><<<(unsigned)grid, 256, 0, st>>>(
        q_i8.data_ptr<int8_t>(),
        reinterpret_cast<const __half*>(d_f16.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(out_fp16.data_ptr<at::Half>()),
        total_chunks8);
  }
}

void vq6_dequant_to_fp16_out(
    const torch::Tensor& q4,
    const torch::Tensor& q2,
    const torch::Tensor& dm_f16,
    torch::Tensor& out_fp16,
    int group_size) {
  TORCH_CHECK(q4.is_cuda() && q4.dtype() == torch::kUInt8 && q4.is_contiguous() && q4.dim() == 2);
  TORCH_CHECK(q2.is_cuda() && q2.dtype() == torch::kUInt8 && q2.is_contiguous() && q2.dim() == 2);
  TORCH_CHECK(dm_f16.is_cuda() && dm_f16.dtype() == torch::kFloat16 && dm_f16.is_contiguous());
  TORCH_CHECK(out_fp16.is_cuda() && out_fp16.dtype() == torch::kFloat16 && out_fp16.is_contiguous() && out_fp16.dim() == 2);
  TORCH_CHECK(group_size == 32 || group_size == 64, "VQ6 group_size must be 32 or 64");
  const int64_t N = q4.size(0);
  const int64_t K = q4.size(1) * 2;
  TORCH_CHECK(K % 64 == 0 && q2.size(0) == N && q2.size(1) == K / 4 &&
                  dm_f16.numel() == N * (K / group_size) * 2 &&
                  out_fp16.size(0) == N && out_fp16.size(1) == K,
              "vq6_dequant_to_fp16 shape mismatch");
  const int64_t total_chunks8 = (N * K) / 8;
  if (total_chunks8 == 0) return;

  const at::cuda::OptionalCUDAGuard guard(q4.device());
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const int64_t grid = std::min<int64_t>((total_chunks8 + 255) / 256, 65535);
  const __half2* dmp = reinterpret_cast<const __half2*>(dm_f16.data_ptr<at::Half>());
  if (group_size == 64) {
    k_vq6_dequant_to_fp16<6><<<(unsigned)grid, 256, 0, st>>>(
        q4.data_ptr<uint8_t>(), q2.data_ptr<uint8_t>(), dmp,
        reinterpret_cast<__half*>(out_fp16.data_ptr<at::Half>()), total_chunks8);
  } else {
    k_vq6_dequant_to_fp16<5><<<(unsigned)grid, 256, 0, st>>>(
        q4.data_ptr<uint8_t>(), q2.data_ptr<uint8_t>(), dmp,
        reinterpret_cast<__half*>(out_fp16.data_ptr<at::Half>()), total_chunks8);
  }
}

void vq8_embedding_out(
    const torch::Tensor& indices,
    const torch::Tensor& q_i8,
    const torch::Tensor& d_f16,
    torch::Tensor& out_fp16,
    int group_size) {
  TORCH_CHECK(indices.is_cuda() && indices.dtype() == torch::kInt64 && indices.is_contiguous());
  TORCH_CHECK(q_i8.is_cuda() && q_i8.dtype() == torch::kInt8 && q_i8.is_contiguous() && q_i8.dim() == 2);
  TORCH_CHECK(d_f16.is_cuda() && d_f16.dtype() == torch::kFloat16 && d_f16.is_contiguous() && d_f16.dim() == 2);
  TORCH_CHECK(out_fp16.is_cuda() && out_fp16.dtype() == torch::kFloat16 && out_fp16.is_contiguous());
  TORCH_CHECK(group_size == 32 || group_size == 64);
  const int64_t num_tokens = indices.numel();
  const int64_t vocab_size = q_i8.size(0);
  const int64_t H = q_i8.size(1);
  TORCH_CHECK(H % group_size == 0 && d_f16.size(0) == vocab_size && d_f16.size(1) == H / group_size &&
                  out_fp16.numel() == num_tokens * H);
  if (num_tokens == 0) return;

  const at::cuda::OptionalCUDAGuard guard(indices.device());
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const int64_t grid = (num_tokens + 3) / 4;
  if (group_size == 64) {
    k_vq8_embedding<6><<<(unsigned)grid, 128, 0, st>>>(
        indices.data_ptr<int64_t>(), q_i8.data_ptr<int8_t>(),
        reinterpret_cast<const __half*>(d_f16.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(out_fp16.data_ptr<at::Half>()),
        num_tokens, vocab_size, H);
  } else {
    k_vq8_embedding<5><<<(unsigned)grid, 128, 0, st>>>(
        indices.data_ptr<int64_t>(), q_i8.data_ptr<int8_t>(),
        reinterpret_cast<const __half*>(d_f16.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(out_fp16.data_ptr<at::Half>()),
        num_tokens, vocab_size, H);
  }
}

void vq6_embedding_out(
    const torch::Tensor& indices,
    const torch::Tensor& q4,
    const torch::Tensor& q2,
    const torch::Tensor& dm_f16,
    torch::Tensor& out_fp16,
    int group_size) {
  TORCH_CHECK(indices.is_cuda() && indices.dtype() == torch::kInt64 && indices.is_contiguous());
  TORCH_CHECK(q4.is_cuda() && q4.dtype() == torch::kUInt8 && q4.is_contiguous() && q4.dim() == 2);
  TORCH_CHECK(q2.is_cuda() && q2.dtype() == torch::kUInt8 && q2.is_contiguous() && q2.dim() == 2);
  TORCH_CHECK(dm_f16.is_cuda() && dm_f16.dtype() == torch::kFloat16 && dm_f16.is_contiguous());
  TORCH_CHECK(out_fp16.is_cuda() && out_fp16.dtype() == torch::kFloat16 && out_fp16.is_contiguous());
  TORCH_CHECK(group_size == 32 || group_size == 64);
  const int64_t num_tokens = indices.numel();
  const int64_t vocab_size = q4.size(0);
  const int64_t H = q4.size(1) * 2;
  TORCH_CHECK(H % 64 == 0 && q2.size(0) == vocab_size && q2.size(1) == H / 4 &&
                  dm_f16.numel() == vocab_size * (H / group_size) * 2 &&
                  out_fp16.numel() == num_tokens * H);
  if (num_tokens == 0) return;

  const at::cuda::OptionalCUDAGuard guard(indices.device());
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const int64_t grid = (num_tokens + 3) / 4;
  const __half2* dmp = reinterpret_cast<const __half2*>(dm_f16.data_ptr<at::Half>());
  if (group_size == 64) {
    k_vq6_embedding<6><<<(unsigned)grid, 128, 0, st>>>(
        indices.data_ptr<int64_t>(), q4.data_ptr<uint8_t>(), q2.data_ptr<uint8_t>(), dmp,
        reinterpret_cast<__half*>(out_fp16.data_ptr<at::Half>()),
        num_tokens, vocab_size, H);
  } else {
    k_vq6_embedding<5><<<(unsigned)grid, 128, 0, st>>>(
        indices.data_ptr<int64_t>(), q4.data_ptr<uint8_t>(), q2.data_ptr<uint8_t>(), dmp,
        reinterpret_cast<__half*>(out_fp16.data_ptr<at::Half>()),
        num_tokens, vocab_size, H);
  }
}

void vq8_gemv_out(
    const torch::Tensor& x,
    const torch::Tensor& q_i8,
    const torch::Tensor& d_f16,
    torch::Tensor& out,
    int group_size,
    int mode) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kFloat16 && x.is_contiguous() && x.dim() == 2);
  TORCH_CHECK(q_i8.is_cuda() && q_i8.dtype() == torch::kInt8 && q_i8.is_contiguous() && q_i8.dim() == 2);
  TORCH_CHECK(d_f16.is_cuda() && d_f16.dtype() == torch::kFloat16 && d_f16.is_contiguous() && d_f16.dim() == 2);
  TORCH_CHECK(out.is_cuda() && out.dtype() == torch::kFloat16 && out.is_contiguous() && out.dim() == 2);
  TORCH_CHECK(group_size == 32 || group_size == 64);

  const int M = (int)x.size(0);
  const int K = (int)x.size(1);
  const int N = (int)q_i8.size(0);
  TORCH_CHECK(q_i8.size(1) == K && K % group_size == 0 &&
                  d_f16.size(0) == N && d_f16.size(1) == K / group_size &&
                  out.size(0) == M && out.size(1) == N,
              "vq8_gemv shape mismatch");
  if (M == 0 || N == 0) return;

  const at::cuda::OptionalCUDAGuard guard(x.device());
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const __half* Xp = reinterpret_cast<const __half*>(x.data_ptr<at::Half>());
  const int8_t* Qp = q_i8.data_ptr<int8_t>();
  const __half* Dp = reinterpret_cast<const __half*>(d_f16.data_ptr<at::Half>());
  __half* Yp = reinterpret_cast<__half*>(out.data_ptr<at::Half>());

  if (group_size == 64) {
    launch_vq8_gemv<6>(Xp, Qp, Dp, Yp, M, N, K, mode, st);
  } else {
    launch_vq8_gemv<5>(Xp, Qp, Dp, Yp, M, N, K, mode, st);
  }
}

void vq6_gemv_out(
    const torch::Tensor& x,
    const torch::Tensor& q4,
    const torch::Tensor& q2,
    const torch::Tensor& dm_f16,
    torch::Tensor& out,
    int group_size,
    int mode) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kFloat16 && x.is_contiguous() && x.dim() == 2);
  TORCH_CHECK(q4.is_cuda() && q4.dtype() == torch::kUInt8 && q4.is_contiguous() && q4.dim() == 2);
  TORCH_CHECK(q2.is_cuda() && q2.dtype() == torch::kUInt8 && q2.is_contiguous() && q2.dim() == 2);
  TORCH_CHECK(dm_f16.is_cuda() && dm_f16.dtype() == torch::kFloat16 && dm_f16.is_contiguous());
  TORCH_CHECK(out.is_cuda() && out.dtype() == torch::kFloat16 && out.is_contiguous() && out.dim() == 2);
  TORCH_CHECK(group_size == 32 || group_size == 64);

  const int M = (int)x.size(0);
  const int K = (int)x.size(1);
  const int N = (int)q4.size(0);
  TORCH_CHECK(K % 64 == 0 && q4.size(1) == K / 2 &&
                  q2.size(0) == N && q2.size(1) == K / 4 &&
                  dm_f16.numel() == (int64_t)N * (K / group_size) * 2 &&
                  out.size(0) == M && out.size(1) == N,
              "vq6_gemv shape mismatch");
  if (M == 0 || N == 0) return;

  const at::cuda::OptionalCUDAGuard guard(x.device());
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const __half* Xp = reinterpret_cast<const __half*>(x.data_ptr<at::Half>());
  const uint8_t* Q4p = q4.data_ptr<uint8_t>();
  const uint8_t* Q2p = q2.data_ptr<uint8_t>();
  const __half2* DMp = reinterpret_cast<const __half2*>(dm_f16.data_ptr<at::Half>());
  __half* Yp = reinterpret_cast<__half*>(out.data_ptr<at::Half>());

  if (group_size == 64) {
    launch_vq6_gemv<6>(Xp, Q4p, Q2p, DMp, Yp, M, N, K, mode, st);
  } else {
    launch_vq6_gemv<5>(Xp, Q4p, Q2p, DMp, Yp, M, N, K, mode, st);
  }
}

void vq8_hmma_gemm_out(
    const torch::Tensor& x,
    const torch::Tensor& q_i8,
    const torch::Tensor& d_f16,
    torch::Tensor& out,
    int group_size,
    int cfg) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kFloat16 && x.is_contiguous() && x.dim() == 2);
  TORCH_CHECK(q_i8.is_cuda() && q_i8.dtype() == torch::kInt8 && q_i8.is_contiguous() && q_i8.dim() == 2);
  TORCH_CHECK(d_f16.is_cuda() && d_f16.dtype() == torch::kFloat16 && d_f16.is_contiguous() && d_f16.dim() == 2);
  TORCH_CHECK(out.is_cuda() && out.dtype() == torch::kFloat16 && out.is_contiguous() && out.dim() == 2);
  TORCH_CHECK(group_size == 32 || group_size == 64);

  const int M = (int)x.size(0);
  const int K = (int)x.size(1);
  const int N = (int)q_i8.size(0);
  TORCH_CHECK(q_i8.size(1) == K && K % group_size == 0 &&
                  d_f16.size(0) == N && d_f16.size(1) == K / group_size &&
                  out.size(0) == M && out.size(1) == N,
              "vq8_hmma_gemm shape mismatch");
  if (M == 0 || N == 0) return;

  const at::cuda::OptionalCUDAGuard guard(x.device());
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const __half* Xp = reinterpret_cast<const __half*>(x.data_ptr<at::Half>());
  const int8_t* Qp = q_i8.data_ptr<int8_t>();
  const __half* Dp = reinterpret_cast<const __half*>(d_f16.data_ptr<at::Half>());
  __half* Yp = reinterpret_cast<__half*>(out.data_ptr<at::Half>());

  const int sel = (cfg < 0) ? auto_hmma_cfg_vq8(M, N, K) : cfg;
  if (group_size == 64) {
    launch_vq8_hmma<6>(Xp, Qp, Dp, Yp, M, N, K, sel, st);
  } else {
    launch_vq8_hmma<5>(Xp, Qp, Dp, Yp, M, N, K, sel, st);
  }
}

void vq6_hmma_gemm_out(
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

  const int M = (int)x.size(0);
  const int K = (int)x.size(1);
  const int N = (int)q4.size(0);
  TORCH_CHECK(K % 64 == 0 && q4.size(1) == K / 2 &&
                  q2.size(0) == N && q2.size(1) == K / 4 &&
                  dm_f16.numel() == (int64_t)N * (K / group_size) * 2 &&
                  out.size(0) == M && out.size(1) == N,
              "vq6_hmma_gemm shape mismatch");
  if (M == 0 || N == 0) return;

  const at::cuda::OptionalCUDAGuard guard(x.device());
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const __half* Xp = reinterpret_cast<const __half*>(x.data_ptr<at::Half>());
  const uint8_t* Q4p = q4.data_ptr<uint8_t>();
  const uint8_t* Q2p = q2.data_ptr<uint8_t>();
  const __half2* DMp = reinterpret_cast<const __half2*>(dm_f16.data_ptr<at::Half>());
  __half* Yp = reinterpret_cast<__half*>(out.data_ptr<at::Half>());

  const int sel = (cfg < 0) ? auto_hmma_cfg_vq6(M, N, K) : cfg;
  if (group_size == 64) {
    launch_vq6_hmma<6>(Xp, Q4p, Q2p, DMp, Yp, M, N, K, sel, st);
  } else {
    launch_vq6_hmma<5>(Xp, Q4p, Q2p, DMp, Yp, M, N, K, sel, st);
  }
}

void vq8_prefill_gemm_out(
    const torch::Tensor& x,
    const torch::Tensor& q_i8,
    const torch::Tensor& d_f16,
    torch::Tensor& scratch_fp16,
    torch::Tensor& out,
    int group_size,
    int chunk_n) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kFloat16 && x.is_contiguous() && x.dim() == 2);
  TORCH_CHECK(q_i8.is_cuda() && q_i8.dtype() == torch::kInt8 && q_i8.is_contiguous() && q_i8.dim() == 2);
  TORCH_CHECK(d_f16.is_cuda() && d_f16.dtype() == torch::kFloat16 && d_f16.is_contiguous() && d_f16.dim() == 2);
  TORCH_CHECK(scratch_fp16.is_cuda() && scratch_fp16.dtype() == torch::kFloat16 && scratch_fp16.is_contiguous());
  TORCH_CHECK(out.is_cuda() && out.dtype() == torch::kFloat16 && out.is_contiguous() && out.dim() == 2);
  TORCH_CHECK(group_size == 32 || group_size == 64);

  const int M = (int)x.size(0);
  const int K = (int)x.size(1);
  const int N = (int)q_i8.size(0);
  TORCH_CHECK(q_i8.size(1) == K && K % group_size == 0 &&
                  d_f16.size(0) == N && d_f16.size(1) == K / group_size &&
                  out.size(0) == M && out.size(1) == N);
  if (M == 0 || N == 0) return;
  const int cn_max = std::min(N, std::max(1, chunk_n));
  TORCH_CHECK(scratch_fp16.numel() >= (int64_t)cn_max * K, "scratch_fp16 too small");

  const at::cuda::OptionalCUDAGuard guard(x.device());
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();
  const __half* Xp = reinterpret_cast<const __half*>(x.data_ptr<at::Half>());
  const int8_t* Qp = q_i8.data_ptr<int8_t>();
  const __half* Dp = reinterpret_cast<const __half*>(d_f16.data_ptr<at::Half>());
  __half* Wp = reinterpret_cast<__half*>(scratch_fp16.data_ptr<at::Half>());
  __half* Yp = reinterpret_cast<__half*>(out.data_ptr<at::Half>());
  const int64_t ng_k = K / group_size;
  const float alpha = 1.0f;
  const float beta = 0.0f;

  for (int n0 = 0; n0 < N; n0 += cn_max) {
    const int cn = std::min(cn_max, N - n0);
    const int64_t total_chunks8 = ((int64_t)cn * K) / 8;
    const unsigned grid = (unsigned)std::min<int64_t>((total_chunks8 + 255) / 256, 65535);
    if (group_size == 64) {
      k_vq8_dequant_to_fp16<6><<<grid, 256, 0, st>>>(
          Qp + (int64_t)n0 * K, Dp + (int64_t)n0 * ng_k, Wp, total_chunks8);
    } else {
      k_vq8_dequant_to_fp16<5><<<grid, 256, 0, st>>>(
          Qp + (int64_t)n0 * K, Dp + (int64_t)n0 * ng_k, Wp, total_chunks8);
    }
    cublasStatus_t stat = cublasGemmEx(
        handle, CUBLAS_OP_T, CUBLAS_OP_N,
        cn, M, K,
        &alpha,
        Wp, CUDA_R_16F, K,
        Xp, CUDA_R_16F, K,
        &beta,
        Yp + n0, CUDA_R_16F, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    TORCH_CHECK(stat == CUBLAS_STATUS_SUCCESS, "cublasGemmEx failed in vq8_prefill_gemm: ", (int)stat);
  }
}

void vq6_prefill_gemm_out(
    const torch::Tensor& x,
    const torch::Tensor& q4,
    const torch::Tensor& q2,
    const torch::Tensor& dm_f16,
    torch::Tensor& scratch_fp16,
    torch::Tensor& out,
    int group_size,
    int chunk_n) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kFloat16 && x.is_contiguous() && x.dim() == 2);
  TORCH_CHECK(q4.is_cuda() && q4.dtype() == torch::kUInt8 && q4.is_contiguous() && q4.dim() == 2);
  TORCH_CHECK(q2.is_cuda() && q2.dtype() == torch::kUInt8 && q2.is_contiguous() && q2.dim() == 2);
  TORCH_CHECK(dm_f16.is_cuda() && dm_f16.dtype() == torch::kFloat16 && dm_f16.is_contiguous());
  TORCH_CHECK(scratch_fp16.is_cuda() && scratch_fp16.dtype() == torch::kFloat16 && scratch_fp16.is_contiguous());
  TORCH_CHECK(out.is_cuda() && out.dtype() == torch::kFloat16 && out.is_contiguous() && out.dim() == 2);
  TORCH_CHECK(group_size == 32 || group_size == 64);

  const int M = (int)x.size(0);
  const int K = (int)x.size(1);
  const int N = (int)q4.size(0);
  TORCH_CHECK(K % 64 == 0 && q4.size(1) == K / 2 &&
                  q2.size(0) == N && q2.size(1) == K / 4 &&
                  dm_f16.numel() == (int64_t)N * (K / group_size) * 2 &&
                  out.size(0) == M && out.size(1) == N);
  if (M == 0 || N == 0) return;
  const int cn_max = std::min(N, std::max(1, chunk_n));
  TORCH_CHECK(scratch_fp16.numel() >= (int64_t)cn_max * K, "scratch_fp16 too small");

  const at::cuda::OptionalCUDAGuard guard(x.device());
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();
  const __half* Xp = reinterpret_cast<const __half*>(x.data_ptr<at::Half>());
  const uint8_t* Q4p = q4.data_ptr<uint8_t>();
  const uint8_t* Q2p = q2.data_ptr<uint8_t>();
  const __half2* DMp = reinterpret_cast<const __half2*>(dm_f16.data_ptr<at::Half>());
  __half* Wp = reinterpret_cast<__half*>(scratch_fp16.data_ptr<at::Half>());
  __half* Yp = reinterpret_cast<__half*>(out.data_ptr<at::Half>());
  const int64_t ng_k = K / group_size;
  const float alpha = 1.0f;
  const float beta = 0.0f;

  for (int n0 = 0; n0 < N; n0 += cn_max) {
    const int cn = std::min(cn_max, N - n0);
    const int64_t total_chunks8 = ((int64_t)cn * K) / 8;
    const unsigned grid = (unsigned)std::min<int64_t>((total_chunks8 + 255) / 256, 65535);
    if (group_size == 64) {
      k_vq6_dequant_to_fp16<6><<<grid, 256, 0, st>>>(
          Q4p + (int64_t)n0 * (K / 2), Q2p + (int64_t)n0 * (K / 4),
          DMp + (int64_t)n0 * ng_k, Wp, total_chunks8);
    } else {
      k_vq6_dequant_to_fp16<5><<<grid, 256, 0, st>>>(
          Q4p + (int64_t)n0 * (K / 2), Q2p + (int64_t)n0 * (K / 4),
          DMp + (int64_t)n0 * ng_k, Wp, total_chunks8);
    }
    cublasStatus_t stat = cublasGemmEx(
        handle, CUBLAS_OP_T, CUBLAS_OP_N,
        cn, M, K,
        &alpha,
        Wp, CUDA_R_16F, K,
        Xp, CUDA_R_16F, K,
        &beta,
        Yp + n0, CUDA_R_16F, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    TORCH_CHECK(stat == CUBLAS_STATUS_SUCCESS, "cublasGemmEx failed in vq6_prefill_gemm: ", (int)stat);
  }
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("pack_u6_to_vq6", &pack_u6_to_vq6_out,
        "Pack u6 [N, K] uint8 (0..63) -> (q4 [N, K/2], q2 [N, K/4]) uint8");
  m.def("vq8_dequant_to_fp16", &vq8_dequant_to_fp16_out,
        "Coalesced VQ8 (q_i8, d_f16) -> FP16 [N, K]",
        py::arg("q_i8"), py::arg("d_f16"), py::arg("out_fp16"), py::arg("group_size") = 64);
  m.def("vq6_dequant_to_fp16", &vq6_dequant_to_fp16_out,
        "Coalesced VQ6 (q4, q2, dm_f16) -> FP16 [N, K]",
        py::arg("q4"), py::arg("q2"), py::arg("dm_f16"), py::arg("out_fp16"), py::arg("group_size") = 64);
  m.def("vq8_embedding", &vq8_embedding_out,
        "Coalesced VQ8 embedding lookup -> FP16 [M, H]",
        py::arg("indices"), py::arg("q_i8"), py::arg("d_f16"), py::arg("out_fp16"), py::arg("group_size") = 64);
  m.def("vq6_embedding", &vq6_embedding_out,
        "Coalesced VQ6 embedding lookup -> FP16 [M, H]",
        py::arg("indices"), py::arg("q4"), py::arg("q2"), py::arg("dm_f16"), py::arg("out_fp16"), py::arg("group_size") = 64);
  m.def("vq8_gemv", &vq8_gemv_out,
        "Regime A Volta VQ8 GEMV (M=1..8, mode=0 auto)",
        py::arg("x"), py::arg("q_i8"), py::arg("d_f16"), py::arg("out"),
        py::arg("group_size") = 64, py::arg("mode") = 0);
  m.def("vq6_gemv", &vq6_gemv_out,
        "Regime A Volta VQ6 GEMV (M=1..8, mode=0 auto)",
        py::arg("x"), py::arg("q4"), py::arg("q2"), py::arg("dm_f16"), py::arg("out"),
        py::arg("group_size") = 64, py::arg("mode") = 0);
  m.def("vq8_hmma_gemm", &vq8_hmma_gemm_out,
        "Regime B Volta HMMA.884 1-pass VQ8 GEMM (cfg=-1 auto, 0..8 explicit)",
        py::arg("x"), py::arg("q_i8"), py::arg("d_f16"), py::arg("out"),
        py::arg("group_size") = 64, py::arg("cfg") = -1);
  m.def("vq6_hmma_gemm", &vq6_hmma_gemm_out,
        "Regime B Volta HMMA.884 1-pass VQ6 GEMM (cfg=-1 auto, 0..8 explicit)",
        py::arg("x"), py::arg("q4"), py::arg("q2"), py::arg("dm_f16"), py::arg("out"),
        py::arg("group_size") = 64, py::arg("cfg") = -1);
  m.def("vq8_prefill_gemm", &vq8_prefill_gemm_out,
        "Regime C zero-copy chunked VQ8 dequant + cuBLAS GEMM (direct strided store ldc=N)",
        py::arg("x"), py::arg("q_i8"), py::arg("d_f16"), py::arg("scratch_fp16"), py::arg("out"),
        py::arg("group_size") = 64, py::arg("chunk_n") = 2048);
  m.def("vq6_prefill_gemm", &vq6_prefill_gemm_out,
        "Regime C zero-copy chunked VQ6 dequant + cuBLAS GEMM (direct strided store ldc=N)",
        py::arg("x"), py::arg("q4"), py::arg("q2"), py::arg("dm_f16"), py::arg("scratch_fp16"), py::arg("out"),
        py::arg("group_size") = 64, py::arg("chunk_n") = 2048);
  m.def("sm70_silu_and_mul", &sm70_silu_and_mul_out,
        "Native sm_70 vectorized SiLU-and-Mul (zero volta-forever emulation)",
        py::arg("gate_up"), py::arg("out"));
  m.def("vq6_gated_linear", &vq6_gated_linear_out,
        "Fused VQ6 gate_up + SiLU-and-Mul (cfg=-1 auto, -2 GEMV, 0..4 BK=128 HMMA)",
        py::arg("x"), py::arg("q4"), py::arg("q2"), py::arg("dm_f16"), py::arg("out"),
        py::arg("group_size") = 64, py::arg("cfg") = -1);
  m.def("vq6_linear_dp", &vq6_linear_dp_op,
        "VQ6 linear with 1-hop TP4 DirectPush epilogue (H=6656, M<=64)",
        py::arg("x"), py::arg("q4"), py::arg("q2"), py::arg("dm_f16"), py::arg("group_size"),
        py::arg("p0"), py::arg("p1"), py::arg("p2"), py::arg("p3"),
        py::arg("state_ptr"), py::arg("rank"));
  m.def("vq8_linear_dp", &vq8_linear_dp_op,
        "VQ8 linear with 1-hop TP4 DirectPush epilogue (H=6656, M<=64)",
        py::arg("x"), py::arg("q_i8"), py::arg("d_f16"), py::arg("group_size"),
        py::arg("p0"), py::arg("p1"), py::arg("p2"), py::arg("p3"),
        py::arg("state_ptr"), py::arg("rank"));
  m.def("vq8_linear_siggate_dp", &vq8_linear_siggate_dp_op,
        "VQ8 o_proj with fused sigmoid(gate)*attn_out prologue + 1-hop TP4 DirectPush epilogue (H=6656, M<=64)",
        py::arg("attn_out"), py::arg("qkvg"), py::arg("gate_off"),
        py::arg("q_i8"), py::arg("d_f16"), py::arg("group_size"),
        py::arg("p0"), py::arg("p1"), py::arg("p2"), py::arg("p3"),
        py::arg("state_ptr"), py::arg("rank"));
}
