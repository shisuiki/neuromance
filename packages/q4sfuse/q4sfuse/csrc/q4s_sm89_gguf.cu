// SPDX-License-Identifier: Apache-2.0
// q4s_sm89_gguf.cu - Ada Lovelace (sm_89, RTX 4090-48G) GGUF & Disagg-Prefill CUDA kernels.
//
// Provides:
//   1. Fast SM89 GGML Q8_0 (type=8) and Q6_K (type=14) dequantization -> FP16.
//   2. Single-pass fused Q8_0 / Q6_K -> per-row W8A8 INT8 + FP32 scales (for 292-532 TOPS SM89
//      CUTLASS / Triton Tensor Core prefill).
//   3. Single-pass fused Q8_0 / Q6_K -> per-row W8A8 FP8 E4M3FN + FP32 scales.
//   4. CUBLAS_COMPUTE_16F FP16 GEMM (254 TF vs 150 TF CUBLAS_COMPUTE_32F on consumer Ada).
//   5. Bit-exact FP16 QSA K/V -> V100 q4sfuse NVFP4 (hs=148 u8 sub-blocks) + Host-UVA int8/int8
//      (576 B/tok group-32) direct-DMA packer for zero-unpack /dev/shm P -> PP2-D KV handoff.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace {

constexpr int kQTypeQ8_0 = 8;
constexpr int kQTypeQ6_K = 14;
constexpr float kInv2688 = 1.0f / (6.0f * 448.0f);

#define CUBLAS_CHECK(call)                                                               \
  do {                                                                                   \
    cublasStatus_t _st = (call);                                                         \
    TORCH_CHECK(_st == CUBLAS_STATUS_SUCCESS, "q4s_sm89_gguf cuBLAS error: ", (int)_st); \
  } while (0)

__device__ __forceinline__ uint8_t q6k_raw_extract_u6(const uint8_t* sh, int idx) {
  const int h = idx >> 7;
  const int rem = idx & 127;
  const int nib = rem >> 6;
  const int j = rem & 63;
  const int p = rem >> 5;
  const int l = rem & 31;
  const uint8_t lo4 = (sh[h * 64 + j] >> (nib * 4)) & 0x0Fu;
  const uint8_t hi2 = (sh[128 + h * 32 + l] >> (p * 2)) & 0x03u;
  return static_cast<uint8_t>(lo4 | (hi2 << 4));
}

// ---------------------------------------------------------------------------
// 1. Fast Exact GGML Dequantization (Q8_0 & Q6_K -> FP16)
// ---------------------------------------------------------------------------

// 1 warp (32 lanes) per Q8_0 block (34 bytes -> 32 FP16 elements); 8 warps/CTA.
__global__ void __launch_bounds__(256, 4)
k_dequant_q8_0_f16(
    const uint8_t* __restrict__ raw,
    __half* __restrict__ out,
    int64_t total_blocks) {
  const int64_t blk = static_cast<int64_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
  if (blk >= total_blocks) return;
  const int lane = threadIdx.x & 31;
  const uint8_t* src = raw + blk * 34;
  const uint16_t d_bits =
      static_cast<uint16_t>(src[0]) | (static_cast<uint16_t>(src[1]) << 8);
  const float d = __half2float(*reinterpret_cast<const __half*>(&d_bits));
  const int8_t q = static_cast<int8_t>(src[2 + lane]);
  out[blk * 32 + lane] = __float2half_rn(d * static_cast<float>(q));
}

// 1 CTA (256 threads) per Q6_K super-block (210 bytes -> 256 FP16 elements).
__global__ void __launch_bounds__(256, 4)
k_dequant_q6_k_f16(
    const uint8_t* __restrict__ raw,
    __half* __restrict__ out,
    int64_t total_sbs) {
  const int64_t sb = static_cast<int64_t>(blockIdx.x);
  if (sb >= total_sbs) return;
  __shared__ uint8_t sh[210];
  const int tid = threadIdx.x;
  const uint8_t* src = raw + sb * 210;
  if (tid < 210) sh[tid] = src[tid];
  __syncthreads();

  const uint16_t d_bits =
      static_cast<uint16_t>(sh[208]) | (static_cast<uint16_t>(sh[209]) << 8);
  const float d = __half2float(*reinterpret_cast<const __half*>(&d_bits));
  const float sc = static_cast<float>(static_cast<int8_t>(sh[192 + (tid >> 4)]));
  const int q = static_cast<int>(q6k_raw_extract_u6(sh, tid)) - 32;
  out[sb * 256 + tid] = __float2half_rn(d * sc * static_cast<float>(q));
}

// ---------------------------------------------------------------------------
// 2. Single-Pass Fused GGML -> Per-Row INT8 / FP8 E4M3FN (+ FP32 row scale)
// ---------------------------------------------------------------------------

__device__ __forceinline__ float block_reduce_max(float v, float* smem) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
#pragma unroll
  for (int sh = 16; sh >= 1; sh >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, sh));
  }
  if (lane == 0) smem[warp] = v;
  __syncthreads();
  float res = (threadIdx.x < (blockDim.x >> 5)) ? smem[threadIdx.x] : 0.0f;
  if (warp == 0) {
#pragma unroll
    for (int sh = 16; sh >= 1; sh >>= 1) {
      res = fmaxf(res, __shfl_xor_sync(0xFFFFFFFFu, res, sh));
    }
    if (lane == 0) smem[0] = res;
  }
  __syncthreads();
  return smem[0];
}

// 1 CTA (256 threads) per row of Q8_0 [rows, (K/32)*34] -> out [rows, K] (int8 or fp8) + scale [rows].
template <bool IS_FP8>
__global__ void __launch_bounds__(256, 4)
k_q8_0_to_w8(
    const uint8_t* __restrict__ raw,
    uint8_t* __restrict__ out_q,
    float* __restrict__ out_scale,
    int64_t rows,
    int K) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  if (row >= rows) return;
  const int tid = threadIdx.x;
  const int nblk = K >> 5;
  const uint8_t* row_src = raw + row * static_cast<int64_t>(nblk) * 34;

  // Pass 1: exact row amax across all Q8_0 blocks.
  float local_amax = 0.0f;
  for (int k = tid; k < K; k += 256) {
    const int blk = k >> 5;
    const int off = k & 31;
    const uint8_t* bsrc = row_src + blk * 34;
    const uint16_t d_bits =
        static_cast<uint16_t>(bsrc[0]) | (static_cast<uint16_t>(bsrc[1]) << 8);
    const float d = __half2float(*reinterpret_cast<const __half*>(&d_bits));
    const float v = d * static_cast<float>(static_cast<int8_t>(bsrc[2 + off]));
    local_amax = fmaxf(local_amax, fabsf(v));
  }
  __shared__ float s_red[32];
  const float amax = block_reduce_max(local_amax, s_red);

  constexpr float kMaxQ = IS_FP8 ? 448.0f : 127.0f;
  const float scale = (amax > 1e-30f) ? (amax / kMaxQ) : 1.0f;
  const float inv_scale = (amax > 1e-30f) ? (kMaxQ / amax) : 0.0f;
  if (tid == 0) out_scale[row] = scale;

  // Pass 2: quantize and store row contiguous.
  uint8_t* row_dst = out_q + row * static_cast<int64_t>(K);
  for (int k = tid; k < K; k += 256) {
    const int blk = k >> 5;
    const int off = k & 31;
    const uint8_t* bsrc = row_src + blk * 34;
    const uint16_t d_bits =
        static_cast<uint16_t>(bsrc[0]) | (static_cast<uint16_t>(bsrc[1]) << 8);
    const float d = __half2float(*reinterpret_cast<const __half*>(&d_bits));
    const float v = d * static_cast<float>(static_cast<int8_t>(bsrc[2 + off]));
    if constexpr (IS_FP8) {
      const float clamped = fmaxf(-448.0f, fminf(448.0f, v * inv_scale));
      __nv_fp8_e4m3 f8(clamped);
      row_dst[k] = *reinterpret_cast<const uint8_t*>(&f8);
    } else {
      const int qi = __float2int_rn(fmaxf(-127.0f, fminf(127.0f, v * inv_scale)));
      row_dst[k] = static_cast<uint8_t>(static_cast<int8_t>(qi));
    }
  }
}

// 1 CTA (256 threads) per row of Q6_K [rows, (K/256)*210] -> out [rows, K] (int8 or fp8) + scale [rows].
template <bool IS_FP8>
__global__ void __launch_bounds__(256, 4)
k_q6_k_to_w8(
    const uint8_t* __restrict__ raw,
    uint8_t* __restrict__ out_q,
    float* __restrict__ out_scale,
    int64_t rows,
    int K) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  if (row >= rows) return;
  const int tid = threadIdx.x;
  const int nsb = K >> 8;
  const uint8_t* row_src = raw + row * static_cast<int64_t>(nsb) * 210;

  __shared__ uint8_t sh[210];
  __shared__ float s_red[32];

  // Pass 1: row amax.
  float local_amax = 0.0f;
  for (int sb = 0; sb < nsb; ++sb) {
    const uint8_t* bsrc = row_src + sb * 210;
    if (tid < 210) sh[tid] = bsrc[tid];
    __syncthreads();
    const uint16_t d_bits =
        static_cast<uint16_t>(sh[208]) | (static_cast<uint16_t>(sh[209]) << 8);
    const float d = __half2float(*reinterpret_cast<const __half*>(&d_bits));
    const float sc = static_cast<float>(static_cast<int8_t>(sh[192 + (tid >> 4)]));
    const int q = static_cast<int>(q6k_raw_extract_u6(sh, tid)) - 32;
    const float v = d * sc * static_cast<float>(q);
    local_amax = fmaxf(local_amax, fabsf(v));
    __syncthreads();
  }

  const float amax = block_reduce_max(local_amax, s_red);
  constexpr float kMaxQ = IS_FP8 ? 448.0f : 127.0f;
  const float scale = (amax > 1e-30f) ? (amax / kMaxQ) : 1.0f;
  const float inv_scale = (amax > 1e-30f) ? (kMaxQ / amax) : 0.0f;
  if (tid == 0) out_scale[row] = scale;

  // Pass 2: quantize and store.
  uint8_t* row_dst = out_q + row * static_cast<int64_t>(K);
  for (int sb = 0; sb < nsb; ++sb) {
    const uint8_t* bsrc = row_src + sb * 210;
    if (tid < 210) sh[tid] = bsrc[tid];
    __syncthreads();
    const uint16_t d_bits =
        static_cast<uint16_t>(sh[208]) | (static_cast<uint16_t>(sh[209]) << 8);
    const float d = __half2float(*reinterpret_cast<const __half*>(&d_bits));
    const float sc = static_cast<float>(static_cast<int8_t>(sh[192 + (tid >> 4)]));
    const int q = static_cast<int>(q6k_raw_extract_u6(sh, tid)) - 32;
    const float v = d * sc * static_cast<float>(q);
    if constexpr (IS_FP8) {
      const float clamped = fmaxf(-448.0f, fminf(448.0f, v * inv_scale));
      __nv_fp8_e4m3 f8(clamped);
      row_dst[sb * 256 + tid] = *reinterpret_cast<const uint8_t*>(&f8);
    } else {
      const int qi = __float2int_rn(fmaxf(-127.0f, fminf(127.0f, v * inv_scale)));
      row_dst[sb * 256 + tid] = static_cast<uint8_t>(static_cast<int8_t>(qi));
    }
    __syncthreads();
  }
}

// ---------------------------------------------------------------------------
// 3. Bit-Exact QSA FP16 -> V100 q4sfuse NVFP4 (hs=148 u8) + Host-UVA int8/int8 Packer
// ---------------------------------------------------------------------------

__device__ __forceinline__ unsigned f32_to_e2m1(float v) {
  const unsigned sgn = (v < 0.0f) ? 8u : 0u;
  const float a = fabsf(v);
  unsigned m = (a > 0.25f) ? 1u : 0u;
  m += (a >= 0.75f) ? 1u : 0u;
  m += (a > 1.25f) ? 1u : 0u;
  m += (a >= 1.75f) ? 1u : 0u;
  m += (a > 2.50f) ? 1u : 0u;
  m += (a >= 3.50f) ? 1u : 0u;
  m += (a > 5.00f) ? 1u : 0u;
  return sgn | m;
}

__device__ __forceinline__ uint8_t f32_to_e4m3fn_pos(float x) {
  if (!(x > 0.0f)) return 0u;
  const unsigned abs_u = __float_as_uint(x) & 0x7FFFFFFFu;
  if (abs_u >= 0x43E00000u) return 0x7Eu;
  if (abs_u >= 0x3C800000u) {
    const unsigned rounded = abs_u + 0x0007FFFFu + ((abs_u >> 20) & 1u);
    const unsigned code = (rounded - 0x3C000000u) >> 20;
    return static_cast<uint8_t>(code > 0x7Eu ? 0x7Eu : code);
  }
  const float t = __fadd_rn(__uint_as_float(abs_u), 16384.0f);
  return static_cast<uint8_t>(__float_as_uint(t) - 0x46800000u);
}

__device__ __forceinline__ float e4m3fn_to_f32_pos(uint8_t b) {
  const unsigned m = static_cast<unsigned>(b & 0x7Fu);
  const unsigned exp4 = m >> 3;
  const unsigned mant3 = m & 7u;
  if (exp4 == 0u) return static_cast<float>(mant3) * (1.0f / 512.0f);
  return __uint_as_float(((exp4 + 120u) << 23) | (mant3 << 20));
}

// 1 CTA (64 threads = 2 warps: warp 0 = K, warp 1 = V) per (token, kv_head).
// Packs [num_tokens, H_kv, 256] FP16 K & V directly into:
//   - out_kv_u8: [H_kv, num_sub_blocks, 2 * sub_block_size * 148] uint8
//       Inside each sub-block `sb` (64 tokens default):
//         bytes [0, sub_block_size * 144): K nvfp4 [sub_block_size, 144]
//         bytes [sub_block_size * 144, 2 * sub_block_size * 144): V nvfp4 [sub_block_size, 144]
//         bytes [2 * sub_block_size * 144, 2 * sub_block_size * 148): gscale [sub_block_size, 2] f32
//   - out_host_int8 (optional, may be null): [H_kv, num_tokens, 576] uint8
//       Inside each token: bytes [0, 288) = K group-32 int8+8xf32, bytes [288, 576) = V group-32 int8+8xf32.
__global__ void __launch_bounds__(64)
k_pack_qsa_to_v100(
    const __half* __restrict__ k_ptr,
    int64_t k_s0,
    int64_t k_s1,
    const __half* __restrict__ v_ptr,
    int64_t v_s0,
    int64_t v_s1,
    uint8_t* __restrict__ out_kv_u8,
    uint8_t* __restrict__ out_host_int8,
    int num_tokens,
    int num_kv_heads,
    int sub_block_size) {
  const int tok = blockIdx.x;
  const int h = blockIdx.y;
  if (tok >= num_tokens || h >= num_kv_heads) return;

  const int warp = threadIdx.x >> 5;  // 0 = K, 1 = V
  const int lane = threadIdx.x & 31;  // 8 elements per lane -> dims [lane*8 .. lane*8+7]

  const __half* src = (warp == 0)
      ? (k_ptr + static_cast<int64_t>(tok) * k_s0 + static_cast<int64_t>(h) * k_s1)
      : (v_ptr + static_cast<int64_t>(tok) * v_s0 + static_cast<int64_t>(h) * v_s1);

  const uint4 raw_h = *reinterpret_cast<const uint4*>(src + lane * 8);
  const __half2* h2 = reinterpret_cast<const __half2*>(&raw_h);
  float f[8];
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const float2 p = __half22float2(h2[e]);
    f[2 * e] = p.x;
    f[2 * e + 1] = p.y;
  }

  // --- 1. OCP NVFP4 (exact match to q4s_qsa_nvfp4.cu::quant_vec256_warp) ---
  float local_amax = 0.0f;
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const float a = fabsf(f[e]);
    local_amax = fmaxf(local_amax, isfinite(a) ? a : 0.0f);
  }
  const float group_amax = fmaxf(local_amax, __shfl_xor_sync(0xFFFFFFFFu, local_amax, 1));
  float token_amax = group_amax;
#pragma unroll
  for (int sh = 2; sh <= 16; sh <<= 1) {
    token_amax = fmaxf(token_amax, __shfl_xor_sync(0xFFFFFFFFu, token_amax, sh));
  }

  float gscale = 1.0f;
  uint8_t s_g_u8 = 0u;
  uint32_t packed = 0u;
  if (token_amax > 0.0f) {
    gscale = token_amax * kInv2688;
    const float inv_gscale_6 = 448.0f / token_amax;
    s_g_u8 = f32_to_e4m3fn_pos(group_amax * inv_gscale_6);
    const float s_g_q = e4m3fn_to_f32_pos(s_g_u8);
    const float inv_eff = (s_g_q > 0.0f) ? (1.0f / (s_g_q * gscale)) : 0.0f;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float val = isfinite(f[e]) ? f[e] : 0.0f;
      packed |= (f32_to_e2m1(val * inv_eff) << (e * 4));
    }
  }

  const int num_sb = (num_tokens + sub_block_size - 1) / sub_block_size;
  const int sb = tok / sub_block_size;
  const int sb_off = tok - sb * sub_block_size;
  const int64_t sb_bytes = static_cast<int64_t>(2) * sub_block_size * 148;
  uint8_t* sb_base = out_kv_u8 + (static_cast<int64_t>(h) * num_sb + sb) * sb_bytes;
  uint8_t* dst_144 =
      sb_base + (static_cast<int64_t>(warp) * sub_block_size + sb_off) * 144;
  float* dst_gs = reinterpret_cast<float*>(
      sb_base + static_cast<int64_t>(2) * sub_block_size * 144) + sb_off * 2 + warp;

  reinterpret_cast<uint32_t*>(dst_144)[lane] = packed;
  if ((lane & 1) == 0) dst_144[128 + (lane >> 1)] = s_g_u8;
  if (lane == 0) *dst_gs = gscale;

  // --- 2. Host-UVA group-32 INT8 refine slab (exact match to store_host_plane_f32<INT8>) ---
  if (out_host_int8 != nullptr) {
    float g32_amax = local_amax;
    g32_amax = fmaxf(g32_amax, __shfl_xor_sync(0xFFFFFFFFu, g32_amax, 1));
    g32_amax = fmaxf(g32_amax, __shfl_xor_sync(0xFFFFFFFFu, g32_amax, 2));
    const float sc = g32_amax * (1.0f / 127.0f);
    const float inv_sc = (sc > 1e-30f) ? __fdiv_rn(1.0f, sc) : 0.0f;
    uint32_t q_lo = 0u, q_hi = 0u;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int q0 = __float2int_rn(fmaxf(-127.0f, fminf(127.0f, f[e] * inv_sc)));
      const int q1 = __float2int_rn(fmaxf(-127.0f, fminf(127.0f, f[e + 4] * inv_sc)));
      q_lo |= (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0))) << (8 * e));
      q_hi |= (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << (8 * e));
    }
    uint8_t* h_dst = out_host_int8
        + (static_cast<int64_t>(h) * num_tokens + tok) * 576
        + warp * 288;
    *reinterpret_cast<uint2*>(h_dst + lane * 8) = make_uint2(q_lo, q_hi);
    const float gsc = __shfl_sync(0xFFFFFFFFu, sc, (lane & 7) * 4);
    if (lane < 8) {
      reinterpret_cast<float*>(h_dst + 256)[lane] = gsc;
    }
  }
}

}  // namespace

// ---------------------------------------------------------------------------
// Python / Torch Bindings
// ---------------------------------------------------------------------------

void sm89_dequant_gguf(torch::Tensor raw_u8, int64_t qtype, torch::Tensor out_fp16) {
  TORCH_CHECK(raw_u8.is_cuda() && out_fp16.is_cuda(), "sm89_dequant_gguf requires CUDA tensors");
  TORCH_CHECK(raw_u8.is_contiguous() && out_fp16.is_contiguous(), "contiguous tensors required");
  TORCH_CHECK(raw_u8.scalar_type() == torch::kUInt8 && out_fp16.scalar_type() == torch::kFloat16);
  const int64_t numel = out_fp16.numel();
  if (numel == 0) return;

  const at::cuda::CUDAGuard guard(raw_u8.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  if (qtype == kQTypeQ8_0) {
    TORCH_CHECK(numel % 32 == 0, "Q8_0 numel must be divisible by 32");
    const int64_t nblk = numel / 32;
    TORCH_CHECK(raw_u8.numel() == nblk * 34, "Q8_0 byte size mismatch");
    const int grid = static_cast<int>((nblk + 7) / 8);
    k_dequant_q8_0_f16<<<grid, 256, 0, stream>>>(
        raw_u8.data_ptr<uint8_t>(),
        reinterpret_cast<__half*>(out_fp16.data_ptr<at::Half>()),
        nblk);
  } else if (qtype == kQTypeQ6_K) {
    TORCH_CHECK(numel % 256 == 0, "Q6_K numel must be divisible by 256");
    const int64_t nsb = numel / 256;
    TORCH_CHECK(raw_u8.numel() == nsb * 210, "Q6_K byte size mismatch");
    k_dequant_q6_k_f16<<<static_cast<int>(nsb), 256, 0, stream>>>(
        raw_u8.data_ptr<uint8_t>(),
        reinterpret_cast<__half*>(out_fp16.data_ptr<at::Half>()),
        nsb);
  } else {
    TORCH_CHECK(false, "sm89_dequant_gguf: unsupported qtype ", qtype);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::tuple<torch::Tensor, torch::Tensor> sm89_gguf_to_w8(
    torch::Tensor raw_u8,
    int64_t qtype,
    int64_t K,
    bool is_fp8) {
  TORCH_CHECK(raw_u8.is_cuda() && raw_u8.is_contiguous() && raw_u8.scalar_type() == torch::kUInt8);
  const int64_t row_bytes = raw_u8.size(-1);
  const int64_t rows = raw_u8.numel() / row_bytes;

  auto out_shape = raw_u8.sizes().vec();
  out_shape.back() = K;
  auto scale_shape = raw_u8.sizes().vec();
  scale_shape.pop_back();

  auto opts_q = raw_u8.options().dtype(is_fp8 ? torch::kFloat8_e4m3fn : torch::kInt8);
  auto opts_s = raw_u8.options().dtype(torch::kFloat32);
  torch::Tensor out_q = torch::empty(out_shape, opts_q);
  torch::Tensor out_scale = torch::empty(scale_shape, opts_s);
  if (rows == 0) return {out_q, out_scale};

  const at::cuda::CUDAGuard guard(raw_u8.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  uint8_t* dst_ptr = reinterpret_cast<uint8_t*>(out_q.data_ptr());

  if (qtype == kQTypeQ8_0) {
    TORCH_CHECK(K % 32 == 0 && row_bytes == (K / 32) * 34, "Q8_0 row_bytes/K mismatch");
    if (is_fp8) {
      k_q8_0_to_w8<true><<<static_cast<int>(rows), 256, 0, stream>>>(
          raw_u8.data_ptr<uint8_t>(), dst_ptr, out_scale.data_ptr<float>(), rows, static_cast<int>(K));
    } else {
      k_q8_0_to_w8<false><<<static_cast<int>(rows), 256, 0, stream>>>(
          raw_u8.data_ptr<uint8_t>(), dst_ptr, out_scale.data_ptr<float>(), rows, static_cast<int>(K));
    }
  } else if (qtype == kQTypeQ6_K) {
    TORCH_CHECK(K % 256 == 0 && row_bytes == (K / 256) * 210, "Q6_K row_bytes/K mismatch");
    if (is_fp8) {
      k_q6_k_to_w8<true><<<static_cast<int>(rows), 256, 0, stream>>>(
          raw_u8.data_ptr<uint8_t>(), dst_ptr, out_scale.data_ptr<float>(), rows, static_cast<int>(K));
    } else {
      k_q6_k_to_w8<false><<<static_cast<int>(rows), 256, 0, stream>>>(
          raw_u8.data_ptr<uint8_t>(), dst_ptr, out_scale.data_ptr<float>(), rows, static_cast<int>(K));
    }
  } else {
    TORCH_CHECK(false, "sm89_gguf_to_w8: unsupported qtype ", qtype);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {out_q, out_scale};
}

// Fast SM89 FP16 GEMM with CUBLAS_COMPUTE_16F (254 TF on RTX 4090 vs 150 TF CUBLAS_COMPUTE_32F).
// Computes C [M, N] = A [M, K] @ B [N, K]^T (all row-major contiguous FP16).
torch::Tensor sm89_gemm_fp16_acc16(torch::Tensor a, torch::Tensor b_nk) {
  TORCH_CHECK(a.is_cuda() && b_nk.is_cuda() && a.scalar_type() == torch::kFloat16 &&
              b_nk.scalar_type() == torch::kFloat16);
  auto a_c = a.is_contiguous() ? a : a.contiguous();
  auto b_c = b_nk.is_contiguous() ? b_nk : b_nk.contiguous();
  TORCH_CHECK(a_c.dim() == 2 && b_c.dim() == 2 && a_c.size(1) == b_c.size(1));
  const int M = static_cast<int>(a_c.size(0));
  const int K = static_cast<int>(a_c.size(1));
  const int N = static_cast<int>(b_c.size(0));
  torch::Tensor out = torch::empty({M, N}, a_c.options());
  if (M == 0 || N == 0) return out;

  const at::cuda::CUDAGuard guard(a_c.device());
  cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();
  const __half alpha = __float2half(1.0f);
  const __half beta = __float2half(0.0f);
  // Row-major C[M,N] = A[M,K] @ B[N,K]^T  <=>  Col-major C^T[N,M] = B^T[N,K]^T @ A^T[K,M]
  CUBLAS_CHECK(cublasGemmEx(
      handle,
      CUBLAS_OP_T,
      CUBLAS_OP_N,
      N,
      M,
      K,
      &alpha,
      b_c.data_ptr<at::Half>(),
      CUDA_R_16F,
      K,
      a_c.data_ptr<at::Half>(),
      CUDA_R_16F,
      K,
      &beta,
      out.data_ptr<at::Half>(),
      CUDA_R_16F,
      N,
      CUBLAS_COMPUTE_16F,
      CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  return out;
}

void sm89_pack_qsa_block_to_v100(
    torch::Tensor k_fp16,
    torch::Tensor v_fp16,
    int64_t sub_block_size,
    torch::Tensor out_kv_u8,
    c10::optional<torch::Tensor> out_host_int8) {
  TORCH_CHECK(k_fp16.is_cuda() && v_fp16.is_cuda() && out_kv_u8.is_cuda());
  TORCH_CHECK(k_fp16.scalar_type() == torch::kFloat16 && v_fp16.scalar_type() == torch::kFloat16);
  TORCH_CHECK(k_fp16.dim() == 3 && v_fp16.dim() == 3 && k_fp16.sizes() == v_fp16.sizes());
  TORCH_CHECK(k_fp16.size(2) == 256 && k_fp16.stride(2) == 1 && v_fp16.stride(2) == 1);
  const int num_tokens = static_cast<int>(k_fp16.size(0));
  const int num_kv_heads = static_cast<int>(k_fp16.size(1));
  const int sb_size = static_cast<int>(sub_block_size);
  TORCH_CHECK(sb_size > 0 && (num_tokens % sb_size) == 0);
  const int num_sb = num_tokens / sb_size;
  TORCH_CHECK(out_kv_u8.is_contiguous() && out_kv_u8.scalar_type() == torch::kUInt8);
  TORCH_CHECK(out_kv_u8.numel() == static_cast<int64_t>(num_kv_heads) * num_sb * 2 * sb_size * 148);

  uint8_t* host_ptr = nullptr;
  if (out_host_int8.has_value() && out_host_int8.value().defined()) {
    const auto& hi = out_host_int8.value();
    TORCH_CHECK(hi.is_cuda() && hi.is_contiguous() && hi.scalar_type() == torch::kUInt8);
    TORCH_CHECK(hi.numel() == static_cast<int64_t>(num_kv_heads) * num_tokens * 576);
    host_ptr = hi.data_ptr<uint8_t>();
  }
  if (num_tokens == 0) return;

  const at::cuda::CUDAGuard guard(k_fp16.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  dim3 grid(num_tokens, num_kv_heads, 1);
  k_pack_qsa_to_v100<<<grid, 64, 0, stream>>>(
      reinterpret_cast<const __half*>(k_fp16.data_ptr<at::Half>()),
      k_fp16.stride(0),
      k_fp16.stride(1),
      reinterpret_cast<const __half*>(v_fp16.data_ptr<at::Half>()),
      v_fp16.stride(0),
      v_fp16.stride(1),
      out_kv_u8.data_ptr<uint8_t>(),
      host_ptr,
      num_tokens,
      num_kv_heads,
      sb_size);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ---------------------------------------------------------------------------
// 4. SM89 Grouped-Row QSA Exact Block-Union Builder (G <= 8 consecutive rows)
// ---------------------------------------------------------------------------
// Groups up to 8 consecutive same-request query rows into a deduplicated list
// of compressed block IDs plus an 8-bit per-row membership mask, enabling
// 8x HBM KV load reduction and full 64x32 SM89 Tensor Core HMMA in QSA prefill.

constexpr int kUnionHtSize = 4096;  // power of 2; max 8 * 512 = 4096 blocks (usually ~600-1200)
constexpr int kUnionHtMask = kUnionHtSize - 1;

__global__ void __launch_bounds__(256)
k_build_qsa_block_union(
    const int32_t* __restrict__ indices,      // [T, B_TOPK]
    const int64_t* __restrict__ positions,    // [T]
    const int32_t* __restrict__ group_starts, // [G] start row of each group
    const int32_t* __restrict__ group_lens,   // [G] number of rows in group (1..8)
    int32_t* __restrict__ out_blocks,         // [G, max_union]
    uint8_t* __restrict__ out_masks,          // [G, max_union]
    int32_t* __restrict__ out_counts,         // [G]
    int b_topk,
    int compress_ratio,
    int max_union) {
  const int gid = blockIdx.x;
  const int tid = threadIdx.x;
  const int r0 = group_starts[gid];
  const int glen = group_lens[gid];

  __shared__ int32_t ht_key[kUnionHtSize];
  __shared__ uint32_t ht_mask[kUnionHtSize];
  __shared__ int32_t s_count;

  for (int i = tid; i < kUnionHtSize; i += 256) {
    ht_key[i] = -1;
    ht_mask[i] = 0u;
  }
  if (tid == 0) s_count = 0;
  __syncthreads();

  // Insert every valid selected complete block AND (if seq_len % compress_ratio != 0)
  // the open-group tail block `visible = (pos + 1) / compress_ratio`. Combined with the
  // kernel's `tok <= pos_g` causal check, this matches `qsa_selected_tokens` 100% exactly
  // with zero separate tail loop.
  auto insert_blk = [&](int32_t blk, uint32_t bit) {
    uint32_t slot = (static_cast<uint32_t>(blk) * 2654435761u) & kUnionHtMask;
    while (true) {
      const int32_t cur = ht_key[slot];
      if (cur == blk) {
        atomicOr(&ht_mask[slot], bit);
        return;
      }
      if (cur == -1) {
        const int32_t prev = atomicCAS(&ht_key[slot], -1, blk);
        if (prev == -1 || prev == blk) {
          atomicOr(&ht_mask[slot], bit);
          return;
        }
      }
      slot = (slot + 1u) & kUnionHtMask;
    }
  };

  const int total_items = glen * b_topk;
  for (int idx = tid; idx < total_items; idx += 256) {
    const int g = idx / b_topk;
    const int j = idx - g * b_topk;
    const int row = r0 + g;
    const int64_t seq_len = positions[row] + 1;
    if (seq_len <= 0) continue;
    const int visible = static_cast<int>(seq_len / compress_ratio);
    const int max_j = (visible < b_topk) ? visible : b_topk;
    if (j >= max_j) continue;
    const int32_t blk = indices[static_cast<int64_t>(row) * b_topk + j];
    if (blk < 0) continue;
    insert_blk(blk, 1u << g);
  }
  if (tid < glen) {
    const int64_t seq_len = positions[r0 + tid] + 1;
    if (seq_len > 0 && (seq_len % compress_ratio) != 0) {
      const int32_t tail_blk = static_cast<int32_t>(seq_len / compress_ratio);
      insert_blk(tail_blk, 1u << tid);
    }
  }
  __syncthreads();

  // Compact occupied slots into contiguous [0 .. count) output arrays.
  int32_t* dst_blk = out_blocks + static_cast<int64_t>(gid) * max_union;
  uint8_t* dst_msk = out_masks + static_cast<int64_t>(gid) * max_union;
  for (int i = tid; i < kUnionHtSize; i += 256) {
    const int32_t key = ht_key[i];
    if (key != -1) {
      const int pos_out = atomicAdd(&s_count, 1);
      if (pos_out < max_union) {
        dst_blk[pos_out] = key;
        dst_msk[pos_out] = static_cast<uint8_t>(ht_mask[i] & 0xFFu);
      }
    }
  }
  __syncthreads();

  if (tid == 0) {
    out_counts[gid] = (s_count <= max_union) ? s_count : max_union;
  }
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> sm89_build_qsa_block_union(
    torch::Tensor indices,
    torch::Tensor positions,
    torch::Tensor group_starts,
    torch::Tensor group_lens,
    int64_t compress_ratio,
    int64_t max_union) {
  TORCH_CHECK(indices.is_cuda() && indices.is_contiguous() && indices.scalar_type() == torch::kInt32);
  TORCH_CHECK(positions.is_cuda() && positions.is_contiguous() && positions.scalar_type() == torch::kInt64);
  TORCH_CHECK(group_starts.is_cuda() && group_starts.is_contiguous() && group_starts.scalar_type() == torch::kInt32);
  TORCH_CHECK(group_lens.is_cuda() && group_lens.is_contiguous() && group_lens.scalar_type() == torch::kInt32);
  const int num_groups = static_cast<int>(group_starts.size(0));
  const int b_topk = static_cast<int>(indices.size(1));
  const int mu = static_cast<int>(max_union);
  TORCH_CHECK(mu > 0 && mu <= kUnionHtSize);

  auto opts_i32 = indices.options();
  auto opts_u8 = indices.options().dtype(torch::kUInt8);
  torch::Tensor out_blocks = torch::empty({num_groups, mu}, opts_i32);
  torch::Tensor out_masks = torch::empty({num_groups, mu}, opts_u8);
  torch::Tensor out_counts = torch::empty({num_groups}, opts_i32);
  if (num_groups == 0) return {out_blocks, out_masks, out_counts};

  const at::cuda::CUDAGuard guard(indices.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  k_build_qsa_block_union<<<num_groups, 256, 0, stream>>>(
      indices.data_ptr<int32_t>(),
      positions.data_ptr<int64_t>(),
      group_starts.data_ptr<int32_t>(),
      group_lens.data_ptr<int32_t>(),
      out_blocks.data_ptr<int32_t>(),
      out_masks.data_ptr<uint8_t>(),
      out_counts.data_ptr<int32_t>(),
      b_topk,
      static_cast<int>(compress_ratio),
      mu);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {out_blocks, out_masks, out_counts};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("sm89_dequant_gguf", &sm89_dequant_gguf, "SM89 exact GGML Q8_0/Q6_K -> FP16 dequant");
  m.def("sm89_gguf_to_w8", &sm89_gguf_to_w8, "SM89 single-pass GGML Q8_0/Q6_K -> per-row INT8/FP8 + scales");
  m.def("sm89_gemm_fp16_acc16", &sm89_gemm_fp16_acc16, "SM89 CUBLAS_COMPUTE_16F FP16 GEMM");
  m.def("sm89_pack_qsa_block_to_v100", &sm89_pack_qsa_block_to_v100, "SM89 FP16 QSA -> V100 NVFP4 + int8/int8 packer");
  m.def("sm89_build_qsa_block_union", &sm89_build_qsa_block_union, "SM89 grouped-row QSA exact block-union builder");
}
