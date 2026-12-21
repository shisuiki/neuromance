// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Volta (sm_70) high-throughput D=256 causal GQA prefill attention kernel.
// Uses cuBLAS FP16 Tensor Core (HMMA, FP32 accum) GEMMs for QK^T and P_norm@V
// with a 1-pass register-cached FP32 online softmax (bq=512, bn=2048 -> 8
// floats/thread, 256 threads/row).
// - Row-normalized P_norm (sum=1) makes P_norm@V a convex combination of V,
//   guaranteeing zero FP16 PV output overflow while hitting Volta's fastest
//   FP16-output HMMA GEMM path.
// - FP32 running (m, l, O_acc) preserves full FlashAttention numerical accuracy.
// - Zero-copy fast path for H_kv == 1 (e.g. Qwen3.8-27B TP4: H_q=6, H_kv=1).

#include <algorithm>
#include <cmath>
#include <cstdint>

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <torch/library.h>
#include <torch/types.h>

namespace neuromance_sm70_d256 {

static constexpr int kHeadDim = 256;
static constexpr int kThreads = 256;
static constexpr int kElemsPerThread = 8;
static constexpr int kMaxTileN = kThreads * kElemsPerThread;  // 2048

template <bool kFirstTile, bool kIsCausal>
__global__ void d256_online_softmax_inplace_kernel(
    __half* __restrict__ sp_mat,  // [M_blk, tile_n] in-place S(fp16) -> P_norm(fp16)
    float* __restrict__ row_m,    // [M_blk]
    float* __restrict__ row_l,    // [M_blk]
    float* __restrict__ row_wold, // [M_blk]
    float* __restrict__ row_wcur, // [M_blk]
    int M_blk,
    int tile_n,
    int g_ratio) {
  const int r = blockIdx.x;
  if (r >= M_blk) return;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int n_valid = kIsCausal ? ((r / g_ratio) + 1) : tile_n;

  __half* row_ptr = sp_mat + static_cast<int64_t>(r) * tile_n;

  // Single read of S_fp16 into registers (up to 8 floats/thread).
  float vals[kElemsPerThread];
  float local_max = -CUDART_INF_F;
#pragma unroll
  for (int i = 0; i < kElemsPerThread; ++i) {
    const int j = tid + i * kThreads;
    if (j < n_valid) {
      const float v = __half2float(row_ptr[j]);
      vals[i] = v;
      local_max = fmaxf(local_max, v);
    } else {
      vals[i] = -CUDART_INF_F;
    }
  }

#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffff, local_max, off));
  }
  __shared__ float smem[8];
  if (lane == 0) smem[warp] = local_max;
  __syncthreads();

  float tile_max = (tid < 8) ? smem[tid] : -CUDART_INF_F;
  if (warp == 0) {
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      tile_max = fmaxf(tile_max, __shfl_xor_sync(0xffffffff, tile_max, off));
    }
    if (lane == 0) smem[0] = tile_max;
  }
  __syncthreads();
  tile_max = smem[0];

  // Compute exp(vals - tile_max) in registers and sum.
  float exps[kElemsPerThread];
  float local_sum = 0.0f;
#pragma unroll
  for (int i = 0; i < kElemsPerThread; ++i) {
    const int j = tid + i * kThreads;
    if (j < n_valid) {
      const float p = __expf(vals[i] - tile_max);
      exps[i] = p;
      local_sum += p;
    } else {
      exps[i] = 0.0f;
    }
  }

#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    local_sum += __shfl_xor_sync(0xffffffff, local_sum, off);
  }
  if (lane == 0) smem[warp] = local_sum;
  __syncthreads();

  float tile_sum = (tid < 8) ? smem[tid] : 0.0f;
  if (warp == 0) {
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      tile_sum += __shfl_xor_sync(0xffffffff, tile_sum, off);
    }
    if (lane == 0) smem[0] = tile_sum;
  }
  __syncthreads();
  tile_sum = smem[0];
  const float inv_tile_sum = (tile_sum > 0.0f) ? (1.0f / tile_sum) : 0.0f;

  // Write row-normalized P_norm (sum == 1.0) in-place into sp_mat.
#pragma unroll
  for (int i = 0; i < kElemsPerThread; ++i) {
    const int j = tid + i * kThreads;
    if (j < tile_n) {
      row_ptr[j] =
          (j < n_valid) ? __float2half_rn(exps[i] * inv_tile_sum) : __float2half(0.0f);
    }
  }

  if (tid == 0) {
    if constexpr (kFirstTile) {
      row_m[r] = tile_max;
      row_l[r] = tile_sum;
      row_wold[r] = 0.0f;
      row_wcur[r] = tile_sum;
    } else {
      const float m_old = row_m[r];
      const float m_new = fmaxf(m_old, tile_max);
      const float w_old = __expf(m_old - m_new);
      const float w_cur = __expf(tile_max - m_new) * tile_sum;
      row_m[r] = m_new;
      row_l[r] = row_l[r] * w_old + w_cur;
      row_wold[r] = w_old;
      row_wcur[r] = w_cur;
    }
  }
}

template <bool kFirstTile>
__global__ void d256_accum_tile_kernel(
    const __half* __restrict__ o_tile,  // [M_blk, 256]
    const float* __restrict__ row_wold, // [M_blk]
    const float* __restrict__ row_wcur, // [M_blk]
    float* __restrict__ o_acc,          // [M_blk, 256]
    int M_blk) {
  const int r = blockIdx.x;
  if (r >= M_blk) return;
  const int tid = threadIdx.x;
  const int64_t idx = static_cast<int64_t>(r) * kHeadDim + tid;
  const float ot = __half2float(o_tile[idx]);
  if constexpr (kFirstTile) {
    o_acc[idx] = row_wcur[r] * ot;
  } else {
    o_acc[idx] = o_acc[idx] * row_wold[r] + row_wcur[r] * ot;
  }
}

__global__ void d256_finalize_kernel(
    const float* __restrict__ o_acc,
    const float* __restrict__ row_l,
    __half* __restrict__ out,
    int M_blk) {
  const int r = blockIdx.x;
  if (r >= M_blk) return;
  const int tid = threadIdx.x;
  const float l = row_l[r];
  const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
  const int64_t idx = static_cast<int64_t>(r) * kHeadDim + tid;
  out[idx] = __float2half_rn(o_acc[idx] * inv_l);
}

static void launch_single_kv_head(
    cublasHandle_t handle,
    cudaStream_t stream,
    const __half* q_ptr,  // [Q * G, 256]
    const __half* k_ptr,  // [K, 256]
    const __half* v_ptr,  // [K, 256]
    __half* o_ptr,        // [Q * G, 256]
    __half* sp_ptr,       // [max_M_blk, max_tile_n]
    __half* o_tile_ptr,   // [max_M_blk, 256]
    float* o_acc_ptr,     // [max_M_blk, 256]
    float* row_m_ptr,     // [max_M_blk]
    float* row_l_ptr,     // [max_M_blk]
    float* row_wold_ptr,  // [max_M_blk]
    float* row_wcur_ptr,  // [max_M_blk]
    int64_t Q,
    int64_t K,
    int64_t G,
    int64_t bq,
    int64_t bn_full,
    float softmax_scale) {
  const int64_t prefix_len = K - Q;

  auto run_tile = [&](int64_t M_blk,
                      const __half* q_blk,
                      int64_t ks,
                      int64_t tile_n,
                      bool first_tile,
                      bool is_causal,
                      __half* direct_out_if_single) {
    const __half* k_tile = k_ptr + ks * kHeadDim;
    const __half* v_tile = v_ptr + ks * kHeadDim;

    // 1. S_fp16[M_blk, tile_n] = softmax_scale * Q_blk @ K_tile^T (FP32 accum -> FP16)
    const float alpha_qk = softmax_scale;
    const float beta_qk = 0.0f;
    cublasStatus_t st = cublasGemmEx(
        handle,
        CUBLAS_OP_T,
        CUBLAS_OP_N,
        static_cast<int>(tile_n),
        static_cast<int>(M_blk),
        kHeadDim,
        &alpha_qk,
        k_tile,
        CUDA_R_16F,
        kHeadDim,
        q_blk,
        CUDA_R_16F,
        kHeadDim,
        &beta_qk,
        sp_ptr,
        CUDA_R_16F,
        static_cast<int>(tile_n),
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    TORCH_CHECK(st == CUBLAS_STATUS_SUCCESS,
                "sm70_d256_causal_prefill_fwd QK cublasGemmEx failed: ",
                static_cast<int>(st));

    // 2. 1-pass register-cached FP32 online softmax -> row-normalized P_norm(fp16).
    const dim3 grid(static_cast<unsigned int>(M_blk));
    const dim3 block(kThreads);
    if (first_tile && !is_causal) {
      d256_online_softmax_inplace_kernel<true, false><<<grid, block, 0, stream>>>(
          sp_ptr, row_m_ptr, row_l_ptr, row_wold_ptr, row_wcur_ptr,
          static_cast<int>(M_blk), static_cast<int>(tile_n), static_cast<int>(G));
    } else if (first_tile && is_causal) {
      d256_online_softmax_inplace_kernel<true, true><<<grid, block, 0, stream>>>(
          sp_ptr, row_m_ptr, row_l_ptr, row_wold_ptr, row_wcur_ptr,
          static_cast<int>(M_blk), static_cast<int>(tile_n), static_cast<int>(G));
    } else if (!first_tile && !is_causal) {
      d256_online_softmax_inplace_kernel<false, false><<<grid, block, 0, stream>>>(
          sp_ptr, row_m_ptr, row_l_ptr, row_wold_ptr, row_wcur_ptr,
          static_cast<int>(M_blk), static_cast<int>(tile_n), static_cast<int>(G));
    } else {
      d256_online_softmax_inplace_kernel<false, true><<<grid, block, 0, stream>>>(
          sp_ptr, row_m_ptr, row_l_ptr, row_wold_ptr, row_wcur_ptr,
          static_cast<int>(M_blk), static_cast<int>(tile_n), static_cast<int>(G));
    }

    // 3. O_tile_fp16[M_blk, 256] = P_norm_fp16 @ V_tile (FP32 accum -> FP16, convex = no overflow).
    __half* pv_dst = direct_out_if_single ? direct_out_if_single : o_tile_ptr;
    const float alpha_pv = 1.0f;
    const float beta_pv = 0.0f;
    st = cublasGemmEx(
        handle,
        CUBLAS_OP_N,
        CUBLAS_OP_N,
        kHeadDim,
        static_cast<int>(M_blk),
        static_cast<int>(tile_n),
        &alpha_pv,
        v_tile,
        CUDA_R_16F,
        kHeadDim,
        sp_ptr,
        CUDA_R_16F,
        static_cast<int>(tile_n),
        &beta_pv,
        pv_dst,
        CUDA_R_16F,
        kHeadDim,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    TORCH_CHECK(st == CUBLAS_STATUS_SUCCESS,
                "sm70_d256_causal_prefill_fwd PV cublasGemmEx failed: ",
                static_cast<int>(st));

    // 4. Online FP32 accumulate into O_acc (skipped when single tile writes directly to o_blk).
    if (!direct_out_if_single) {
      if (first_tile) {
        d256_accum_tile_kernel<true><<<grid, block, 0, stream>>>(
            o_tile_ptr, row_wold_ptr, row_wcur_ptr, o_acc_ptr, static_cast<int>(M_blk));
      } else {
        d256_accum_tile_kernel<false><<<grid, block, 0, stream>>>(
            o_tile_ptr, row_wold_ptr, row_wcur_ptr, o_acc_ptr, static_cast<int>(M_blk));
      }
    }
  };

  for (int64_t qs = 0; qs < Q; qs += bq) {
    const int64_t qb_len = std::min<int64_t>(bq, Q - qs);
    const int64_t M_blk = qb_len * G;
    const __half* q_blk = q_ptr + (qs * G) * kHeadDim;
    __half* o_blk = o_ptr + (qs * G) * kHeadDim;

    bool first_tile = true;
    const int64_t full_k_end = prefix_len + qs;
    for (int64_t ks = 0; ks < full_k_end; ks += bn_full) {
      const int64_t tile_n = std::min<int64_t>(bn_full, full_k_end - ks);
      run_tile(M_blk, q_blk, ks, tile_n, first_tile, /*is_causal=*/false, nullptr);
      first_tile = false;
    }

    // Causal diagonal tile: [prefix_len + qs, prefix_len + qs + qb_len)
    if (first_tile) {
      // Single tile for this Q block: P_norm @ V IS the final normalized output!
      run_tile(M_blk, q_blk, full_k_end, qb_len, /*first_tile=*/true, /*is_causal=*/true, o_blk);
    } else {
      run_tile(M_blk, q_blk, full_k_end, qb_len, /*first_tile=*/false, /*is_causal=*/true, nullptr);
      d256_finalize_kernel<<<static_cast<unsigned int>(M_blk), kThreads, 0, stream>>>(
          o_acc_ptr, row_l_ptr, o_blk, static_cast<int>(M_blk));
    }
  }
}

void sm70_d256_causal_prefill_fwd(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    at::Tensor& out,
    double softmax_scale_d) {
  TORCH_CHECK(q.is_cuda() && k.is_cuda() && v.is_cuda() && out.is_cuda(),
              "sm70_d256_causal_prefill_fwd: tensors must be CUDA");
  TORCH_CHECK(q.dtype() == at::kHalf && k.dtype() == at::kHalf &&
                  v.dtype() == at::kHalf && out.dtype() == at::kHalf,
              "sm70_d256_causal_prefill_fwd: tensors must be float16");
  TORCH_CHECK(q.dim() == 3 && k.dim() == 3 && v.dim() == 3 && out.dim() == 3,
              "sm70_d256_causal_prefill_fwd: expected 3D [seq, heads, 256]");

  const int64_t Q = q.size(0);
  const int64_t H_q = q.size(1);
  const int64_t D = q.size(2);
  const int64_t K = k.size(0);
  const int64_t H_kv = k.size(1);

  if (Q == 0 || K == 0) return;

  TORCH_CHECK(D == kHeadDim && k.size(2) == kHeadDim && v.sizes() == k.sizes() &&
                  out.sizes() == q.sizes(),
              "sm70_d256_causal_prefill_fwd: shape mismatch (D must be 256)");
  TORCH_CHECK(H_kv > 0 && H_q % H_kv == 0,
              "sm70_d256_causal_prefill_fwd: H_q must be a multiple of H_kv");
  TORCH_CHECK(K >= Q,
              "sm70_d256_causal_prefill_fwd: causal prefill requires K >= Q");

  const c10::cuda::CUDAGuard device_guard(q.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();

  const int64_t G = H_q / H_kv;
  // Large Tensor-Core-saturating tiles: bq=512 (M_blk=3072 for G=6), bn=2048.
  const int64_t bq = std::max<int64_t>(
      128, std::min<int64_t>(512, std::max<int64_t>(1, 3072 / G)));
  const int64_t bn_full = kMaxTileN;
  const int64_t max_M_blk = std::min<int64_t>(Q, bq) * G;
  const int64_t max_tile_n = std::min<int64_t>(K, bn_full);

  auto f32_opts = q.options().dtype(at::kFloat);
  auto f16_opts = q.options().dtype(at::kHalf);
  at::Tensor sp_buf = at::empty({max_M_blk * max_tile_n}, f16_opts);
  at::Tensor o_tile_buf = at::empty({max_M_blk * kHeadDim}, f16_opts);
  at::Tensor o_acc_buf = at::empty({max_M_blk * kHeadDim}, f32_opts);
  at::Tensor row_m_buf = at::empty({max_M_blk}, f32_opts);
  at::Tensor row_l_buf = at::empty({max_M_blk}, f32_opts);
  at::Tensor row_wold_buf = at::empty({max_M_blk}, f32_opts);
  at::Tensor row_wcur_buf = at::empty({max_M_blk}, f32_opts);

  __half* sp_ptr = reinterpret_cast<__half*>(sp_buf.data_ptr<at::Half>());
  __half* o_tile_ptr = reinterpret_cast<__half*>(o_tile_buf.data_ptr<at::Half>());
  float* o_acc_ptr = o_acc_buf.data_ptr<float>();
  float* row_m_ptr = row_m_buf.data_ptr<float>();
  float* row_l_ptr = row_l_buf.data_ptr<float>();
  float* row_wold_ptr = row_wold_buf.data_ptr<float>();
  float* row_wcur_ptr = row_wcur_buf.data_ptr<float>();
  const float softmax_scale = static_cast<float>(softmax_scale_d);

  if (H_kv == 1) {
    at::Tensor q_c = q.is_contiguous() ? q : q.contiguous();
    at::Tensor k_c = k.is_contiguous() ? k : k.contiguous();
    at::Tensor v_c = v.is_contiguous() ? v : v.contiguous();
    at::Tensor o_c = out.is_contiguous() ? out : at::empty_like(out);
    launch_single_kv_head(
        handle,
        stream,
        reinterpret_cast<const __half*>(q_c.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(k_c.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(v_c.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(o_c.data_ptr<at::Half>()),
        sp_ptr,
        o_tile_ptr,
        o_acc_ptr,
        row_m_ptr,
        row_l_ptr,
        row_wold_ptr,
        row_wcur_ptr,
        Q,
        K,
        G,
        bq,
        bn_full,
        softmax_scale);
    if (!out.is_contiguous()) {
      out.copy_(o_c);
    }
  } else {
    at::Tensor q_p = q.view({Q, H_kv, G, D}).permute({1, 0, 2, 3}).contiguous();
    at::Tensor k_p = k.transpose(0, 1).contiguous();
    at::Tensor v_p = v.transpose(0, 1).contiguous();
    at::Tensor o_p = at::empty({H_kv, Q, G, D}, f16_opts);
    const int64_t q_stride = Q * G * kHeadDim;
    const int64_t k_stride = K * kHeadDim;
    for (int64_t hkv = 0; hkv < H_kv; ++hkv) {
      launch_single_kv_head(
          handle,
          stream,
          reinterpret_cast<const __half*>(q_p.data_ptr<at::Half>()) + hkv * q_stride,
          reinterpret_cast<const __half*>(k_p.data_ptr<at::Half>()) + hkv * k_stride,
          reinterpret_cast<const __half*>(v_p.data_ptr<at::Half>()) + hkv * k_stride,
          reinterpret_cast<__half*>(o_p.data_ptr<at::Half>()) + hkv * q_stride,
          sp_ptr,
          o_tile_ptr,
          o_acc_ptr,
          row_m_ptr,
          row_l_ptr,
          row_wold_ptr,
          row_wcur_ptr,
          Q,
          K,
          G,
          bq,
          bn_full,
          softmax_scale);
    }
    out.copy_(o_p.permute({1, 0, 2, 3}).reshape({Q, H_q, D}));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace neuromance_sm70_d256

TORCH_LIBRARY(vllm_sm70_d256, m) {
  m.def(
      "causal_prefill_fwd(Tensor q, Tensor k, Tensor v, Tensor(a!) out, "
      "float softmax_scale) -> ()");
  m.impl("causal_prefill_fwd", c10::kCUDA,
         &neuromance_sm70_d256::sm70_d256_causal_prefill_fwd);
}
