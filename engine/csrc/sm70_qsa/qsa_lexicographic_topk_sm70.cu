// SPDX-License-Identifier: Apache-2.0
// NEUROMANCE SM70 exact lexicographic QSA Top-512 launcher.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/all.h>

#include "qsa_lexicographic_topk.cuh"

void qsa_lexicographic_topk_sm70(torch::Tensor logits, torch::Tensor lengths,
                                 torch::Tensor output, int64_t k,
                                 bool decode_batch) {
  TORCH_CHECK(logits.is_cuda(), "logits must be a CUDA tensor");
  TORCH_CHECK(lengths.is_cuda(), "lengths must be a CUDA tensor");
  TORCH_CHECK(output.is_cuda(), "output must be a CUDA tensor");
  TORCH_CHECK(logits.scalar_type() == torch::kFloat32,
              "logits must be float32");
  TORCH_CHECK(lengths.scalar_type() == torch::kInt32,
              "lengths must be int32");
  TORCH_CHECK(output.scalar_type() == torch::kInt32, "output must be int32");
  TORCH_CHECK(logits.dim() == 2, "logits must be 2D");
  TORCH_CHECK(lengths.dim() == 1 && lengths.is_contiguous(),
              "lengths must be 1D contiguous");
  TORCH_CHECK(output.dim() == 2 && output.is_contiguous(),
              "output must be 2D contiguous");
  TORCH_CHECK(logits.stride(1) == 1, "logits must be row-major contiguous");
  TORCH_CHECK(k == 512, "qsa_lexicographic_topk supports only k=512, got ", k);
  const int64_t num_rows = logits.size(0);
  const int64_t columns = logits.size(1);
  TORCH_CHECK(lengths.size(0) == num_rows, "lengths size mismatch");
  TORCH_CHECK(output.size(0) == num_rows && output.size(1) == k,
              "output shape mismatch");
  if (num_rows == 0) {
    return;
  }
  const c10::cuda::CUDAGuard device_guard(logits.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  vllm::qsa::launch_qsa_lexicographic_topk<512>(
      logits.data_ptr<float>(), lengths.data_ptr<int32_t>(),
      output.data_ptr<int32_t>(), static_cast<uint32_t>(num_rows),
      static_cast<uint32_t>(columns), static_cast<uint32_t>(logits.stride(0)),
      stream, decode_batch);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
