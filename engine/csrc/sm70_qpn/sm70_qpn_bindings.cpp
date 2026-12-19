// SPDX-License-Identifier: Apache-2.0
// NEUROMANCE standalone SM70 QPN8 (FP8) + QPN2/QPN4 (NVFP4) Torch op bindings.

#include <torch/all.h>
#include <torch/library.h>

#include <cstdint>
#include <vector>

#include "sm70_tp4_mailbox.cuh"

namespace vllm::sm70 {

Sm70Tp4PublishedMailbox& tp4_published_mailbox() {
  static Sm70Tp4PublishedMailbox mailbox;
  return mailbox;
}

}  // namespace vllm::sm70

// FP8 QPN8 declarations (fp8_qpn8_sm70.cu)
std::vector<torch::Tensor> fp8_qpn8_prepare_sm70(torch::Tensor qweight,
                                                 torch::Tensor scales);
void fp8_qpn8_dequantize_sm70_out(torch::Tensor out, torch::Tensor codes,
                                  torch::Tensor group_scales);
void fp8_qpn8_prefill_sm70_out(torch::Tensor out, int64_t dense_weight_ptr,
                               torch::Tensor input, torch::Tensor codes,
                               torch::Tensor group_scales, bool gated_silu);
void fp8_qpn8_dispatch_sm70_out(torch::Tensor out, int64_t dense_weight_ptr,
                                torch::Tensor input, torch::Tensor codes,
                                torch::Tensor group_scales, int64_t split_k,
                                int64_t accumulator_chains, bool prefetch_codes,
                                bool gated_silu);
void fp8_qpn8_gemm_sm70_out(torch::Tensor out, torch::Tensor input,
                            torch::Tensor codes, torch::Tensor group_scales,
                            int64_t split_k, int64_t accumulator_chains,
                            bool fast_decoder, bool prefetch_codes);
void fp8_qpn8_gated_pair_sm70_out(torch::Tensor out, torch::Tensor input,
                                  torch::Tensor codes,
                                  torch::Tensor group_scales, int64_t split_k,
                                  int64_t accumulator_chains, bool fast_decoder,
                                  bool prefetch_codes);
void fp8_qpn8_dispatch_ba_split_sm70_out(
    torch::Tensor qkv_out, torch::Tensor z_out, torch::Tensor b_out,
    torch::Tensor a_out, torch::Tensor qkvz_staging, torch::Tensor ba_staging,
    int64_t dense_weight_ptr, torch::Tensor input, torch::Tensor codes,
    torch::Tensor group_scales, torch::Tensor ba_weight);
void fp8_qpn8_hc_dispatch_sm70_out(
    torch::Tensor block_out, torch::Tensor injection_out,
    torch::Tensor down_staging, torch::Tensor lora_staging,
    torch::Tensor gate_staging, torch::Tensor partials,
    int64_t dense_weight_ptr, torch::Tensor xn, torch::Tensor down_codes,
    torch::Tensor down_scales, torch::Tensor up_codes,
    torch::Tensor up_scales);
void fp8_qpn8_block_native_sm70_out(torch::Tensor out, torch::Tensor input,
                                    torch::Tensor codes,
                                    torch::Tensor group_scales, int64_t split_k,
                                    int64_t k_unroll, bool packed_input,
                                    bool gated);

// NVFP4 QPN2 declarations (nvfp4_qpn2_sm70.cu)
int64_t nvfp4_qpn2_max_rows_sm70();
std::vector<torch::Tensor> nvfp4_qpn2_prepare_sm70(torch::Tensor weight_packed,
                                                   torch::Tensor weight_scale);
std::vector<torch::Tensor> nvfp4_qpn2_bundle_sm70(torch::Tensor codes,
                                                  torch::Tensor scales);
void nvfp4_qpn2_gemm_sm70_out(torch::Tensor out, torch::Tensor input,
                              torch::Tensor codes, torch::Tensor scales,
                              double global_scale, int64_t split_k,
                              int64_t accumulator_chains);
void nvfp4_qpn2_gated_sm70_out(torch::Tensor out, torch::Tensor input,
                               torch::Tensor codes, torch::Tensor scales,
                               double global_scale, int64_t split_k,
                               int64_t accumulator_chains);

// NVFP4 QPN4 declarations (nvfp4_qpn4_sm70.cu)
void nvfp4_qpn4_dequantize_sm70_out(torch::Tensor out, torch::Tensor codes,
                                    torch::Tensor scales, double global_scale,
                                    bool use_scale_code);
void nvfp4_qpn4_prefill_sm70_out(torch::Tensor out, int64_t dense_weight_ptr,
                                 torch::Tensor input, torch::Tensor codes,
                                 torch::Tensor scales, double global_scale,
                                 bool use_scale_code, bool gated_silu);
void nvfp4_qpn4_dispatch_sm70_out(torch::Tensor out, int64_t dense_weight_ptr,
                                  torch::Tensor input, torch::Tensor codes,
                                  torch::Tensor scales, double global_scale,
                                  bool use_scale_code, bool gated_silu);

TORCH_LIBRARY(_neuromance_sm70_qpn_C, ops) {
  // FP8 QPN8
  ops.def("fp8_qpn8_prepare_sm70(Tensor qweight, Tensor scales) -> Tensor[]");
  ops.impl("fp8_qpn8_prepare_sm70", torch::kCUDA, &fp8_qpn8_prepare_sm70);

  ops.def(
      "fp8_qpn8_dequantize_sm70_out(Tensor(a!) out, Tensor codes, "
      "Tensor group_scales) -> ()");
  ops.impl("fp8_qpn8_dequantize_sm70_out", torch::kCUDA,
           &fp8_qpn8_dequantize_sm70_out);

  ops.def(
      "fp8_qpn8_prefill_sm70_out(Tensor(a!) out, int dense_weight_ptr, "
      "Tensor input, Tensor codes, Tensor group_scales, bool gated_silu) -> "
      "()");
  ops.impl("fp8_qpn8_prefill_sm70_out", torch::kCUDA,
           &fp8_qpn8_prefill_sm70_out);

  ops.def(
      "fp8_qpn8_dispatch_sm70_out(Tensor(a!) out, int dense_weight_ptr, "
      "Tensor input, Tensor codes, Tensor group_scales, int split_k, "
      "int accumulator_chains, bool prefetch_codes, bool gated_silu) -> ()");
  ops.impl("fp8_qpn8_dispatch_sm70_out", torch::kCUDA,
           &fp8_qpn8_dispatch_sm70_out);

  ops.def(
      "fp8_qpn8_gemm_sm70_out(Tensor(a!) out, Tensor input, Tensor codes, "
      "Tensor group_scales, int split_k, int accumulator_chains, "
      "bool fast_decoder, bool prefetch_codes) -> ()");
  ops.impl("fp8_qpn8_gemm_sm70_out", torch::kCUDA, &fp8_qpn8_gemm_sm70_out);

  ops.def(
      "fp8_qpn8_gated_pair_sm70_out(Tensor(a!) out, Tensor input, "
      "Tensor codes, Tensor group_scales, int split_k, "
      "int accumulator_chains, bool fast_decoder, bool prefetch_codes) -> ()");
  ops.impl("fp8_qpn8_gated_pair_sm70_out", torch::kCUDA,
           &fp8_qpn8_gated_pair_sm70_out);

  ops.def(
      "fp8_qpn8_dispatch_ba_split_sm70_out(Tensor(a!) qkv_out, "
      "Tensor(b!) z_out, Tensor(c!) b_out, Tensor(d!) a_out, "
      "Tensor(e!) qkvz_staging, Tensor(f!) ba_staging, int dense_weight_ptr, "
      "Tensor input, Tensor codes, Tensor group_scales, Tensor ba_weight) -> "
      "()");
  ops.impl("fp8_qpn8_dispatch_ba_split_sm70_out", torch::kCUDA,
           &fp8_qpn8_dispatch_ba_split_sm70_out);

  ops.def(
      "fp8_qpn8_hc_dispatch_sm70_out(Tensor(a!) block_out, "
      "Tensor(b!) injection_out, Tensor(c!) down_staging, "
      "Tensor(d!) lora_staging, Tensor(e!) gate_staging, Tensor(f!) partials, "
      "int dense_weight_ptr, Tensor xn, Tensor down_codes, Tensor down_scales, "
      "Tensor up_codes, Tensor up_scales) -> ()");
  ops.impl("fp8_qpn8_hc_dispatch_sm70_out", torch::kCUDA,
           &fp8_qpn8_hc_dispatch_sm70_out);

  ops.def(
      "fp8_qpn8_block_native_sm70_out(Tensor(a!) out, Tensor input, "
      "Tensor codes, Tensor group_scales, int split_k, int k_unroll, "
      "bool packed_input, bool gated) -> ()");
  ops.impl("fp8_qpn8_block_native_sm70_out", torch::kCUDA,
           &fp8_qpn8_block_native_sm70_out);

  // NVFP4 QPN2 / QPN4
  ops.def("nvfp4_qpn2_max_rows_sm70() -> int", &nvfp4_qpn2_max_rows_sm70);

  ops.def(
      "nvfp4_qpn2_prepare_sm70(Tensor weight_packed, Tensor weight_scale) -> "
      "Tensor[]");
  ops.impl("nvfp4_qpn2_prepare_sm70", torch::kCUDA, &nvfp4_qpn2_prepare_sm70);

  ops.def("nvfp4_qpn2_bundle_sm70(Tensor codes, Tensor scales) -> Tensor[]");
  ops.impl("nvfp4_qpn2_bundle_sm70", torch::kCUDA, &nvfp4_qpn2_bundle_sm70);

  ops.def(
      "nvfp4_qpn2_gemm_sm70_out(Tensor(a!) out, Tensor input, Tensor codes, "
      "Tensor scales, float global_scale, int split_k, "
      "int accumulator_chains) -> ()");
  ops.impl("nvfp4_qpn2_gemm_sm70_out", torch::kCUDA, &nvfp4_qpn2_gemm_sm70_out);

  ops.def(
      "nvfp4_qpn2_gated_sm70_out(Tensor(a!) out, Tensor input, Tensor codes, "
      "Tensor scales, float global_scale, int split_k, "
      "int accumulator_chains) -> ()");
  ops.impl("nvfp4_qpn2_gated_sm70_out", torch::kCUDA,
           &nvfp4_qpn2_gated_sm70_out);

  ops.def(
      "nvfp4_qpn4_dequantize_sm70_out(Tensor(a!) out, Tensor codes, "
      "Tensor scales, float global_scale, bool use_scale_code) -> ()");
  ops.impl("nvfp4_qpn4_dequantize_sm70_out", torch::kCUDA,
           &nvfp4_qpn4_dequantize_sm70_out);

  ops.def(
      "nvfp4_qpn4_prefill_sm70_out(Tensor(a!) out, int dense_weight_ptr, "
      "Tensor input, Tensor codes, Tensor scales, float global_scale, "
      "bool use_scale_code, bool gated_silu) -> ()");
  ops.impl("nvfp4_qpn4_prefill_sm70_out", torch::kCUDA,
           &nvfp4_qpn4_prefill_sm70_out);

  ops.def(
      "nvfp4_qpn4_dispatch_sm70_out(Tensor(a!) out, int dense_weight_ptr, "
      "Tensor input, Tensor codes, Tensor scales, float global_scale, "
      "bool use_scale_code, bool gated_silu) -> ()");
  ops.impl("nvfp4_qpn4_dispatch_sm70_out", torch::kCUDA,
           &nvfp4_qpn4_dispatch_sm70_out);
}
