// SPDX-License-Identifier: Apache-2.0
// NEUROMANCE SM70 Skinny NVFP4/MXFP4 MoE Torch op bindings.

#include <torch/all.h>
#include <torch/library.h>

#include <cstdint>
#include <optional>

torch::Tensor skinny_qpn_gemm_sm70(torch::Tensor x, torch::Tensor qcodes,
                                   torch::Tensor qscales, double gscale,
                                   int64_t n);
void skinny_moe_qpn_sm70(torch::Tensor x, torch::Tensor qcodes,
                         torch::Tensor qscales, torch::Tensor gscales,
                         torch::Tensor perm, torch::Tensor gids,
                         torch::Tensor goff, int64_t topk,
                         torch::Tensor y_slots, bool x_slot_major,
                         int64_t num_tokens, int64_t splitk, int64_t nacc,
                         int64_t scale_mode);
void skinny_moe_qpn_prefill_sm70(
    torch::Tensor output, torch::Tensor x, torch::Tensor topk_ids,
    torch::Tensor topk_weights, torch::Tensor w1_codes, torch::Tensor w1_scales,
    torch::Tensor g1, torch::Tensor w2_codes, torch::Tensor w2_scales,
    torch::Tensor g2, torch::Tensor ws_counts, torch::Tensor ws_offsets,
    torch::Tensor ws_cursors, torch::Tensor ws_sorted_tok,
    torch::Tensor ws_sorted_wt, torch::Tensor ws_tile_exp,
    torch::Tensor ws_tile_start, torch::Tensor ws_tile_count,
    torch::Tensor ws_num_tiles, torch::Tensor ws_act,
    torch::Tensor ws_accum_f32, int64_t scale_mode,
    std::optional<torch::Tensor> shared_out,
    std::optional<torch::Tensor> shared_gate_logits, bool scale_0125,
    double swiglu_limit);

TORCH_LIBRARY_FRAGMENT(_C, ops) {
  ops.def(
      "skinny_qpn_gemm_sm70(Tensor x, Tensor qcodes, Tensor qscales, "
      "float gscale, int n) -> Tensor");
  ops.impl("skinny_qpn_gemm_sm70", torch::kCUDA, &skinny_qpn_gemm_sm70);

  ops.def(
      "skinny_moe_qpn_sm70(Tensor x, Tensor qcodes, Tensor qscales, "
      "Tensor gscales, Tensor perm, Tensor gids, Tensor goff, int topk, "
      "Tensor(a!) y_slots, bool x_slot_major, int num_tokens, int splitk, "
      "int nacc, int scale_mode) -> ()");
  ops.impl("skinny_moe_qpn_sm70", torch::kCUDA, &skinny_moe_qpn_sm70);

  ops.def(
      "skinny_moe_qpn_prefill_sm70(Tensor(a!) output, Tensor x, "
      "Tensor topk_ids, Tensor topk_weights, Tensor w1_codes, "
      "Tensor w1_scales, Tensor g1, Tensor w2_codes, Tensor w2_scales, "
      "Tensor g2, Tensor(b!) ws_counts, Tensor(c!) ws_offsets, "
      "Tensor(d!) ws_cursors, Tensor(e!) ws_sorted_tok, "
      "Tensor(f!) ws_sorted_wt, Tensor(g!) ws_tile_exp, "
      "Tensor(h!) ws_tile_start, Tensor(i!) ws_tile_count, "
      "Tensor(j!) ws_num_tiles, Tensor(k!) ws_act, "
      "Tensor(l!) ws_accum_f32, int scale_mode, "
      "Tensor? shared_out=None, Tensor? shared_gate_logits=None, "
      "bool scale_0125=False, float swiglu_limit=0.0) -> ()");
  ops.impl("skinny_moe_qpn_prefill_sm70", torch::kCUDA,
           &skinny_moe_qpn_prefill_sm70);
}
