// SPDX-License-Identifier: Apache-2.0
// NEUROMANCE SM70 QSA (prep, dense, indexer, device history) Torch op bindings.

#include <torch/all.h>
#include <torch/library.h>

#include <cstdint>
#include <optional>

void qsa_prep_sm70_out(torch::Tensor qkv, torch::Tensor pos,
                       torch::Tensor cos_sin, torch::Tensor qw,
                       torch::Tensor kw, double eps, torch::Tensor query,
                       torch::Tensor kc, torch::Tensor vc, torch::Tensor slot);

void qsa_dense_decode_sm70_out(torch::Tensor out, torch::Tensor q,
                               torch::Tensor kc, torch::Tensor vc,
                               torch::Tensor block_table,
                               torch::Tensor token_to_req, torch::Tensor pos,
                               std::optional<torch::Tensor> gate,
                               torch::Tensor ws_o, torch::Tensor ws_ml,
                               int64_t nreq, int64_t splits, int64_t nw);

TORCH_LIBRARY_FRAGMENT(_C, ops) {
  ops.def(
      "qsa_prep_sm70_out(Tensor qkv, Tensor positions, Tensor cos_sin, "
      "Tensor q_norm_weight, Tensor k_norm_weight, float eps, Tensor(a!) "
      "query, Tensor(b!) key_cache, Tensor(c!) value_cache, "
      "Tensor slot_mapping) -> ()");
  ops.impl("qsa_prep_sm70_out", torch::kCUDA, &qsa_prep_sm70_out);

  ops.def(
      "qsa_dense_decode_sm70_out(Tensor(a!) out, Tensor query, "
      "Tensor key_cache, Tensor value_cache, Tensor block_table, "
      "Tensor token_to_req, Tensor positions, Tensor? gate, Tensor(b!) ws_o, "
      "Tensor(c!) ws_ml, int num_requests, int splits, int warps) -> ()");
  ops.impl("qsa_dense_decode_sm70_out", torch::kCUDA,
           &qsa_dense_decode_sm70_out);
}
