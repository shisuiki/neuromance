// SPDX-License-Identifier: Apache-2.0
// NEUROMANCE SM70 Ring / HC-LL / HCX / Compact-TopK Torch op bindings.

#include <torch/all.h>
#include <torch/library.h>

#include <cstdint>
#include <optional>
#include <vector>

void sm70_hc_ll_down_out(torch::Tensor x, torch::Tensor wd, torch::Tensor part,
                         torch::Tensor cnt, std::vector<int64_t> ll,
                         torch::Tensor seq, int64_t rank, int64_t variant,
                         bool optimized_loads);
void sm70_hc_ll_up_out(int64_t ll_lora, torch::Tensor wu, torch::Tensor x,
                       torch::Tensor cnt, std::vector<int64_t> ll,
                       torch::Tensor seq, torch::Tensor down_seq, int64_t rank,
                       torch::Tensor out, torch::Tensor lora_out,
                       torch::Tensor inj_out, int64_t warps,
                       bool optimized_loads);

void sm70_hcx_out(
    torch::Tensor p0, std::optional<torch::Tensor> p1, torch::Tensor res,
    torch::Tensor inj, torch::Tensor nw, double eps, torch::Tensor wd,
    torch::Tensor wu, torch::Tensor res_out, torch::Tensor blk_out,
    torch::Tensor inj_out, torch::Tensor xn, torch::Tensor sq,
    torch::Tensor dpart, torch::Tensor bar, torch::Tensor seq,
    std::vector<int64_t> ar, std::vector<int64_t> lora, std::vector<int64_t> hb,
    int64_t rank, std::optional<torch::Tensor> dbg, int64_t full,
    std::optional<torch::Tensor> ox, std::optional<torch::Tensor> ocodes,
    std::optional<torch::Tensor> ohigh, std::optional<torch::Tensor> oscale,
    int64_t ofmt, std::optional<torch::Tensor> gz,
    std::optional<torch::Tensor> gw, double geps,
    std::optional<torch::Tensor> gscr, bool local_schedule);
void sm70_hcx_init_sentinel_ar(int64_t ar_ptr, int64_t num_bytes);
void sm70_hcx_h2048_1hop_out(
    torch::Tensor p0, std::optional<torch::Tensor> p1, torch::Tensor res,
    torch::Tensor inj, torch::Tensor nw, double eps, torch::Tensor wd_q8,
    torch::Tensor wd_sc, torch::Tensor wu_q8, torch::Tensor wu_sc,
    torch::Tensor res_out, torch::Tensor blk_out, torch::Tensor inj_out,
    torch::Tensor sq, torch::Tensor dpart, torch::Tensor bar, torch::Tensor seq,
    std::vector<int64_t> ar, std::vector<int64_t> lora, std::vector<int64_t> hb,
    int64_t rank, std::optional<torch::Tensor> ox,
    std::optional<torch::Tensor> ocodes, std::optional<torch::Tensor> oscale,
    int64_t ofmt, bool ar_prepushed);

TORCH_LIBRARY_FRAGMENT(_C, ops) {
  ops.def(
      "sm70_hc_ll_down_out(Tensor x, Tensor wd, Tensor(a!) part, Tensor(b!) "
      "cnt, int[] ll, Tensor(c!) seq, int rank, int variant, bool "
      "optimized_loads=True) -> ()");
  ops.impl("sm70_hc_ll_down_out", torch::kCUDA, &sm70_hc_ll_down_out);

  ops.def(
      "sm70_hc_ll_up_out(int ll_lora, Tensor wu, Tensor x, Tensor(a!) cnt, "
      "int[] ll, Tensor(b!) seq, Tensor down_seq, int rank, Tensor(c!) out, "
      "Tensor(d!) lora_out, Tensor(e!) inj_out, int warps, bool "
      "optimized_loads=True) -> ()");
  ops.impl("sm70_hc_ll_up_out", torch::kCUDA, &sm70_hc_ll_up_out);

  ops.def(
      "sm70_hcx_out(Tensor p0, Tensor? p1, Tensor res, Tensor inj, Tensor nw, "
      "float eps, Tensor wd, Tensor wu, Tensor(a!) res_out, Tensor(b!) blk_out,"
      " Tensor(c!) inj_out, Tensor(d!) xn, Tensor(e!) sq, Tensor(f!) dpart, "
      "Tensor(g!) bar, Tensor(h!) seq, int[] ar, int[] lora, int[] hb, int "
      "rank, Tensor? dbg, int full, Tensor? ox, Tensor? ocodes, Tensor? ohigh, "
      "Tensor? oscale, int ofmt, Tensor? gz, Tensor? gw, float geps, "
      "Tensor(i!)? gscr, bool local_schedule=False) -> ()");
  ops.impl("sm70_hcx_out", torch::kCUDA, &sm70_hcx_out);

  ops.def("sm70_hcx_init_sentinel_ar(int ar_ptr, int num_bytes) -> ()",
          &sm70_hcx_init_sentinel_ar);

  ops.def(
      "sm70_hcx_h2048_1hop_out(Tensor p0, Tensor? p1, Tensor res, Tensor inj, "
      "Tensor nw, float eps, Tensor wd_q8, Tensor wd_sc, Tensor wu_q8, "
      "Tensor wu_sc, Tensor(a!) res_out, Tensor(b!) blk_out, "
      "Tensor(c!) inj_out, Tensor(d!) sq, Tensor(e!) dpart, Tensor(f!) bar, "
      "Tensor(g!) seq, int[] ar, int[] lora, int[] hb, int rank, Tensor? ox, "
      "Tensor? ocodes, Tensor? oscale, int ofmt, bool ar_prepushed=False) -> "
      "()");
  ops.impl("sm70_hcx_h2048_1hop_out", torch::kCUDA, &sm70_hcx_h2048_1hop_out);
}
