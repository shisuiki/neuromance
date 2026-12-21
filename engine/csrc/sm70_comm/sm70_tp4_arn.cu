// SPDX-License-Identifier: Apache-2.0
// Native Volta (sm_70) fused TP4 row-push All-Reduce + FP32 Residual Add +
// Gemma (1 + w) RMSNorm for M = 1..64, H = 5120.
//
// 2-slot NaN-sentinel (0x7F7F) NVLink P2P IPC mailbox allocated via cudaMalloc
// (5.0 MiB/rank, immune to PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True),
// synchronized by a device-side monotonic uint64_t epoch (100% CUDA-graph safe).

#include "sm70_volta_check.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <torch/all.h>
#include <torch/library.h>

#include <cstdint>
#include <cstring>
#include <vector>

namespace {

constexpr int kNRank = 4;
constexpr int kHidden = 5120;
constexpr int kMaxM = 64;
constexpr int kNV = kHidden / 8;                                   // 640 threads/CTA (20 warps)
constexpr int kNWarps = kNV / 32;                                  // 20 warps
constexpr size_t kStrideV4 = static_cast<size_t>(kMaxM) * kNV;     // 40,960 uint4s
constexpr size_t kChanBytes = kStrideV4 * sizeof(uint4);           // 655,360 B
constexpr size_t kSlotBytes = static_cast<size_t>(kNRank) * kChanBytes;
constexpr size_t kBufBytes = 2 * kSlotBytes;                       // 5,242,880 B (5.0 MiB)
constexpr uint32_t kSent16 = 0x7F7Fu;
constexpr uint32_t kSent32 = 0x7F7F7F7Fu;
constexpr uint32_t kSanit16 = 0x7E00u;
constexpr unsigned long long kTrapNs = 5000000000ull;              // 5 s deadlock guard

struct ArnDevState {
  uint64_t epoch;
  uint32_t done;
};

struct ArnContext {
  uint64_t peers[kNRank];
  ArnDevState* state;
  int rank;
};

__device__ __forceinline__ unsigned long long arn_gtime() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

__device__ __forceinline__ uint64_t arn_ld_epoch(const ArnDevState* st) {
  uint64_t v;
  asm volatile("ld.acquire.gpu.global.u64 %0, [%1];"
               : "=l"(v)
               : "l"(&st->epoch)
               : "memory");
  return v;
}

__device__ __forceinline__ void arn_advance_epoch_last_cta(
    ArnDevState* st, uint64_t ep, uint32_t n_ctas) {
  unsigned old;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
               : "=r"(old)
               : "l"(&st->done), "r"(1u)
               : "memory");
  if (old == n_ctas - 1u) {
    asm volatile("st.relaxed.gpu.global.u32 [%0], %1;"
                 :: "l"(&st->done), "r"(0u)
                 : "memory");
    asm volatile("st.release.gpu.global.u64 [%0], %1;"
                 :: "l"(&st->epoch), "l"(ep + 1ull)
                 : "memory");
  }
}

__device__ __forceinline__ uint32_t arn_sanitize_h2(uint32_t u) {
  if ((u & 0xFFFFu) == kSent16) u = (u & 0xFFFF0000u) | kSanit16;
  if ((u >> 16) == kSent16) u = (u & 0x0000FFFFu) | (kSanit16 << 16);
  return u;
}

__device__ __forceinline__ uint4 arn_sanitize_u4(uint4 v) {
  v.x = arn_sanitize_h2(v.x);
  v.y = arn_sanitize_h2(v.y);
  v.z = arn_sanitize_h2(v.z);
  v.w = arn_sanitize_h2(v.w);
  return v;
}

__device__ __forceinline__ bool arn_has_sent_h2(uint32_t u) {
  return ((u & 0xFFFFu) == kSent16) || ((u >> 16) == kSent16);
}

__device__ __forceinline__ bool arn_has_sent_u4(const uint4& v) {
  return arn_has_sent_h2(v.x) || arn_has_sent_h2(v.y) ||
         arn_has_sent_h2(v.z) || arn_has_sent_h2(v.w);
}

__device__ __forceinline__ void arn_st_vol_v4(void* p, const uint4& v) {
  asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};"
               :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

__device__ __forceinline__ uint4 arn_ld_vol_v4(const void* p) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p)
               : "memory");
  return v;
}

__device__ __forceinline__ void arn_unpack8(const uint4& u, float (&f)[8]) {
  const __half2* h = reinterpret_cast<const __half2*>(&u);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 t = __half22float2(h[i]);
    f[2 * i] = t.x;
    f[2 * i + 1] = t.y;
  }
}

__device__ __forceinline__ uint4 arn_pack8(const float (&f)[8]) {
  uint4 u;
  __half2* h = reinterpret_cast<__half2*>(&u);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    h[i] = __floats2half2_rn(f[2 * i], f[2 * i + 1]);
  }
  return u;
}

__device__ __forceinline__ float arn_wsum(float v) {
#pragma unroll
  for (int o = 16; o >= 1; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__device__ __forceinline__ float arn_bsum640(float v, float (&sm)[kNWarps]) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  v = arn_wsum(v);
  if (lane == 0) sm[warp] = v;
  __syncthreads();
  float tot = 0.f;
  if (warp == 0) {
    tot = (lane < kNWarps) ? sm[lane] : 0.f;
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, o);
    if (lane == 0) sm[0] = tot;
  }
  __syncthreads();
  return sm[0];
}

template <typename WeightT, bool kResFp16, int kRank>
__global__ void __launch_bounds__(kNV, 1)
k_sm70_tp4_arn(
    ArnContext ctx,
    const __half* __restrict__ inp,
    const void* __restrict__ res_in,
    const WeightT* __restrict__ weight,
    __half* __restrict__ out,
    float* __restrict__ res_out,
    float eps,
    int M) {
  __shared__ uint64_t s_ep;
  __shared__ float sm[kNWarps];
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const size_t pack = static_cast<size_t>(row) * kNV + tid;
  const int owner = tid / 160;  // 4 quarters of 160 uint4s (1280 halves each)

  if (tid == 0) s_ep = arn_ld_epoch(ctx.state);
  __syncthreads();
  const uint64_t ep = s_ep;
  const size_t slot_off = static_cast<size_t>(ep & 1ull) * kSlotBytes;

  uint4 own = reinterpret_cast<const uint4*>(inp)[pack];
  own = arn_sanitize_u4(own);

  // Phase 1: push partial to quarter owner (remote peers only).
  if (owner != kRank) {
    char* dst = reinterpret_cast<char*>(static_cast<uintptr_t>(ctx.peers[owner])) +
                slot_off + static_cast<size_t>(kRank) * kChanBytes;
    arn_st_vol_v4(dst + pack * sizeof(uint4), own);
  }

  // Overlap local HBM reads (residual + norm weight) with NVLink transit.
  float rf[8];
  if constexpr (kResFp16) {
    const uint4 rv = reinterpret_cast<const uint4*>(res_in)[pack];
    arn_unpack8(rv, rf);
  } else {
    const float4* rp = reinterpret_cast<const float4*>(res_in) + pack * 2;
    const float4 r0 = rp[0];
    const float4 r1 = rp[1];
    rf[0] = r0.x; rf[1] = r0.y; rf[2] = r0.z; rf[3] = r0.w;
    rf[4] = r1.x; rf[5] = r1.y; rf[6] = r1.z; rf[7] = r1.w;
  }

  float wf[8];
  if constexpr (std::is_same_v<WeightT, float>) {
    const float4 w0 = __ldg(reinterpret_cast<const float4*>(weight) + tid * 2);
    const float4 w1 = __ldg(reinterpret_cast<const float4*>(weight) + tid * 2 + 1);
    wf[0] = w0.x; wf[1] = w0.y; wf[2] = w0.z; wf[3] = w0.w;
    wf[4] = w1.x; wf[5] = w1.y; wf[6] = w1.z; wf[7] = w1.w;
  } else {
    const uint4 wv = __ldg(reinterpret_cast<const uint4*>(weight) + tid);
    arn_unpack8(wv, wf);
  }

  char* local = reinterpret_cast<char*>(static_cast<uintptr_t>(ctx.peers[kRank])) + slot_off;
  const uint4 sent = make_uint4(kSent32, kSent32, kSent32, kSent32);

  float sumf[8];
  if (owner == kRank) {
    uint4 pvs[kNRank];
    pvs[kRank] = own;
    uint32_t arrived = (1u << kRank);
    const unsigned long long t0 = arn_gtime();
    while (arrived != 0xFu) {
      if (arn_gtime() - t0 > kTrapNs) __trap();
#pragma unroll
      for (int p = 0; p < kNRank; ++p) {
        if (p != kRank && !(arrived & (1u << p))) {
          uint4 v = arn_ld_vol_v4(
              local + static_cast<size_t>(p) * kChanBytes + pack * sizeof(uint4));
          if (!arn_has_sent_u4(v)) {
            pvs[p] = v;
            arrived |= (1u << p);
          }
        }
      }
    }
    // Exact rank-ordered FP32 reduction.
    float pf[8];
    arn_unpack8(pvs[0], sumf);
#pragma unroll
    for (int p = 1; p < kNRank; ++p) {
      arn_unpack8(pvs[p], pf);
#pragma unroll
      for (int i = 0; i < 8; ++i) sumf[i] += pf[i];
    }
    const uint4 pub = arn_sanitize_u4(arn_pack8(sumf));
    // Re-unpack packed FP16 sum so all 4 ranks add identical values to residual.
    arn_unpack8(pub, sumf);
    // Broadcast sum to peers' own channels (unused during Phase 1 scatter).
#pragma unroll
    for (int p = 0; p < kNRank; ++p) {
      if (p != kRank) {
        char* dst = reinterpret_cast<char*>(static_cast<uintptr_t>(ctx.peers[p])) +
                    slot_off + static_cast<size_t>(p) * kChanBytes;
        arn_st_vol_v4(dst + pack * sizeof(uint4), pub);
      }
    }
    // Clear local inbound scatter channels back to sentinel.
#pragma unroll
    for (int p = 0; p < kNRank; ++p) {
      if (p != kRank) {
        arn_st_vol_v4(
            local + static_cast<size_t>(p) * kChanBytes + pack * sizeof(uint4),
            sent);
      }
    }
  } else {
    void* src_p = local + static_cast<size_t>(kRank) * kChanBytes + pack * sizeof(uint4);
    uint4 pub = arn_ld_vol_v4(src_p);
    if (arn_has_sent_u4(pub)) {
      const unsigned long long t0 = arn_gtime();
      do {
        if (arn_gtime() - t0 > kTrapNs) __trap();
        pub = arn_ld_vol_v4(src_p);
      } while (arn_has_sent_u4(pub));
    }
    arn_st_vol_v4(src_p, sent);
    arn_unpack8(pub, sumf);
  }

  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    sumf[i] += rf[i];
    ss = fmaf(sumf[i], sumf[i], ss);
  }

  float4* ro = reinterpret_cast<float4*>(res_out) + pack * 2;
  ro[0] = make_float4(sumf[0], sumf[1], sumf[2], sumf[3]);
  ro[1] = make_float4(sumf[4], sumf[5], sumf[6], sumf[7]);

  const float inv = rsqrtf(arn_bsum640(ss, sm) * (1.0f / static_cast<float>(kHidden)) + eps);
  float ov[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    ov[i] = sumf[i] * inv * (1.0f + wf[i]);
  }
  reinterpret_cast<uint4*>(out)[pack] = arn_pack8(ov);

  __syncthreads();
  if (tid == 0) arn_advance_epoch_last_cta(ctx.state, ep, static_cast<uint32_t>(M));
}

template <typename WeightT, bool kResFp16>
void launch_arn_rank(
    const ArnContext& ctx,
    const __half* inp,
    const void* res_in,
    const WeightT* weight,
    __half* out,
    float* res_out,
    float eps,
    int M,
    cudaStream_t stream) {
  switch (ctx.rank) {
    case 0:
      k_sm70_tp4_arn<WeightT, kResFp16, 0><<<M, kNV, 0, stream>>>(
          ctx, inp, res_in, weight, out, res_out, eps, M);
      break;
    case 1:
      k_sm70_tp4_arn<WeightT, kResFp16, 1><<<M, kNV, 0, stream>>>(
          ctx, inp, res_in, weight, out, res_out, eps, M);
      break;
    case 2:
      k_sm70_tp4_arn<WeightT, kResFp16, 2><<<M, kNV, 0, stream>>>(
          ctx, inp, res_in, weight, out, res_out, eps, M);
      break;
    case 3:
      k_sm70_tp4_arn<WeightT, kResFp16, 3><<<M, kNV, 0, stream>>>(
          ctx, inp, res_in, weight, out, res_out, eps, M);
      break;
    default:
      TORCH_CHECK(false, "sm70_tp4_arn: invalid rank ", ctx.rank);
  }
}

int64_t sm70_tp4_arn_alloc_buf() {
  void* ptr = nullptr;
  C10_CUDA_CHECK(cudaMalloc(&ptr, kBufBytes));
  C10_CUDA_CHECK(cudaMemset(ptr, 0x7F, kBufBytes));
  return static_cast<int64_t>(reinterpret_cast<uintptr_t>(ptr));
}

torch::Tensor sm70_tp4_arn_ipc_handle(int64_t ptr) {
  cudaIpcMemHandle_t h;
  C10_CUDA_CHECK(cudaIpcGetMemHandle(&h, reinterpret_cast<void*>(static_cast<uintptr_t>(ptr))));
  auto t = torch::empty({static_cast<int64_t>(sizeof(h))}, torch::kUInt8);
  std::memcpy(t.data_ptr<uint8_t>(), &h, sizeof(h));
  return t;
}

int64_t sm70_tp4_arn_ipc_open(torch::Tensor handle) {
  TORCH_CHECK(handle.is_cpu() && handle.scalar_type() == torch::kUInt8 &&
              handle.numel() == static_cast<int64_t>(sizeof(cudaIpcMemHandle_t)),
              "sm70_tp4_arn_ipc_open: invalid IPC handle tensor");
  cudaIpcMemHandle_t h;
  std::memcpy(&h, handle.data_ptr<uint8_t>(), sizeof(h));
  void* ptr = nullptr;
  C10_CUDA_CHECK(cudaIpcOpenMemHandle(&ptr, h, cudaIpcMemLazyEnablePeerAccess));
  return static_cast<int64_t>(reinterpret_cast<uintptr_t>(ptr));
}

int64_t sm70_tp4_arn_init(std::vector<int64_t> ptrs, int64_t rank) {
  TORCH_CHECK(ptrs.size() == kNRank && rank >= 0 && rank < kNRank,
              "sm70_tp4_arn_init: expected 4 peer pointers and rank in 0..3");
  auto* ctx = new ArnContext();
  for (int i = 0; i < kNRank; ++i) ctx->peers[i] = static_cast<uint64_t>(ptrs[i]);
  ctx->rank = static_cast<int>(rank);
  ArnDevState* st = nullptr;
  C10_CUDA_CHECK(cudaMalloc(&st, sizeof(ArnDevState)));
  C10_CUDA_CHECK(cudaMemset(st, 0, sizeof(ArnDevState)));
  ctx->state = st;
  return static_cast<int64_t>(reinterpret_cast<uintptr_t>(ctx));
}

void sm70_tp4_arn_run(
    int64_t ctx_handle,
    torch::Tensor inp,
    torch::Tensor res,
    torch::Tensor weight,
    double eps,
    torch::Tensor out,
    torch::Tensor res_out) {
  TORCH_CHECK(ctx_handle != 0, "sm70_tp4_arn_run: null context");
  const auto* ctx = reinterpret_cast<const ArnContext*>(static_cast<uintptr_t>(ctx_handle));
  TORCH_CHECK(inp.is_cuda() && inp.scalar_type() == torch::kHalf && inp.is_contiguous() &&
              inp.dim() == 2 && inp.size(0) >= 1 && inp.size(0) <= kMaxM &&
              inp.size(1) == kHidden,
              "sm70_tp4_arn_run: expected contiguous FP16 [1..64, 5120] input");
  TORCH_CHECK(res.is_cuda() && res.is_contiguous() && res.sizes() == inp.sizes() &&
              (res.scalar_type() == torch::kFloat || res.scalar_type() == torch::kHalf),
              "sm70_tp4_arn_run: expected contiguous FP32/FP16 residual matching input");
  TORCH_CHECK(weight.is_cuda() && weight.is_contiguous() && weight.numel() == kHidden &&
              (weight.scalar_type() == torch::kHalf || weight.scalar_type() == torch::kFloat),
              "sm70_tp4_arn_run: expected contiguous FP16/FP32 weight[5120]");
  TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.scalar_type() == torch::kHalf &&
              out.sizes() == inp.sizes(),
              "sm70_tp4_arn_run: expected contiguous FP16 output");
  TORCH_CHECK(res_out.is_cuda() && res_out.is_contiguous() &&
              res_out.scalar_type() == torch::kFloat && res_out.sizes() == inp.sizes(),
              "sm70_tp4_arn_run: expected contiguous FP32 residual output");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(inp.data_ptr()) & 15) == 0 &&
              (reinterpret_cast<uintptr_t>(res.data_ptr()) & 15) == 0 &&
              (reinterpret_cast<uintptr_t>(weight.data_ptr()) & 15) == 0 &&
              (reinterpret_cast<uintptr_t>(out.data_ptr()) & 15) == 0 &&
              (reinterpret_cast<uintptr_t>(res_out.data_ptr()) & 15) == 0,
              "sm70_tp4_arn_run: 16-byte alignment required");

  const c10::cuda::CUDAGuard guard(inp.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  const int M = static_cast<int>(inp.size(0));
  const auto* inp_p = reinterpret_cast<const __half*>(inp.data_ptr<at::Half>());
  auto* out_p = reinterpret_cast<__half*>(out.data_ptr<at::Half>());
  auto* res_out_p = res_out.data_ptr<float>();

  const bool res_fp16 = (res.scalar_type() == torch::kHalf);
  if (weight.scalar_type() == torch::kHalf) {
    const auto* w_p = reinterpret_cast<const __half*>(weight.data_ptr<at::Half>());
    if (res_fp16) {
      launch_arn_rank<__half, true>(*ctx, inp_p, res.data_ptr(), w_p, out_p, res_out_p, static_cast<float>(eps), M, stream);
    } else {
      launch_arn_rank<__half, false>(*ctx, inp_p, res.data_ptr(), w_p, out_p, res_out_p, static_cast<float>(eps), M, stream);
    }
  } else {
    const auto* w_p = weight.data_ptr<float>();
    if (res_fp16) {
      launch_arn_rank<float, true>(*ctx, inp_p, res.data_ptr(), w_p, out_p, res_out_p, static_cast<float>(eps), M, stream);
    } else {
      launch_arn_rank<float, false>(*ctx, inp_p, res.data_ptr(), w_p, out_p, res_out_p, static_cast<float>(eps), M, stream);
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(_C, m) {
  m.def("sm70_tp4_arn_alloc_buf() -> int", &sm70_tp4_arn_alloc_buf);
  m.def("sm70_tp4_arn_ipc_handle(int ptr) -> Tensor", &sm70_tp4_arn_ipc_handle);
  m.def("sm70_tp4_arn_ipc_open(Tensor handle) -> int", &sm70_tp4_arn_ipc_open);
  m.def("sm70_tp4_arn_init(int[] ptrs, int rank) -> int", &sm70_tp4_arn_init);
  m.def(
      "sm70_tp4_arn_run(int ctx, Tensor inp, Tensor res, Tensor weight, "
      "float eps, Tensor(a!) out, Tensor(b!) res_out) -> ()");
}

TORCH_LIBRARY_IMPL(_C, CUDA, m) {
  m.impl("sm70_tp4_arn_run", &sm70_tp4_arn_run);
}
