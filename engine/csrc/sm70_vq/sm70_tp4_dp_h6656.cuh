// SPDX-License-Identifier: Apache-2.0
// sm70_tp4_dp_h6656.cuh - 2-slot NaN-sentinel TP4 NVLink P2P DirectPush mailbox
// for Muse-Glimmer-1.5-30B (H = 6656, M <= 64, Volta sm_70, CUDA-graph safe).
//
// Shared header for producer GEMV/HMMA kernels (sm70_vq_dense.cu / sm70_vq_fused_ext.cuh)
// and consumer 1-hop Sandwich Norm receiver (sm70_muse_kernels.cu).
//
// Layout per rank: [2 slots][4 source ranks][64 * 6656 fp16]
//   64 * 6656 * 2 B = 851,968 B/rank/slot (4 KiB aligned)
//   Total per rank: 2 * 4 * 851,968 = 6,815,744 B (6.5 MiB), cudaMalloc'd,
//   pre-filled with 0x7F7F sentinel on init.
#pragma once

#include <cuda_fp16.h>
#include <cstdint>

namespace sm70dp6656 {

constexpr int kNRank = 4;
constexpr int kHidden = 6656;
constexpr int kMaxM = 64;
constexpr int kNV = kHidden / 8;                              // 832 threads (26 warps)
constexpr int kNWarps = 26;
constexpr size_t kStrideV4 = static_cast<size_t>(kMaxM) * kNV;
constexpr size_t kChanBytes = kStrideV4 * sizeof(uint4);      // 851,968 B
constexpr size_t kSlotBytes = static_cast<size_t>(kNRank) * kChanBytes;
constexpr size_t kBufBytes = 2 * kSlotBytes;                  // 6,815,744 B (6.5 MiB)
constexpr uint32_t kSent16 = 0x7F7Fu;
constexpr uint32_t kSent32 = 0x7F7F7F7Fu;
constexpr uint32_t kSanit16 = 0x7E00u;
constexpr unsigned long long kTrapNs = 5000000000ull;         // 5 s deadlock guard

struct DevState {
  uint64_t epoch;
  uint32_t done;
};

struct DpArgs {
  uint64_t peers[kNRank];
  uint64_t state;
  int rank;
};

__device__ __forceinline__ unsigned long long gtime() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

__device__ __forceinline__ uint64_t ld_epoch(uint64_t state_addr) {
  uint64_t v;
  const uint64_t* p = &reinterpret_cast<const DevState*>(static_cast<uintptr_t>(state_addr))->epoch;
  asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ void advance_epoch_last_cta(
    uint64_t state_addr, uint64_t ep, uint32_t n_ctas) {
  DevState* st = reinterpret_cast<DevState*>(static_cast<uintptr_t>(state_addr));
  unsigned old;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
               : "=r"(old) : "l"(&st->done), "r"(1u) : "memory");
  if (old == n_ctas - 1u) {
    asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(&st->done), "r"(0u) : "memory");
    asm volatile("st.release.gpu.global.u64 [%0], %1;" :: "l"(&st->epoch), "l"(ep + 1ull) : "memory");
  }
}

__device__ __forceinline__ uint32_t sanitize_h2(uint32_t u) {
  if ((u & 0xFFFFu) == kSent16) u = (u & 0xFFFF0000u) | kSanit16;
  if ((u >> 16) == kSent16) u = (u & 0x0000FFFFu) | (kSanit16 << 16);
  return u;
}

__device__ __forceinline__ uint4 sanitize_u4(uint4 v) {
  v.x = sanitize_h2(v.x);
  v.y = sanitize_h2(v.y);
  v.z = sanitize_h2(v.z);
  v.w = sanitize_h2(v.w);
  return v;
}

__device__ __forceinline__ bool has_sent_h2(uint32_t u) {
  return ((u & 0xFFFFu) == kSent16) || ((u >> 16) == kSent16);
}

__device__ __forceinline__ bool has_sent_u4(const uint4& v) {
  return has_sent_h2(v.x) || has_sent_h2(v.y) || has_sent_h2(v.z) || has_sent_h2(v.w);
}

__device__ __forceinline__ void st_vol_v4(void* p, const uint4& v) {
  asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};"
               :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

__device__ __forceinline__ uint4 ld_vol_v4(const void* p) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
  return v;
}

// Push one 16-byte (8 fp16) vector at `elem_off_halves` (multiple of 8) to all 4 ranks
// (remote peers first over NVLink, local rank last).
__device__ __forceinline__ void push_u4(
    const DpArgs& dp, int slot, size_t elem_off_halves, uint4 v) {
  v = sanitize_u4(v);
  const size_t byte_off =
      (static_cast<size_t>(slot) * kNRank + static_cast<size_t>(dp.rank)) * kChanBytes +
      elem_off_halves * 2;
#pragma unroll
  for (int i = 1; i <= kNRank; ++i) {
    const int d = (dp.rank + i) & (kNRank - 1);
    st_vol_v4(reinterpret_cast<char*>(static_cast<uintptr_t>(dp.peers[d])) + byte_off, v);
  }
}

// Poll all 4 local channels for `elem_off_halves` (multiple of 8), return in pvs[0..3],
// and reset all 4 local channels to 0x7F7F7F7F sentinel.
__device__ __forceinline__ void poll_and_reset_u4(
    const DpArgs& dp, int slot, size_t elem_off_halves, uint4 (&pvs)[kNRank]) {
  char* local = reinterpret_cast<char*>(static_cast<uintptr_t>(dp.peers[dp.rank]));
  const size_t base_off = static_cast<size_t>(slot) * kSlotBytes + elem_off_halves * 2;
  bool empty = false;
#pragma unroll
  for (int r = 0; r < kNRank; ++r) {
    pvs[r] = ld_vol_v4(local + base_off + static_cast<size_t>(r) * kChanBytes);
    empty |= has_sent_u4(pvs[r]);
  }
  if (empty) {
    const unsigned long long t0 = gtime();
    do {
      if (gtime() - t0 > kTrapNs) __trap();
      empty = false;
#pragma unroll
      for (int r = 0; r < kNRank; ++r) {
        pvs[r] = ld_vol_v4(local + base_off + static_cast<size_t>(r) * kChanBytes);
        empty |= has_sent_u4(pvs[r]);
      }
    } while (empty);
  }
  const uint4 sent = make_uint4(kSent32, kSent32, kSent32, kSent32);
#pragma unroll
  for (int r = 0; r < kNRank; ++r) {
    st_vol_v4(local + base_off + static_cast<size_t>(r) * kChanBytes, sent);
  }
}

__device__ __forceinline__ void unpack8(const uint4& u, float (&f)[8]) {
  const __half2* h = reinterpret_cast<const __half2*>(&u);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 t = __half22float2(h[i]);
    f[2 * i] = t.x;
    f[2 * i + 1] = t.y;
  }
}

__device__ __forceinline__ uint4 pack8(const float (&f)[8]) {
  uint4 u;
  __half2* h = reinterpret_cast<__half2*>(&u);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    h[i] = __floats2half2_rn(f[2 * i], f[2 * i + 1]);
  }
  return u;
}

__device__ __forceinline__ void sum4_f32(const uint4 (&pvs)[kNRank], float (&acc)[8]) {
  unpack8(pvs[0], acc);
#pragma unroll
  for (int r = 1; r < kNRank; ++r) {
    float b[8];
    unpack8(pvs[r], b);
#pragma unroll
    for (int e = 0; e < 8; ++e) acc[e] += b[e];
  }
}

}  // namespace sm70dp6656
