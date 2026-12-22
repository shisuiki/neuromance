// SPDX-License-Identifier: Apache-2.0
// NEUROMANCE native Volta (sm_70) 1-bit Hadamard Draft Screen + Exact VQ8 Top-K Rerank
// for H = 6656 (Muse-Glimmer-1.5-30B + DFlash2 CandidateSelector).
//
// Replaces full 347 MB/rank VQ8 lm_head scans on DFlash2 draft queries (M = 1..32) with:
//   1. Fast block-diagonal Walsh-Hadamard rotation (13 x 512) + 4-bit signed bit-plane packing.
//   2. Coalesced 1-bit sign-code popcount scan (42 MB/rank, 8.25x less HBM traffic) selecting
//      per-CTA top-NC candidates per query row.
//   3. Exact VQ8 (G=64) dot-product rerank over the top-KEEP (default 96) unique candidates
//      reading the existing lm_head (vq_q8, vq_d) directly with ZERO extra weight copy.

#include "sm70_volta_check.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <pybind11/pybind11.h>
#include <torch/extension.h>

#include <cmath>
#include <cstdint>

namespace py = pybind11;

namespace {

constexpr int kHD = 6656;
constexpr int kNBlk = 13;        // 13 x 512 = 6656
constexpr int kBlkDim = 512;
constexpr int kNWords = 208;     // 6656 / 32 = 208 uint32 words
constexpr int kMaxBM = 8;

__device__ __forceinline__ void unpack8_h2(const uint4& u, float (&f)[8]) {
  const __half2* h = reinterpret_cast<const __half2*>(&u);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 t = __half22float2(h[i]);
    f[2 * i] = t.x;
    f[2 * i + 1] = t.y;
  }
}

// ---------------------------------------------------------------------------
// Kernel 1: In-GPU 13x512 Walsh-Hadamard rotation + 4-bit offset-binary
//           bit-plane packing for query rows X [R, 6656] FP16.
//   q_i = clamp(round(7 * r / max|r|), -7, 7), u4 = q_i + 7 in [0..14]
//   Stores planes[r, p, w] (p in 0..3, w in 0..207) and row_sum_qi[r].
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 2)
k_rotate_and_pack_q_h6656(
    const __half* __restrict__ X,          // [R, 6656]
    const uint32_t* __restrict__ D_bits,   // [208] sign bits (1 = -1, 0 = +1)
    uint32_t* __restrict__ q_planes,       // [R, 4, 208]
    float* __restrict__ q_scale,           // [R]
    float* __restrict__ q_sum_qi,          // [R]
    int R) {
  __shared__ float s_buf[kBlkDim];         // 512 floats (2 KB)
  __shared__ float s_rot[kHD];             // 6656 floats (26.6 KB)
  __shared__ float s_max[8];

  const int r = blockIdx.x;
  if (r >= R) return;
  const int tid = threadIdx.x;             // 0..255
  const __half* x_row = X + static_cast<size_t>(r) * kHD;

  float local_max = 0.0f;
  constexpr float kInvSqrt512 = 0.04419417382415922f;  // 1 / sqrt(512)

  for (int b = 0; b < kNBlk; ++b) {
    const int base = b * kBlkDim;
    // Load 2 elements per thread (512 total), multiply by D signs.
    const int i0 = tid;
    const int i1 = tid + 256;
    const int w0 = (base + i0) >> 5;
    const int w1 = (base + i1) >> 5;
    const float sgn0 = ((D_bits[w0] >> ((base + i0) & 31)) & 1u) ? -1.0f : 1.0f;
    const float sgn1 = ((D_bits[w1] >> ((base + i1) & 31)) & 1u) ? -1.0f : 1.0f;
    s_buf[i0] = __half2float(x_row[base + i0]) * sgn0;
    s_buf[i1] = __half2float(x_row[base + i1]) * sgn1;
    __syncthreads();

    // 9-stage in-place Walsh-Hadamard transform of length 512.
    for (int step = 1; step < kBlkDim; step <<= 1) {
      const int pair = (tid / step) * (step << 1) + (tid % step);
      const float a = s_buf[pair];
      const float c = s_buf[pair + step];
      __syncthreads();
      s_buf[pair] = a + c;
      s_buf[pair + step] = a - c;
      __syncthreads();
    }

    const float v0 = s_buf[i0] * kInvSqrt512;
    const float v1 = s_buf[i1] * kInvSqrt512;
    s_rot[base + i0] = v0;
    s_rot[base + i1] = v1;
    local_max = fmaxf(local_max, fmaxf(fabsf(v0), fabsf(v1)));
    __syncthreads();
  }

  // Block-wide max(|r|).
  const int lane = tid & 31;
  const int warp = tid >> 5;
#pragma unroll
  for (int o = 16; o >= 1; o >>= 1) local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, o));
  if (lane == 0) s_max[warp] = local_max;
  __syncthreads();
  if (warp == 0) {
    float m = (lane < 8) ? s_max[lane] : 0.0f;
#pragma unroll
    for (int o = 4; o >= 1; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) s_max[0] = m;
  }
  __syncthreads();

  const float amax = fmaxf(s_max[0], 1e-8f);
  const float inv_s = 7.0f / amax;
  const float scale = amax / 7.0f;
  if (tid == 0) q_scale[r] = scale;

  // Quantize to signed 4-bit q_i in [-7..7] -> u4 = q_i + 7 in [0..14] and pack 4 bit-planes.
  // Threads 0..207 each pack one 32-bit word (32 consecutive dims)!
  float my_sum_qi = 0.0f;
  if (tid < kNWords) {
    uint32_t p0 = 0u, p1 = 0u, p2 = 0u, p3 = 0u;
    const int base = tid << 5;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
      int qi = __float2int_rn(s_rot[base + j] * inv_s);
      qi = max(-7, min(7, qi));
      my_sum_qi += static_cast<float>(qi);
      const uint32_t u4 = static_cast<uint32_t>(qi + 7);
      p0 |= ((u4 & 1u) << j);
      p1 |= (((u4 >> 1) & 1u) << j);
      p2 |= (((u4 >> 2) & 1u) << j);
      p3 |= (((u4 >> 3) & 1u) << j);
    }
    uint32_t* qp = q_planes + static_cast<size_t>(r) * (4 * kNWords);
    qp[0 * kNWords + tid] = p0;
    qp[1 * kNWords + tid] = p1;
    qp[2 * kNWords + tid] = p2;
    qp[3 * kNWords + tid] = p3;
  }

  // Reduce sum_qi across all 256 threads.
#pragma unroll
  for (int o = 16; o >= 1; o >>= 1) my_sum_qi += __shfl_xor_sync(0xffffffffu, my_sum_qi, o);
  if (lane == 0) s_max[warp] = my_sum_qi;
  __syncthreads();
  if (warp == 0) {
    float s = (lane < 8) ? s_max[lane] : 0.0f;
#pragma unroll
    for (int o = 4; o >= 1; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (lane == 0) q_sum_qi[r] = s;
  }
}

// ---------------------------------------------------------------------------
// Kernel 2: Coalesced 1-bit Popcount Screen over packed codes [V/32, 208, 32]
//   Each block scans a slice of vocab tiles for a chunk of BM <= 8 query rows
//   and emits its top-NC candidate vocab IDs + screen scores per query row.
// ---------------------------------------------------------------------------
template <int kBM, int kNC>
__global__ void __launch_bounds__(256, 2)
k_screen_popc_h6656(
    const uint32_t* __restrict__ codes,     // [V/32, 208, 32] uint32 (bit=1 => +1, 0 => -1)
    const float* __restrict__ rowf,         // [V]
    const float* __restrict__ row_popc,     // [V] (popcount of +1 bits in row)
    const uint32_t* __restrict__ q_planes,  // [R, 4, 208]
    const float* __restrict__ q_scale,      // [R]
    const float* __restrict__ q_sum_qi,     // [R]
    int32_t* __restrict__ cand_ids,         // [R, gridX, kNC]
    float* __restrict__ cand_scores,        // [R, gridX, kNC]
    int V,
    int R,
    int r0,
    int gridX) {
  // Shared memory holds all 4 bit-planes for kBM query rows: kBM * 4 * 208 * 4 B (<= 26.6 KB).
  __shared__ uint32_t s_qp[kBM][4][kNWords];
  __shared__ float s_qs[kBM];
  __shared__ float s_qsum[kBM];
  // Scratch for warp -> CTA top-k selection (8 warps x kNC? Actually 256 threads -> shared reduce).
  __shared__ float s_best_v[256];
  __shared__ int32_t s_best_i[256];

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int r_cnt = min(kBM, R - r0);

  // Load query bit-planes into shared memory once per CTA.
  const int total_words = r_cnt * 4 * kNWords;
  for (int idx = tid; idx < total_words; idx += 256) {
    const int rm = idx / (4 * kNWords);
    const int rem = idx - rm * (4 * kNWords);
    const int p = rem / kNWords;
    const int w = rem - p * kNWords;
    s_qp[rm][p][w] = q_planes[static_cast<size_t>(r0 + rm) * (4 * kNWords) + rem];
  }
  if (tid < r_cnt) {
    s_qs[tid] = q_scale[r0 + tid];
    s_qsum[tid] = q_sum_qi[r0 + tid];
  }
  __syncthreads();

  // Per-thread top-2 tracker for each of the kBM query rows (only 2*kBM*2 regs!).
  // Since 256 threads each maintain their best 2 rows, the CTA sees 512 candidates per row
  // and extracts the exact CTA top-kNC in shared memory!
  float top1_v[kBM], top2_v[kBM];
  int32_t top1_i[kBM], top2_i[kBM];
#pragma unroll
  for (int m = 0; m < kBM; ++m) {
    top1_v[m] = -INFINITY; top1_i[m] = -1;
    top2_v[m] = -INFINITY; top2_i[m] = -1;
  }

  const int n_tiles = V >> 5;  // V / 32
  const int tiles_per_cta = (n_tiles + gridX - 1) / gridX;
  const int t_start = blockIdx.x * tiles_per_cta;
  const int t_end = min(n_tiles, t_start + tiles_per_cta);

  // Each of the 8 warps processes distinct 32-row tiles (`t = t_start + warp; t < t_end; t += 8`).
  for (int t = t_start + warp; t < t_end; t += 8) {
    const int v = (t << 5) + lane;
    const uint32_t* tile_ptr = codes + static_cast<size_t>(t) * (kNWords * 32) + lane;

    int32_t acc0[kBM], acc1[kBM], acc2[kBM], acc3[kBM];
#pragma unroll
    for (int m = 0; m < kBM; ++m) {
      acc0[m] = 0; acc1[m] = 0; acc2[m] = 0; acc3[m] = 0;
    }

    for (int w = 0; w < kNWords; ++w) {
      const uint32_t cw = tile_ptr[w * 32];
#pragma unroll
      for (int m = 0; m < kBM; ++m) {
        acc0[m] += __popc(cw & s_qp[m][0][w]);
        acc1[m] += __popc(cw & s_qp[m][1][w]);
        acc2[m] += __popc(cw & s_qp[m][2][w]);
        acc3[m] += __popc(cw & s_qp[m][3][w]);
      }
    }

    const float rf = __ldg(rowf + v);
    const float rpop = __ldg(row_popc + v);
#pragma unroll
    for (int m = 0; m < kBM; ++m) {
      if (m < r_cnt) {
        const float dot_u4 = static_cast<float>(acc0[m] + (acc1[m] << 1) + (acc2[m] << 2) + (acc3[m] << 3));
        const float dot_signed = 2.0f * dot_u4 - 14.0f * rpop - s_qsum[m];
        const float sc = rf * s_qs[m] * dot_signed;
        if (sc > top1_v[m]) {
          top2_v[m] = top1_v[m]; top2_i[m] = top1_i[m];
          top1_v[m] = sc;        top1_i[m] = v;
        } else if (sc > top2_v[m]) {
          top2_v[m] = sc;        top2_i[m] = v;
        }
      }
    }
  }

  // Extract CTA top-kNC per query row using fast iterative argmax over 256 threads
  // (refilling winning thread from its top2 slot!).
  for (int m = 0; m < r_cnt; ++m) {
    float cur_v = top1_v[m];
    int32_t cur_i = top1_i[m];
    bool used_top2 = false;
    const size_t out_base = (static_cast<size_t>(r0 + m) * gridX + blockIdx.x) * kNC;

    for (int c = 0; c < kNC; ++c) {
      s_best_v[tid] = cur_v;
      s_best_i[tid] = cur_i;
      __syncthreads();

      // Tree reduction across 256 threads to find max (value, index, winner_tid).
      for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
          const float ov = s_best_v[tid + stride];
          const int32_t oi = s_best_i[tid + stride];
          if (ov > s_best_v[tid] || (ov == s_best_v[tid] && oi < s_best_i[tid])) {
            s_best_v[tid] = ov;
            s_best_i[tid] = oi;
          }
        }
        __syncthreads();
      }
      const float win_v = s_best_v[0];
      const int32_t win_i = s_best_i[0];
      if (tid == 0) {
        cand_scores[out_base + c] = win_v;
        cand_ids[out_base + c] = win_i;
      }
      if (cur_i == win_i && cur_v == win_v) {
        if (!used_top2) {
          cur_v = top2_v[m];
          cur_i = top2_i[m];
          used_top2 = true;
        } else {
          cur_v = -INFINITY;
          cur_i = -1;
        }
      }
      __syncthreads();
    }
  }
}

// ---------------------------------------------------------------------------
// Kernel 3: Exact VQ8 (G=64) Dot-Product Rerank over selected candidate IDs
//   Reads existing lm_head (vq_q8 [V, 6656], vq_d [V, 104]) directly!
//   grid = (R, KEEP), block = 128 (4 warps cooperatively reduce K=6656).
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 4)
k_rerank_vq8_g64_h6656(
    const __half* __restrict__ X,          // [R, 6656]
    const int8_t* __restrict__ Q8,         // [V, 6656]
    const __half* __restrict__ D16,        // [V, 104]
    const int32_t* __restrict__ cand_ids,  // [R, KEEP]
    float* __restrict__ cand_logits,       // [R, KEEP]
    int V,
    int KEEP) {
  __shared__ float sm[4];
  const int r = blockIdx.x;
  const int k_idx = blockIdx.y;
  const int tid = threadIdx.x;
  const int cid = cand_ids[static_cast<size_t>(r) * KEEP + k_idx];
  if (cid < 0 || cid >= V) {
    if (tid == 0) cand_logits[static_cast<size_t>(r) * KEEP + k_idx] = -INFINITY;
    return;
  }

  const __half* x_row = X + static_cast<size_t>(r) * kHD;
  const int8_t* q_row = Q8 + static_cast<size_t>(cid) * kHD;
  const __half* d_row = D16 + static_cast<size_t>(cid) * (kHD / 64);

  // 128 threads x 8 elems/iter -> 1024 elems/iter across K=6656 (7 iters; 6656/8 = 832 chunks).
  float acc = 0.0f;
  for (int ch = tid; ch < (kHD / 8); ch += 128) {
    const int k_off = ch << 3;
    const float sc = __half2float(__ldg(d_row + (k_off >> 6)));
    // Load 8 int8s as uint2, 8 halves as uint4.
    const uint2 q_u2 = *reinterpret_cast<const uint2*>(q_row + k_off);
    const int8_t* qb = reinterpret_cast<const int8_t*>(&q_u2);
    float xf[8];
    unpack8_h2(*reinterpret_cast<const uint4*>(x_row + k_off), xf);
    float blk = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      blk = fmaf(xf[i], static_cast<float>(qb[i]), blk);
    }
    acc = fmaf(blk, sc, acc);
  }

  const int lane = tid & 31;
  const int warp = tid >> 5;
#pragma unroll
  for (int o = 16; o >= 1; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
  if (lane == 0) sm[warp] = acc;
  __syncthreads();
  if (tid == 0) {
    cand_logits[static_cast<size_t>(r) * KEEP + k_idx] = sm[0] + sm[1] + sm[2] + sm[3];
  }
}

void screen_and_rerank_h6656_op(
    const torch::Tensor& x,           // [R, 6656] fp16
    const torch::Tensor& codes,       // [V/32, 208, 32] uint32 (passed as int32)
    const torch::Tensor& rowf,        // [V] fp32
    const torch::Tensor& row_popc,    // [V] fp32
    const torch::Tensor& d_bits,      // [208] int32
    const torch::Tensor& q_planes,    // [R, 4, 208] int32 scratch
    const torch::Tensor& q_scale,     // [R] fp32 scratch
    const torch::Tensor& q_sum_qi,    // [R] fp32 scratch
    torch::Tensor& cand_ids,          // [R, gridX, nc] int32
    torch::Tensor& cand_scores,       // [R, gridX, nc] fp32
    int64_t grid_x,
    int64_t nc) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kFloat16 && x.is_contiguous() && x.size(1) == kHD);
  const int R = static_cast<int>(x.size(0));
  const int V = static_cast<int>(rowf.size(0));
  if (R == 0 || V == 0) return;

  const at::cuda::OptionalCUDAGuard guard(x.device());
  cudaStream_t st = at::cuda::getCurrentCUDAStream();

  k_rotate_and_pack_q_h6656<<<R, 256, 0, st>>>(
      reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
      reinterpret_cast<const uint32_t*>(d_bits.data_ptr<int32_t>()),
      reinterpret_cast<uint32_t*>(q_planes.data_ptr<int32_t>()),
      q_scale.data_ptr<float>(),
      q_sum_qi.data_ptr<float>(),
      R);

  TORCH_CHECK(nc == 4 || nc == 8, "nc must be 4 or 8");
  for (int r0 = 0; r0 < R; r0 += kMaxBM) {
    const int rem = R - r0;
    if (nc == 4) {
      if (rem <= 1)      k_screen_popc_h6656<1, 4><<<(unsigned)grid_x, 256, 0, st>>>(
          reinterpret_cast<const uint32_t*>(codes.data_ptr<int32_t>()), rowf.data_ptr<float>(), row_popc.data_ptr<float>(),
          reinterpret_cast<const uint32_t*>(q_planes.data_ptr<int32_t>()), q_scale.data_ptr<float>(), q_sum_qi.data_ptr<float>(),
          cand_ids.data_ptr<int32_t>(), cand_scores.data_ptr<float>(), V, R, r0, (int)grid_x);
      else if (rem <= 4) k_screen_popc_h6656<4, 4><<<(unsigned)grid_x, 256, 0, st>>>(
          reinterpret_cast<const uint32_t*>(codes.data_ptr<int32_t>()), rowf.data_ptr<float>(), row_popc.data_ptr<float>(),
          reinterpret_cast<const uint32_t*>(q_planes.data_ptr<int32_t>()), q_scale.data_ptr<float>(), q_sum_qi.data_ptr<float>(),
          cand_ids.data_ptr<int32_t>(), cand_scores.data_ptr<float>(), V, R, r0, (int)grid_x);
      else               k_screen_popc_h6656<8, 4><<<(unsigned)grid_x, 256, 0, st>>>(
          reinterpret_cast<const uint32_t*>(codes.data_ptr<int32_t>()), rowf.data_ptr<float>(), row_popc.data_ptr<float>(),
          reinterpret_cast<const uint32_t*>(q_planes.data_ptr<int32_t>()), q_scale.data_ptr<float>(), q_sum_qi.data_ptr<float>(),
          cand_ids.data_ptr<int32_t>(), cand_scores.data_ptr<float>(), V, R, r0, (int)grid_x);
    } else {
      if (rem <= 1)      k_screen_popc_h6656<1, 8><<<(unsigned)grid_x, 256, 0, st>>>(
          reinterpret_cast<const uint32_t*>(codes.data_ptr<int32_t>()), rowf.data_ptr<float>(), row_popc.data_ptr<float>(),
          reinterpret_cast<const uint32_t*>(q_planes.data_ptr<int32_t>()), q_scale.data_ptr<float>(), q_sum_qi.data_ptr<float>(),
          cand_ids.data_ptr<int32_t>(), cand_scores.data_ptr<float>(), V, R, r0, (int)grid_x);
      else if (rem <= 4) k_screen_popc_h6656<4, 8><<<(unsigned)grid_x, 256, 0, st>>>(
          reinterpret_cast<const uint32_t*>(codes.data_ptr<int32_t>()), rowf.data_ptr<float>(), row_popc.data_ptr<float>(),
          reinterpret_cast<const uint32_t*>(q_planes.data_ptr<int32_t>()), q_scale.data_ptr<float>(), q_sum_qi.data_ptr<float>(),
          cand_ids.data_ptr<int32_t>(), cand_scores.data_ptr<float>(), V, R, r0, (int)grid_x);
      else               k_screen_popc_h6656<8, 8><<<(unsigned)grid_x, 256, 0, st>>>(
          reinterpret_cast<const uint32_t*>(codes.data_ptr<int32_t>()), rowf.data_ptr<float>(), row_popc.data_ptr<float>(),
          reinterpret_cast<const uint32_t*>(q_planes.data_ptr<int32_t>()), q_scale.data_ptr<float>(), q_sum_qi.data_ptr<float>(),
          cand_ids.data_ptr<int32_t>(), cand_scores.data_ptr<float>(), V, R, r0, (int)grid_x);
    }
  }
}

void rerank_vq8_g64_h6656_op(
    const torch::Tensor& x,
    const torch::Tensor& vq_q8,
    const torch::Tensor& vq_d,
    const torch::Tensor& cand_ids,
    torch::Tensor& cand_logits) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kFloat16 && x.is_contiguous() && x.size(1) == kHD);
  const int R = static_cast<int>(x.size(0));
  const int V = static_cast<int>(vq_q8.size(0));
  const int KEEP = static_cast<int>(cand_ids.size(1));
  if (R == 0 || KEEP == 0) return;

  const at::cuda::OptionalCUDAGuard guard(x.device());
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  dim3 grid(static_cast<unsigned>(R), static_cast<unsigned>(KEEP));
  k_rerank_vq8_g64_h6656<<<grid, 128, 0, st>>>(
      reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
      vq_q8.data_ptr<int8_t>(),
      reinterpret_cast<const __half*>(vq_d.data_ptr<at::Half>()),
      cand_ids.data_ptr<int32_t>(),
      cand_logits.data_ptr<float>(),
      V, KEEP);
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("screen_h6656", &screen_and_rerank_h6656_op,
        "13x512 Hadamard 1-bit popcount draftscreen over H=6656 vocab shard");
  m.def("rerank_vq8_h6656", &rerank_vq8_g64_h6656_op,
        "Exact VQ8 G=64 dot-product rerank over top-KEEP candidates (H=6656)");
}
