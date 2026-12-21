#pragma once
#include <cuda_runtime.h>
#include <cstring>

// CUDA 12/13 ABI-safe device attribute query: nvcc 12.x compiles native sm_70
// cubins against CUDA 12's cudaDeviceProp layout while CUDA 13 libcudart /
// PyTorch cu130 removes deprecated fields from cudaDeviceProp (shifting major,
// minor, multiProcessorCount, sharedMemPerBlockOptin). Always query scalar
// attributes via cudaDeviceGetAttribute(), whose enum values are ABI-invariant.
static inline int flash_v100_device_attr(int dev, cudaDeviceAttr attr) {
  if (dev < 0) {
    if (cudaGetDevice(&dev) != cudaSuccess) return 0;
  }
  int val = 0;
  if (cudaDeviceGetAttribute(&val, attr, dev) != cudaSuccess) return 0;
  return val;
}

static inline int flash_v100_sm_count(int dev = -1) {
  return flash_v100_device_attr(dev, cudaDevAttrMultiProcessorCount);
}

static inline size_t flash_v100_optin_smem_bytes(int dev = -1) {
  int val =
      flash_v100_device_attr(dev, cudaDevAttrMaxSharedMemoryPerBlockOptin);
  return val > 0 ? static_cast<size_t>(val) : 0;
}

static inline bool flash_v100_is_volta(const cudaDeviceProp* p, int dev = -1) {
  const int major =
      flash_v100_device_attr(dev, cudaDevAttrComputeCapabilityMajor);
  const int minor =
      flash_v100_device_attr(dev, cudaDevAttrComputeCapabilityMinor);
  if (major == 7 && minor == 0) return true;
  if ((major == 7 && minor == 5) || (major == 8 && minor == 0)) {
    // cudaDeviceProp::name[256] is at offset 0 across CUDA 11/12/13.
    const char* name = p ? p->name : nullptr;
    cudaDeviceProp local_prop{};
    if (!name) {
      int d = dev;
      if (d < 0) cudaGetDevice(&d);
      if (cudaGetDeviceProperties(&local_prop, d) == cudaSuccess) {
        name = local_prop.name;
      }
    }
    if (name && (std::strstr(name, "V100") != nullptr ||
                 std::strstr(name, "GV100") != nullptr ||
                 std::strstr(name, "TITAN V") != nullptr)) {
      return true;
    }
  }
  return false;
}
