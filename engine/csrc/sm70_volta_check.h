// SPDX-License-Identifier: Apache-2.0
// NEUROMANCE Volta (sm_70) device capability helper that recognizes both native
// CUDA 12 (7.0) and CUDA 13 + volta-forever (spoofed 7.5/8.0 on V100/GV100/TITAN V).
// Uses ABI-invariant cudaDeviceGetAttribute() for scalar device attributes so
// nvcc 12.x sm_70 cubins never misread CUDA 13's shrunken cudaDeviceProp struct.
#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include <cstring>

namespace vllm::sm70 {

inline int device_attr(int device, cudaDeviceAttr attr) {
  if (device < 0) {
    if (cudaGetDevice(&device) != cudaSuccess) {
      return 0;
    }
  }
  int val = 0;
  if (cudaDeviceGetAttribute(&val, attr, device) != cudaSuccess) {
    return 0;
  }
  return val;
}

inline int sm_count(int device = -1) {
  return device_attr(device, cudaDevAttrMultiProcessorCount);
}

inline size_t optin_smem_bytes(int device = -1) {
  int val = device_attr(device, cudaDevAttrMaxSharedMemoryPerBlockOptin);
  return val > 0 ? static_cast<size_t>(val) : 0;
}

inline bool is_volta_name(const char* name) {
  return name != nullptr && (std::strstr(name, "V100") != nullptr ||
                             std::strstr(name, "GV100") != nullptr ||
                             std::strstr(name, "TITAN V") != nullptr);
}

inline bool is_volta_device(int device = -1) {
  if (device < 0) {
    if (cudaGetDevice(&device) != cudaSuccess) {
      return false;
    }
  }
  const int major = device_attr(device, cudaDevAttrComputeCapabilityMajor);
  const int minor = device_attr(device, cudaDevAttrComputeCapabilityMinor);
  if (major == 7 && minor == 0) {
    return true;
  }
  if ((major == 7 && minor == 5) || (major == 8 && minor == 0)) {
    cudaDeviceProp props{};
    if (cudaGetDeviceProperties(&props, device) == cudaSuccess) {
      return is_volta_name(props.name);
    }
  }
  return false;
}

inline bool is_volta_props(const cudaDeviceProp& props) {
  // Query major/minor via cudaDeviceGetAttribute (ABI-invariant across CUDA
  // 12/13); props.name is at struct offset 0 in every CUDA version.
  int dev = -1;
  if (cudaGetDevice(&dev) == cudaSuccess) {
    const int major = device_attr(dev, cudaDevAttrComputeCapabilityMajor);
    const int minor = device_attr(dev, cudaDevAttrComputeCapabilityMinor);
    if (major == 7 && minor == 0) {
      return true;
    }
    if ((major == 7 && minor == 5) || (major == 8 && minor == 0)) {
      return is_volta_name(props.name);
    }
    return false;
  }
  if (props.major == 7 && props.minor == 0) {
    return true;
  }
  if ((props.major == 7 && props.minor == 5) ||
      (props.major == 8 && props.minor == 0)) {
    return is_volta_name(props.name);
  }
  return false;
}

inline bool is_volta_props(const cudaDeviceProp* props) {
  return props != nullptr && is_volta_props(*props);
}

}  // namespace vllm::sm70
