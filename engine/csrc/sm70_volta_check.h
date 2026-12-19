// SPDX-License-Identifier: Apache-2.0
// NEUROMANCE Volta (sm_70) device capability helper that recognizes both native
// CUDA 12 (7.0) and CUDA 13 + volta-forever (spoofed 7.5/8.0 on V100/GV100/TITAN V).
#pragma once

#include <cuda_runtime.h>
#include <cstring>

namespace vllm::sm70 {

inline bool is_volta_props(const cudaDeviceProp& props) {
  if (props.major == 7 && props.minor == 0) {
    return true;
  }
  if ((props.major == 7 && props.minor == 5) ||
      (props.major == 8 && props.minor == 0)) {
    const char* name = props.name;
    if (name && (std::strstr(name, "V100") != nullptr ||
                 std::strstr(name, "GV100") != nullptr ||
                 std::strstr(name, "TITAN V") != nullptr)) {
      return true;
    }
  }
  return false;
}

inline bool is_volta_props(const cudaDeviceProp* props) {
  return props != nullptr && is_volta_props(*props);
}

inline bool is_volta_device(int device) {
  cudaDeviceProp props{};
  if (cudaGetDeviceProperties(&props, device) != cudaSuccess) {
    return false;
  }
  return is_volta_props(props);
}

}  // namespace vllm::sm70
