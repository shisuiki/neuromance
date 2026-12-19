#pragma once
#include <cuda_runtime.h>
#include <cstring>

static inline bool flash_v100_is_volta(const cudaDeviceProp* p) {
  if (!p) return false;
  if (p->major == 7 && p->minor == 0) return true;
  if ((p->major == 7 && p->minor == 5) || (p->major == 8 && p->minor == 0)) {
    return std::strstr(p->name, "V100") != nullptr ||
           std::strstr(p->name, "GV100") != nullptr ||
           std::strstr(p->name, "TITAN V") != nullptr;
  }
  return false;
}
