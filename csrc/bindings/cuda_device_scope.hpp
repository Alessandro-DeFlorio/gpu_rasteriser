// The device guard of the CUDA bindings (ADR 0012). The C++ ops run on the calling thread's current
// device; a Python caller names the device through the arrays, so each binding runs its op inside a
// DeviceScope on the arrays' device. Private to the module: not installed.
#pragma once

#include <cudaTypedefs.h>
#include <cuda_runtime_api.h>

#include <stdexcept>
#include <string>
#include <utility>

namespace tetvox::bindings {

// The CUDA versions that introduced the two driver functions used below, as the names of their
// types in <cudaTypedefs.h> give them. The lookup refuses a version newer than the installed
// driver, so the toolkit's own version (CUDART_VERSION) cannot be passed.
constexpr unsigned int device_get_version = 2000;
constexpr unsigned int primary_ctx_get_state_version = 7000;

inline void check(cudaError_t status) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(status));
  }
}

inline void check_driver(CUresult status, const char* function) {
  if (status != CUDA_SUCCESS) {
    throw std::runtime_error(std::string("CUDA error: ") + function + " failed with driver error " +
                             std::to_string(status));
  }
}

// A function of the CUDA driver API, found through the runtime. _core links the runtime statically
// and must not link the driver library, so that it still imports on a machine without a driver
// (ADR 0001).
template <class Function>
Function driver_function(const char* name, unsigned int version) {
  void* function = nullptr;
  check(cudaGetDriverEntryPointByVersion(name, &function, version, cudaEnableDefault, nullptr));
  if (function == nullptr) {
    throw std::runtime_error(std::string("CUDA error: the driver does not provide ") + name);
  }
  return reinterpret_cast<Function>(function);
}

// Whether the primary context of the device is active, that is, whether the process has used the
// device.
inline bool has_primary_context(int device) {
  const auto get_device = driver_function<PFN_cuDeviceGet_v2000>("cuDeviceGet", device_get_version);
  const auto get_state = driver_function<PFN_cuDevicePrimaryCtxGetState_v7000>(
      "cuDevicePrimaryCtxGetState", primary_ctx_get_state_version);
  CUdevice handle = 0;
  check_driver(get_device(&handle, device), "cuDeviceGet");
  unsigned int flags = 0;
  int active = 0;
  check_driver(get_state(handle, &flags, &active), "cuDevicePrimaryCtxGetState");
  return active != 0;
}

// Runs a call on `device`. The constructor makes the device current for the calling thread if it
// is not already. restore() makes the previous device current again, but only if the scope
// switched away from it and its primary context is active: since CUDA 12, cudaSetDevice creates
// the context of the device it selects, and a device without one was never used, so selecting it
// would cost a context (84 MiB on the dev GPU) for nothing. In that one case the thread's current
// device stays `device` after the call.
class DeviceScope {
 public:
  explicit DeviceScope(int device) {
    check(cudaGetDevice(&previous_));
    if (device != previous_) {
      check(cudaSetDevice(device));
      switched_ = true;
    }
  }
  // After a call that threw: its exception is the one to report, so a failure to restore is
  // dropped. After restore() this does nothing.
  ~DeviceScope() {
    try {
      restore();
    } catch (const std::runtime_error&) {
    }
  }
  DeviceScope(const DeviceScope&) = delete;
  DeviceScope& operator=(const DeviceScope&) = delete;

  // The end of a call that succeeded: throws if the previous device cannot be made current.
  void restore() {
    if (std::exchange(switched_, false) && has_primary_context(previous_)) {
      check(cudaSetDevice(previous_));
    }
  }

 private:
  int previous_ = 0;
  bool switched_ = false;
};

}  // namespace tetvox::bindings
