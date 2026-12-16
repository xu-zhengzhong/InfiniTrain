#include <stdint.h>

#include <algorithm>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/cuda/common/strided_index.cuh"

namespace infini_train::kernels::cuda {
template <class T>
__global__ void CopyStridedKernel(T *dst, const T *src, StridedIndex out,
                                  StridedIndex in, int64_t n) {
  const int64_t stride = int64_t(gridDim.x) * blockDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += stride) {
    dst[StridedOffset(i, out)] = src[StridedOffset(i, in)];
  }
}

void CopyStrided(Tensor *dst, const Tensor *src) {
  const int64_t count = static_cast<int64_t>(src->NumElements());
  if (count == 0) {
    return;
  }
  const auto device = dst->GetDevice();
  const auto stream =
      static_cast<core::cuda::CudaStream *>(
          core::GetDeviceGuardImpl(device.type())->GetStream(device))
          ->cuda_stream();
  constexpr int kThreads = 256;
  const unsigned int blocks = static_cast<unsigned int>(
      std::min<int64_t>((count + kThreads - 1) / kThreads, 65535));
  auto launch = [&]<class T>() {
    CopyStridedKernel<<<blocks, kThreads, 0, stream>>>(
        static_cast<T *>(dst->DataPtr()),
        static_cast<const T *>(src->DataPtr()), MakeStridedIndex(*dst),
        MakeStridedIndex(*src), count);
    CUDA_CHECK(cudaGetLastError());
  };
  const size_t elem_size = src->SizeInBytes() / static_cast<size_t>(count);
  switch (elem_size) {
    case 1:
      launch.template operator()<uint8_t>();
      break;
    case 2:
      launch.template operator()<uint16_t>();
      break;
    case 4:
      launch.template operator()<uint32_t>();
      break;
    case 8:
      launch.template operator()<uint64_t>();
      break;
    default:
      LOG(FATAL) << "Unsupported element size in CopyStrided: " << elem_size;
  }
}
}  // namespace infini_train::kernels::cuda
REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, CopyStrided,
                infini_train::kernels::cuda::CopyStrided)
