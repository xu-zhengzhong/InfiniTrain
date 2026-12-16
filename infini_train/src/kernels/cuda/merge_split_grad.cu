#include <stdint.h>

#include <algorithm>
#include <memory>
#include <vector>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/cuda/common/strided_index.cuh"

namespace infini_train::kernels::cuda {
namespace {
// A small split (including packed QKV) fits in kernel parameter memory.
// Missing outputs contribute zero. Each destination is written exactly once.
struct SplitSources {
  const void *ptr[4]{};
  int64_t widths[4]{};
  StridedIndex indices[4]{};
};

template <class T>
__global__ void MergeSplitGradKernel(T *out, SplitSources sources,
                                     int64_t row_size, int64_t count) {
  const int64_t stride = int64_t(gridDim.x) * blockDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += stride) {
    auto col = i % row_size;
    int part = 0;
    while (col >= sources.widths[part]) col -= sources.widths[part++];
    const auto *data = static_cast<const T *>(sources.ptr[part]);
    const auto local = (i / row_size) * sources.widths[part] + col;
    out[i] = data ? data[StridedOffset(local, sources.indices[part])] : T{};
  }
}
}  // namespace

bool MergeSplitGrad(Tensor *out,
                    const std::vector<std::shared_ptr<Tensor>> &grads,
                    const std::vector<int64_t> &sizes, int dim) {
  if (grads.size() > 4 || out->Dims().size() > kMaxStridedDims) return false;
  const auto device = out->GetDevice();
  const auto stream =
      static_cast<core::cuda::CudaStream *>(
          core::GetDeviceGuardImpl(device.type())->GetStream(device))
          ->cuda_stream();
  SplitSources sources;
  for (size_t i = 0; i < grads.size(); ++i) {
    sources.widths[i] = sizes[i] * out->Stride(dim);
    if (grads[i]) {
      sources.ptr[i] = grads[i]->DataPtr();
      sources.indices[i] = MakeStridedIndex(*grads[i]);
    }
  }
  const int64_t count = static_cast<int64_t>(out->NumElements());
  if (count == 0) {
    return true;
  }
  constexpr int kThreads = 256;
  const unsigned int blocks = static_cast<unsigned int>(
      std::min<int64_t>((count + kThreads - 1) / kThreads, 65535));
  auto launch = [&]<class T>() {
    MergeSplitGradKernel<<<blocks, kThreads, 0, stream>>>(
        static_cast<T *>(out->DataPtr()), sources,
        out->Dims()[dim] * out->Stride(dim), count);
    CUDA_CHECK(cudaGetLastError());
  };
  switch (out->SizeInBytes() / static_cast<size_t>(count)) {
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
      return false;
  }
  return true;
}
}  // namespace infini_train::kernels::cuda
REGISTER_STRIDED_KERNEL(infini_train::Device::DeviceType::kCUDA, MergeSplitGrad,
                        infini_train::kernels::cuda::MergeSplitGrad)
