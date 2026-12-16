#include <algorithm>
#include <cstdint>
#include <memory>
#include <utility>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {
namespace {

struct RotaryLayout {
  int64_t time;
  int64_t heads;
  int64_t width;
  int64_t input[4];
  int64_t freq[3];
};

// Each thread rotates one pair. Read BTHD with arbitrary strides in both
// directions. Forward writes BHTD for attention, backward writes BTHD for
// the packed projection. Neither direction needs a separate permutation.
template <bool Backward, typename T>
__global__ void RotaryKernel(const T *input, const float *freqs, float *output,
                             RotaryLayout layout, int64_t pairs,
                             bool interleaved) {
  const int64_t half_width = layout.width / 2;
  const int64_t stride = int64_t{gridDim.x} * blockDim.x;
  for (int64_t i = int64_t{blockIdx.x} * blockDim.x + threadIdx.x; i < pairs;
       i += stride) {
    const int64_t pair = i % half_width;
    const int64_t row = i / half_width;
    const int64_t head = row % layout.heads;
    const int64_t token = row / layout.heads;
    const int64_t t = token % layout.time;
    const int64_t b = token / layout.time;
    const int64_t left = interleaved ? 2 * pair : pair;
    const int64_t right = left + (interleaved ? 1 : half_width);

    const int64_t base =
        b * layout.input[0] + t * layout.input[1] + head * layout.input[2];
    const float x =
        common::cuda::Cast<float>(input[base + left * layout.input[3]]);
    const float y =
        common::cuda::Cast<float>(input[base + right * layout.input[3]]);
    const int64_t freq = t * layout.freq[0] + pair * layout.freq[1];
    const float c = freqs[freq];
    const float s = (Backward ? -1.0f : 1.0f) * freqs[freq + layout.freq[2]];

    const int64_t output_row =
        Backward ? row : (b * layout.heads + head) * layout.time + t;
    float *out = output + output_row * layout.width;
    // Preserve the two separately rounded products in the reference expression.
    out[left] = __fmul_rn(x, c) - __fmul_rn(y, s);
    out[right] = __fmul_rn(x, s) + __fmul_rn(y, c);
  }
}

template <bool Backward>
std::shared_ptr<Tensor> Rotary(const std::shared_ptr<Tensor> &input,
                               const std::shared_ptr<Tensor> &freqs,
                               bool interleaved) {
  const auto device = input->GetDevice();
  auto shape = input->Dims();
  CHECK_EQ(shape.size(), 4);
  CHECK_EQ(shape[3] % 2, 0);
  CHECK_EQ(freqs->Dims().size(), 3);
  CHECK_EQ(freqs->Dims()[0], shape[1]);
  CHECK_EQ(freqs->Dims()[1], shape[3] / 2);
  CHECK_EQ(freqs->Dims()[2], 2);
  CHECK(freqs->Dtype() == DataType::kFLOAT32);
  CHECK(freqs->GetDevice() == device);
  RotaryLayout layout{shape[1], shape[2], shape[3]};
  std::copy_n(input->Strides().begin(), 4, layout.input);
  std::copy_n(freqs->Strides().begin(), 3, layout.freq);
  if constexpr (!Backward) {
    std::swap(shape[1], shape[2]);
  }
  // Fixed fp32 frequencies promote both products and their gradients to fp32.
  auto output = std::make_shared<Tensor>(shape, DataType::kFLOAT32, device);
  const int64_t pairs = static_cast<int64_t>(input->NumElements() / 2);
  if (pairs == 0) {
    return output;
  }
  const auto stream =
      dynamic_cast<core::cuda::CudaStream *>(
          core::GetDeviceGuardImpl(device.type())->GetStream(device))
          ->cuda_stream();
  constexpr int kThreads = 256;
  const unsigned int blocks = static_cast<unsigned int>(
      std::min<int64_t>((pairs + kThreads - 1) / kThreads, 65535));
  core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kBFLOAT16>(
      input->Dtype(),
      [=]<typename T>() {
        RotaryKernel<Backward><<<blocks, kThreads, 0, stream>>>(
            static_cast<const T *>(input->DataPtr()),
            static_cast<const float *>(freqs->DataPtr()),
            static_cast<float *>(output->DataPtr()), layout, pairs,
            interleaved);
        CUDA_CHECK(cudaGetLastError());
      },
      "CUDA Rotary");
  return output;
}

}  // namespace
}  // namespace infini_train::kernels::cuda

REGISTER_STRIDED_KERNEL(infini_train::Device::DeviceType::kCUDA, RotaryForward,
                        infini_train::kernels::cuda::Rotary<false>)
REGISTER_STRIDED_KERNEL(infini_train::Device::DeviceType::kCUDA, RotaryBackward,
                        infini_train::kernels::cuda::Rotary<true>)
