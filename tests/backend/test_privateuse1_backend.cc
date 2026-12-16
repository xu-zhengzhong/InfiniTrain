#include <stdint.h>

#include <cstring>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "glog/logging.h"
#include "gtest/gtest.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/core/privateuse1_backend.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/core/runtime/runtime_common.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/layout_feedback.h"
#include "infini_train/include/scalar.h"
#include "infini_train/include/tensor.h"

namespace infini_train::test {
namespace {

int g_fake_runtime_initialize_count = 0;
size_t g_fake_memcpy_async_count = 0;

class FakeStream final : public core::Stream {};
class FakeEvent final : public core::Event {};

class FakePrivateUse1GuardImpl final : public core::DeviceGuardImpl {
 public:
  void Initialize() override {
    std::call_once(initialize_once_, [] { ++g_fake_runtime_initialize_count; });
  }

  Device GetDevice() const override { return Device(Type(), current_device_); }

  void SetDevice(Device device) const override {
    CHECK(device.type() == Type());
    CHECK_EQ(device.index(), 0);
    current_device_ = device.index();
  }

  int DeviceCount() const override { return 1; }

  Device::DeviceType Type() const override {
    return Device::DeviceType::kPrivateUse1;
  }

  core::Stream *GetStream(Device device) const override {
    CHECK(device.type() == Type());
    return const_cast<FakeStream *>(&default_stream_);
  }

  core::Stream *CreateStream(Device device) const override {
    CHECK(device.type() == Type());
    return new FakeStream();
  }

  core::Stream *CreateStreamWithPriority(Device device, int) const override {
    return CreateStream(device);
  }

  void DestroyStream(core::Stream *stream) const override { delete stream; }

  void GetStreamPriorityRange(int *low, int *high) const override {
    *low = 0;
    *high = 0;
  }

  void EventCreate(core::Event **event) const override {
    *event = new FakeEvent();
  }

  void EventCreateWithFlags(core::Event **event,
                            core::EventFlag) const override {
    EventCreate(event);
  }

  void EventDestroy(core::Event *event) const override { delete event; }

  void EventRecord(core::Event *, core::Stream *) const override {}

  void StreamWaitEvent(core::Stream *, core::Event *, uint32_t) const override {
  }

  core::RuntimeStatus EventSynchronize(core::Event *) const override {
    return core::RuntimeStatus::kSuccess;
  }

  core::RuntimeStatus EventQuery(core::Event *) const override {
    return core::RuntimeStatus::kSuccess;
  }

  float EventElapsedTime(core::Event *, core::Event *) const override {
    return 0.0F;
  }

  void SynchronizeDevice(Device) const override {}

  void SynchronizeStream(core::Stream *) const override {}

  void Malloc(void **dev_ptr, size_t size) override {
    *dev_ptr = ::operator new(size == 0 ? 1 : size);
  }

  void MallocAsync(void **dev_ptr, size_t size, core::Stream *) override {
    Malloc(dev_ptr, size);
  }

  void Free(void *dev_ptr) override { ::operator delete(dev_ptr); }

  void FreeAsync(void *dev_ptr, core::Stream *) override { Free(dev_ptr); }

  void Memcpy(void *dst, const void *src, size_t count,
              core::MemcpyKind) override {
    std::memcpy(dst, src, count);
  }

  void MemcpyAsync(void *dst, const void *src, size_t count,
                   core::MemcpyKind kind, core::Stream *) override {
    ++g_fake_memcpy_async_count;
    Memcpy(dst, src, count, kind);
  }

  void ResetMemPoolHighWatermarks(Device) const override {}

  std::pair<size_t, size_t> GetMemPoolPeakMB(Device) const override {
    return {0, 0};
  }

 private:
  inline static thread_local int8_t current_device_ = 0;
  std::once_flag initialize_once_;
  FakeStream default_stream_;
};

void FakeFill(std::shared_ptr<Tensor> tensor, Scalar value) {
  CHECK(tensor->Dtype() == DataType::kFLOAT32);
  auto *data = static_cast<float *>(tensor->DataPtr());
  for (size_t i = 0; i < tensor->NumElements(); ++i) {
    data[i] = value.to<float>();
  }
}

std::shared_ptr<Tensor> FakeCast(std::shared_ptr<Tensor> input,
                                 DataType dtype) {
  CHECK(input->Dtype() == dtype);
  auto output =
      std::make_shared<Tensor>(input->Dims(), dtype, input->GetDevice());
  std::memcpy(output->DataPtr(), input->DataPtr(), input->SizeInBytes());
  return output;
}

std::shared_ptr<Tensor> FakeNoOpForward(const std::shared_ptr<Tensor> &input,
                                        const std::vector<int64_t> &dims) {
  return std::make_shared<Tensor>(*input, 0, dims);
}

std::shared_ptr<Tensor> FakeNoOpBackward(
    const std::vector<int64_t> &dims,
    const std::shared_ptr<Tensor> &grad_output) {
  return std::make_shared<Tensor>(*grad_output, 0, dims);
}

INFINI_TRAIN_REGISTER_DEVICE_GUARD_IMPL(Device::DeviceType::kPrivateUse1,
                                        FakePrivateUse1GuardImpl)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, Cast, FakeCast)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, Fill, FakeFill)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, NoOpForward, FakeNoOpForward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, NoOpBackward,
                FakeNoOpBackward)

void InitializeFakeBackend() {
  static std::once_flag once;
  std::call_once(once, [] {
    core::PrivateUse1BackendRegistration registration;
    registration.name = "fake";
    registration.default_autocast_dtype = DataType::kBFLOAT16;
    core::RegisterPrivateUse1Backend(registration);
  });
}

TEST(PrivateUse1BackendTest, RegistersRuntimeMetadataAndBasicKernels) {
  InitializeFakeBackend();

  EXPECT_EQ(g_fake_runtime_initialize_count, 0);
  EXPECT_TRUE(core::HasPrivateUse1Backend());
  EXPECT_EQ(core::GetPrivateUse1BackendName(), "fake");
  EXPECT_EQ(core::GetPrivateUse1BackendDefaultAutocastDtype(),
            DataType::kBFLOAT16);
  EXPECT_EQ(GetDefaultAutocastDtype(Device::DeviceType::kCPU),
            DataType::kBFLOAT16);
  EXPECT_EQ(GetDefaultAutocastDtype(Device::DeviceType::kCUDA),
            DataType::kFLOAT16);
  EXPECT_EQ(GetDefaultAutocastDtype(Device::DeviceType::kPrivateUse1),
            DataType::kBFLOAT16);
  EXPECT_EQ(Device::ParseType("fake"), Device::DeviceType::kPrivateUse1);
  EXPECT_EQ(Device::ParseType("privateuse1"), Device::DeviceType::kPrivateUse1);
  EXPECT_FALSE(Device::ParseType("missing").has_value());

  Device device(Device::DeviceType::kPrivateUse1, 0);
  EXPECT_EQ(device.ToString(), "Device(fake, 0)");
  EXPECT_TRUE(core::DeviceGuardImplRegistry::Instance().Has(device.type()));
  EXPECT_EQ(core::GetDeviceGuardImpl(device.type())->Type(), device.type());
  EXPECT_EQ(g_fake_runtime_initialize_count, 1);

  {
    AutocastGuard guard(device.type());
    EXPECT_EQ(GetCurrentAutocastContext().autocast_dtype, DataType::kBFLOAT16);
  }

  auto tensor = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                         DataType::kFLOAT32, device);
  tensor->Fill(Scalar(3.0F));
  const auto *data = static_cast<const float *>(tensor->DataPtr());
  for (size_t i = 0; i < tensor->NumElements(); ++i) {
    EXPECT_FLOAT_EQ(data[i], 3.0F);
  }

  auto view = tensor->View({3, 2});
  EXPECT_EQ(view->Dims(), (std::vector<int64_t>{3, 2}));
  EXPECT_EQ(view->DataPtr(), tensor->DataPtr());

  auto &dispatcher = Dispatcher::Instance();
  const Dispatcher::KeyT key{device.type(), "Overwrite"};
  dispatcher.Register(key, FakeFill,
                      KernelLayout(false, {TensorAccess::kWrite}));
  const auto version = tensor->Version();
  dispatcher.Call<void>(key, tensor, Scalar(3.0F));
  EXPECT_EQ(tensor->Version(), version + 1);
  EXPECT_EQ(
      KernelLayout::ForRegistration("AdamAccumulateGrad", false).Access(2),
      TensorAccess::kReadWrite);
  EXPECT_EQ(KernelLayout::ForRegistration("Cast", false).Access(0),
            TensorAccess::kRead);

  auto column = tensor->Narrow(1, 1, 1);
  EXPECT_FALSE(column->IsContiguous());
  column->Fill(Scalar(5.0F));
  for (size_t i = 0; i < tensor->NumElements(); ++i) {
    EXPECT_FLOAT_EQ(data[i], i % 3 == 1 ? 5.0F : 3.0F);
  }
  auto packed = tensor->Transpose(0, 1)->Contiguous();
  EXPECT_TRUE(packed->IsContiguous());
  const auto *values = static_cast<const float *>(packed->DataPtr());
  EXPECT_FLOAT_EQ(values[2], 5.0F);
  EXPECT_FLOAT_EQ(values[3], 5.0F);
}

TEST(PrivateUse1BackendTest,
     StridedCopyFromWithoutCopyStridedUsesBoundedTransfers) {
  InitializeFakeBackend();
  const Device device(Device::DeviceType::kPrivateUse1, 0);
  ASSERT_FALSE(
      Dispatcher::Instance().HasKernel({device.type(), "CopyStrided"}));

  auto base = std::make_shared<Tensor>(std::vector<int64_t>{4, 5, 6},
                                       DataType::kFLOAT32, device);
  auto *base_data = static_cast<float *>(base->DataPtr());
  for (size_t i = 0; i < base->NumElements(); ++i) {
    base_data[i] = static_cast<float>(i);
  }

  // Strided source -> contiguous destination: 1 D2H + 1 H2D.
  g_fake_memcpy_async_count = 0;
  auto transposed = base->Transpose(0, 2)->Contiguous();
  EXPECT_EQ(g_fake_memcpy_async_count, 2U);
  const auto *transposed_data =
      static_cast<const float *>(transposed->DataPtr());
  for (int64_t k = 0; k < 6; ++k) {
    for (int64_t j = 0; j < 5; ++j) {
      for (int64_t i = 0; i < 4; ++i) {
        EXPECT_FLOAT_EQ(transposed_data[(k * 5 + j) * 4 + i],
                        static_cast<float>((i * 5 + j) * 6 + k));
      }
    }
  }

  // Contiguous source -> strided destination: 2 D2H + 1 H2D, preserving gaps.
  auto patch = std::make_shared<Tensor>(std::vector<int64_t>{4, 2, 6},
                                        DataType::kFLOAT32, device);
  patch->Fill(Scalar(-7.0F));
  auto slice = base->Narrow(1, 1, 2);
  ASSERT_FALSE(slice->IsContiguous());
  g_fake_memcpy_async_count = 0;
  slice->CopyFrom(patch);
  EXPECT_EQ(g_fake_memcpy_async_count, 3U);
  for (int64_t i = 0; i < 4; ++i) {
    for (int64_t j = 0; j < 5; ++j) {
      for (int64_t k = 0; k < 6; ++k) {
        const float expected = (j == 1 || j == 2)
                                   ? -7.0F
                                   : static_cast<float>((i * 5 + j) * 6 + k);
        EXPECT_FLOAT_EQ(base_data[(i * 5 + j) * 6 + k], expected);
      }
    }
  }

  // Broadcasted Expand source -> contiguous destination: 1 D2H + 1 H2D.
  auto row = std::make_shared<Tensor>(std::vector<int64_t>{1, 6},
                                      DataType::kFLOAT32, device);
  auto *row_data = static_cast<float *>(row->DataPtr());
  for (int64_t k = 0; k < 6; ++k) {
    row_data[k] = static_cast<float>(k + 10);
  }
  g_fake_memcpy_async_count = 0;
  auto expanded = row->Expand({8, 6})->Contiguous();
  EXPECT_EQ(g_fake_memcpy_async_count, 2U);
  const auto *expanded_data = static_cast<const float *>(expanded->DataPtr());
  for (int64_t i = 0; i < 8; ++i) {
    for (int64_t k = 0; k < 6; ++k) {
      EXPECT_FLOAT_EQ(expanded_data[i * 6 + k], static_cast<float>(k + 10));
    }
  }
}

}  // namespace
}  // namespace infini_train::test
