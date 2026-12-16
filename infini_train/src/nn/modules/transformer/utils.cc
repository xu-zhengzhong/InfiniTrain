#include "infini_train/include/nn/modules/transformer/utils.h"

#include <cmath>
#include <limits>
#include <memory>
#include <ostream>
#include <tuple>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/autograd/function.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/layout_feedback.h"
#include "infini_train/include/nn/functional.h"
#include "infini_train/include/nn/init.h"
#include "infini_train/include/tensor.h"

namespace infini_train {
namespace {

// An optional fused implementation for fixed (non-trainable) frequencies.
// Backends without both kernels keep the compositional implementation below.
class Rotary final : public autograd::Function {
 public:
  explicit Rotary(bool interleaved)
      : Function("Rotary"), interleaved_(interleaved) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override {
    const auto device = inputs[0]->GetDevice().type();
    auto output = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device, "RotaryForward"}, inputs[0], inputs[1], interleaved_);
    // Keep the public BTHD shape. Attention consumes the underlying BHTD
    // order directly after its transpose.
    return {output->Transpose(1, 2)};
  }

  void SetupContext(const std::vector<std::shared_ptr<Tensor>> &inputs,
                    const std::vector<std::shared_ptr<Tensor>> &) override {
    ctx_.SaveForBackward({inputs[1]});
  }

  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grads) override {
    const auto device = grads[0]->GetDevice().type();
    const auto freqs = ctx_.GetSavedTensors()[0];
    return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
                {device, "RotaryBackward"}, grads[0], freqs, interleaved_),
            nullptr};
  }

 private:
  bool interleaved_;
};

bool SupportsRotary(const Tensor &input, const Tensor &freqs) {
  const auto &shape = input.Dims();
  const auto &freq_shape = freqs.Dims();
  const auto device = input.GetDevice().type();
  return shape.size() == 4 && shape[3] % 2 == 0 && freq_shape.size() == 3 &&
         freq_shape[0] == shape[1] && freq_shape[1] == shape[3] / 2 &&
         freq_shape[2] == 2 && input.GetDevice() == freqs.GetDevice() &&
         (input.Dtype() == DataType::kFLOAT32 ||
          input.Dtype() == DataType::kBFLOAT16) &&
         freqs.Dtype() == DataType::kFLOAT32 && !freqs.requires_grad() &&
         Dispatcher::Instance().HasKernel({device, "RotaryForward"}) &&
         Dispatcher::Instance().HasKernel({device, "RotaryBackward"});
}

}  // namespace

std::shared_ptr<Tensor> PrecomputeFreqsCis(int64_t dim, int64_t end,
                                           float theta, bool use_scaled,
                                           Device device) {
  auto dtype = DataType::kFLOAT32;
  CHECK_GE(dim, 2) << "dim must be >= 2 for slicing";

  auto arange = nn::init::Arange(0, dim, dtype, device)->Slice(0, 0, dim, 2);
  auto freqs = 1.0f / nn::function::Pow(theta, arange / float(dim));
  // TODO(zbl): use_scaled
  // if (use_scaled) {
  //     freqs = ApplyScaling(freqs, 8192.0f);
  // }
  auto t = nn::init::Arange(0, end, dtype, device);
  // (end, dim / 2)
  auto freqs_outer = t->Outer(freqs);
  auto cos = nn::function::Cos(freqs_outer);
  auto sin = nn::function::Sin(freqs_outer);
  // NOTE(zbl): torch script uses cis expression, here use stack
  // (end, dim / 2, 2)
  auto freqs_cis =
      nn::function::Stack(std::vector<std::shared_ptr<Tensor>>{cos, sin}, -1)
          ->Contiguous();

  return freqs_cis;
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
ApplyRotaryEmbedding(const std::shared_ptr<Tensor> &xq,
                     const std::shared_ptr<Tensor> &xk,
                     const std::shared_ptr<Tensor> &freqs_cis,
                     bool rotary_interleaved) {
  if (!ForceContiguous() && SupportsRotary(*xq, *freqs_cis) &&
      SupportsRotary(*xk, *freqs_cis)) {
    auto rotate = [&](const std::shared_ptr<Tensor> &x) {
      return std::make_shared<Rotary>(rotary_interleaved)
          ->Apply({x, freqs_cis})[0];
    };
    return {rotate(xq), rotate(xk)};
  }

  const auto &x_shape = xq->Dims();  // (B, T, H, D)
  const int64_t T = x_shape[1];
  const int64_t D = x_shape[3];

  std::vector<int64_t> target_shape = {1, T, 1, D / 2, 2};
  auto cos_sin = freqs_cis->View(target_shape);  // -> (1, T, 1, D/2, 2)

  auto cos = cos_sin->Slice(-1, 0, 1, 1)->Squeeze(-1);  // (1, T, 1, D/2)
  auto sin = cos_sin->Slice(-1, 1, 2, 1)->Squeeze(-1);  // (1, T, 1, D/2)

  auto slice_pair = [rotary_interleaved](const std::shared_ptr<Tensor> &x) {
    const auto dim = x->Dims().back();
    if (rotary_interleaved) {
      return std::make_pair(x->Slice(-1, 0, dim, 2), x->Slice(-1, 1, dim, 2));
    }
    return std::make_pair(x->Slice(-1, 0, dim / 2), x->Slice(-1, dim / 2, dim));
  };

  auto rotate = [&](const std::shared_ptr<Tensor> &x) {
    auto [left, right] = slice_pair(x);
    auto rotated_left = left * cos - right * sin;
    auto rotated_right = left * sin + right * cos;
    if (rotary_interleaved) {
      return nn::function::Stack(
                 std::vector<std::shared_ptr<Tensor>>{rotated_left,
                                                      rotated_right},
                 -1)
          ->Flatten(-2);
    }
    return nn::function::Concat(
        std::vector<std::shared_ptr<Tensor>>{rotated_left, rotated_right}, -1);
  };

  return {rotate(xq), rotate(xk)};
}

std::shared_ptr<Tensor> RepeatKVHeads(const std::shared_ptr<Tensor> &x,
                                      int64_t n_rep) {
  if (n_rep == 1) {
    return x;
  }

  const auto &shape = x->Dims();
  const int64_t B = shape[0], H = shape[1], T = shape[2], D = shape[3];
  return x->View({B, H, 1, T, D})
      ->RepeatInterleave(n_rep, 2)
      ->Contiguous()
      ->View({B, H * n_rep, T, D});
}

std::shared_ptr<Tensor> ScaledDotProductAttention(
    const std::shared_ptr<Tensor> &q, const std::shared_ptr<Tensor> &k,
    const std::shared_ptr<Tensor> &v, int64_t num_gqa_groups,
    const std::shared_ptr<Tensor> &mask) {
  const int64_t B = q->Dims()[0];
  const int64_t num_q_heads = q->Dims()[1];
  const int64_t T_q = q->Dims()[2];
  const int64_t D = q->Dims()[3];
  const int64_t T_kv = k->Dims()[2];
  CHECK_EQ(k->Dims()[1], num_gqa_groups);
  CHECK_EQ(v->Dims()[1], num_gqa_groups);
  CHECK_EQ(num_q_heads % num_gqa_groups, 0);
  const int64_t n_rep = num_q_heads / num_gqa_groups;
  const bool grouped_gqa = n_rep > 1;
  auto q_for_attn =
      grouped_gqa ? q->Reshape({B, num_gqa_groups, n_rep * T_q, D}) : q;
  const float scale =
      static_cast<float>(1.0 / std::sqrt(static_cast<double>(D)));
  auto scores = q_for_attn->Matmul(k->Transpose(-2, -1));
  if (grouped_gqa) {
    scores = scores->View({B, num_q_heads, T_q, T_kv});
  }
  scores = scores * scale;
  if (mask) {
    scores = scores->MaskedFill(mask, std::numeric_limits<float>::lowest());
  }
  auto probs = nn::function::Softmax(scores, -1);
  auto probs_for_v =
      grouped_gqa ? probs->Reshape({B, num_gqa_groups, n_rep * T_q, T_kv})
                  : probs;
  auto output = probs_for_v->Matmul(v);
  return grouped_gqa ? output->View({B, num_q_heads, T_q, D}) : output;
}
}  // namespace infini_train
