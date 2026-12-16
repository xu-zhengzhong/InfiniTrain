#include <stdint.h>

#include <cmath>
#include <initializer_list>
#include <limits>
#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/nn/functional.h"
#include "infini_train/include/nn/init.h"
#include "infini_train/include/nn/modules/transformer/utils.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;

class StridedRotaryTest : public test::InfiniTrainTest {
 protected:
  std::shared_ptr<Tensor> Range(int64_t n) {
    return nn::init::Arange(0, n, DataType::kFLOAT32, GetDevice());
  }
};

TEST_P(StridedRotaryTest, RotaryAndRepeatedHeadsReadStridedGradients) {
  const float values[] = {0, 1, 0, 1, 0, 1, 0, 1};
  auto freqs = std::make_shared<Tensor>(values, std::vector<int64_t>{2, 2, 2},
                                        DataType::kFLOAT32, GetDevice());
  for (const bool interleaved : {true, false}) {
    auto x = Range(24)->RequiresGrad();
    auto q = x->View({1, 2, 3, 4})->Narrow(2, 1, 2);
    auto [rotated, key] =
        ApplyRotaryEmbedding(q, q->Detach(), freqs, interleaved);
    auto y = RepeatKVHeads(rotated->Transpose(1, 2), 2);
    y->Backward(Range(32)->View({1, 4, 4, 2})->Transpose(2, 3));
    if (interleaved) {
      test::ExpectTensorFloatEqual(
          rotated->Contiguous(),
          {-5, 4, -7, 6, -9, 8, -11, 10, -17, 16, -19, 18, -21, 20, -23, 22});
      test::ExpectTensorFloatEqual(
          x->grad(), {0, 0, 0, 0, 12, -8,  20, -16, 44, -40, 52, -48,
                      0, 0, 0, 0, 14, -10, 22, -18, 46, -42, 54, -50});
    } else {
      test::ExpectTensorFloatEqual(
          rotated->Contiguous(),
          {-6, -7, 4, 5, -10, -11, 8, 9, -18, -19, 16, 17, -22, -23, 20, 21});
      test::ExpectTensorFloatEqual(
          x->grad(), {0, 0, 0, 0, 16, 20, -8,  -12, 48, 52, -40, -44,
                      0, 0, 0, 0, 18, 22, -10, -14, 50, 54, -42, -46});
    }
  }
}

TEST_P(StridedRotaryTest, GroupedQueryAttentionMatchesRepeatedKVHeads) {
  constexpr int64_t B = 2;
  constexpr int64_t H = 4;
  constexpr int64_t KV = 2;
  constexpr int64_t n_rep = H / KV;
  constexpr int64_t T_q = 3;
  constexpr int64_t T_kv = 5;
  constexpr int64_t D = 4;

  auto make_leaf = [&](int64_t n, float scale, float shift) {
    return (Range(n) * scale + shift)->Detach()->RequiresGrad();
  };
  auto to_vec = [](const std::shared_ptr<Tensor> &t) {
    auto cpu = t->Detach()->Contiguous()->To(Device());
    const auto *ptr = static_cast<const float *>(cpu.DataPtr());
    return std::vector<float>(ptr, ptr + cpu.NumElements());
  };

  // Use transposed BTHD -> BHTD views (matching CausalSelfAttention) and a
  // mask.
  auto q_base = make_leaf(B * T_q * H * D, 0.03f, -0.4f);
  auto k_base = make_leaf(B * T_kv * KV * D, 0.02f, -0.3f);
  auto v_base = make_leaf(B * T_kv * KV * D, 0.025f, -0.2f);
  auto q_ref = q_base->Detach()->Contiguous()->RequiresGrad();
  auto k_ref = k_base->Detach()->Contiguous()->RequiresGrad();
  auto v_ref = v_base->Detach()->Contiguous()->RequiresGrad();

  const float mask_vals[T_q * T_kv] = {
      0, 1, 1, 1, 1, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1,
  };
  auto mask =
      std::make_shared<Tensor>(mask_vals, std::vector<int64_t>{1, 1, T_q, T_kv},
                               DataType::kFLOAT32, GetDevice());
  auto grad_out = (Range(B * H * T_q * D) * 0.01f - 0.1f)
                      ->View({B, T_q, H, D})
                      ->Transpose(1, 2)
                      ->Detach();

  auto q_grouped = q_base->View({B, T_q, H, D})->Transpose(1, 2);
  auto k_grouped = k_base->View({B, T_kv, KV, D})->Transpose(1, 2);
  auto v_grouped = v_base->View({B, T_kv, KV, D})->Transpose(1, 2);
  auto y_grouped =
      ScaledDotProductAttention(q_grouped, k_grouped, v_grouped, KV, mask);
  y_grouped->Backward(grad_out);

  auto q_r = q_ref->View({B, T_q, H, D})->Transpose(1, 2);
  auto k_r =
      RepeatKVHeads(k_ref->View({B, T_kv, KV, D})->Transpose(1, 2), n_rep);
  auto v_r =
      RepeatKVHeads(v_ref->View({B, T_kv, KV, D})->Transpose(1, 2), n_rep);
  const float scale =
      static_cast<float>(1.0 / std::sqrt(static_cast<double>(D)));
  auto scores_r = q_r->Matmul(k_r->Transpose(-2, -1)) * scale;
  scores_r = scores_r->MaskedFill(mask, std::numeric_limits<float>::lowest());
  auto y_ref = nn::function::Softmax(scores_r, -1)->Matmul(v_r);
  y_ref->Backward(grad_out);

  EXPECT_EQ(y_grouped->Dims(), y_ref->Dims());
  test::ExpectTensorNear(y_grouped, to_vec(y_ref), 1e-5f);
  test::ExpectTensorNear(q_base->grad(), to_vec(q_ref->grad()), 1e-5f);
  test::ExpectTensorNear(k_base->grad(), to_vec(k_ref->grad()), 1e-5f);
  test::ExpectTensorNear(v_base->grad(), to_vec(v_ref->grad()), 1e-5f);
}

INFINI_TRAIN_REGISTER_TEST(StridedRotaryTest);
