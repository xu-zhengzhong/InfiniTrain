#include <stdint.h>

#include <memory>
#include <stdexcept>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/function.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/utils/checkpoint.h"

#include "tests/common/test_utils.h"

namespace infini_train::test {
namespace {
class UnusedGradTest : public InfiniTrainTest {
 protected:
  std::shared_ptr<Tensor> Leaf(int64_t length, float value) {
    auto tensor = std::make_shared<Tensor>(
        std::vector<int64_t>{length}, DataType::kFLOAT32, GetDevice(), true);
    tensor->Fill(value);
    return tensor;
  }
};

std::shared_ptr<Tensor> CheckpointFirst(const std::shared_ptr<Tensor> &first,
                                        const std::shared_ptr<Tensor> &unused) {
  return utils::checkpoint::Checkpoint(
      [](const auto &inputs) {
        return std::vector<std::shared_ptr<Tensor>>{inputs[0]->Pow(2.0f)};
      },
      {first, unused}, /*use_reentrant=*/true)[0];
}

TEST_P(UnusedGradTest, MissingContributionDoesNotBlockOtherBranches) {
  auto x = Leaf(2, 2.0f);
  auto y = Leaf(2, 3.0f);
  auto ones = Leaf(2, 1.0f)->Detach();
  CheckpointFirst(x, y)->Add(y)->Backward(ones);
  ExpectTensorFloatEqual(x->grad(), 4.0f);
  ExpectTensorFloatEqual(y->grad(), 1.0f);

  // This graph reaches the missing contribution before the real one.
  CheckpointFirst(x, y->Pow(2.0f))->Add(y->Pow(2.0f))->Backward(ones);
  ExpectTensorFloatEqual(x->grad(), 8.0f);
  ExpectTensorFloatEqual(y->grad(), 7.0f);
}

TEST_P(UnusedGradTest, MissingSplitOutputContributesZeros) {
  auto x = Leaf(4, 2.0f);
  auto parts = x->Split(2);
  CheckpointFirst(parts[1], parts[0])->Backward(Leaf(2, 1.0f)->Detach());
  ExpectTensorFloatEqual(x->grad(), {0, 0, 4, 4});
}

TEST_P(UnusedGradTest, UnusedBranchReleasesLeafWithoutAllocatingGrad) {
  auto x = Leaf(2, 2.0f);
  auto unused = Leaf(2, 3.0f);
  std::weak_ptr<Tensor> weak = unused;
  CheckpointFirst(x, unused->Pow(2.0f))->Backward(Leaf(2, 1.0f)->Detach());
  ExpectTensorFloatEqual(x->grad(), 4.0f);
  EXPECT_EQ(unused->grad(), nullptr);
  unused.reset();
  EXPECT_TRUE(weak.expired());
}

TEST_P(UnusedGradTest, IndependentGraphsCanShareALeafAccumulator) {
  auto x = Leaf(2, 2.0f);
  auto first = x->Pow(2.0f);
  auto second = x->Pow(2.0f);
  auto ones = Leaf(2, 1.0f)->Detach();
  first->Backward(ones);
  second->Backward(ones);
  ExpectTensorFloatEqual(x->grad(), 8.0f);
}

TEST_P(UnusedGradTest, RejectsReleasedRootAndInteriorNode) {
  if (IsAccelerator()) GTEST_SKIP() << "Death tests use CPU only";
  auto x = Leaf(4, 2.0f);
  auto parts = x->Split(2);
  auto other = parts[0]->Pow(2.0f);
  auto ones = Leaf(2, 1.0f)->Detach();
  parts[1]->Backward(ones);
  EXPECT_DEATH(parts[1]->Backward(ones), "released graph");
  EXPECT_DEATH(other->Backward(ones), "released graph");
}

TEST_P(UnusedGradTest, SavedDataDetectsRebindingAndMaskWrites) {
  if (IsAccelerator()) GTEST_SKIP() << "Death tests use CPU only";
  auto x = Leaf(2, 2);
  auto target = Leaf(2, 3);
  auto dy = Leaf(2, 1)->Detach();
  auto before = x->Pow(2);
  x->SetData(*target, 0);
  EXPECT_DEATH(before->Backward(dy), "modified in-place");
  auto after = x->Pow(2);
  target->Detach()->Fill(4.0f);
  EXPECT_DEATH(after->Backward(dy), "modified in-place");
  auto mask = dy->Detach();
  auto masked = x->MaskedFill(mask, 0);
  mask->Detach()->Fill(0.0f);
  EXPECT_DEATH(masked->Backward(x->Detach()), "modified in-place");
}

TEST_P(UnusedGradTest, ExceptionMidBackwardRestoresLeafAccumulator) {
  auto x = Leaf(2, 2.0f);
  auto ones = Leaf(2, 1.0f)->Detach();
  auto branch_a = x->Pow(2.0f);
  auto branch_b = x->Pow(3.0f);
  // Throw on the second branch after branch_a has already delivered one
  // dependency to x's persistent AccumulateGrad node.
  auto hook = branch_b->grad_fn()->RegisterBackwardPreHook(
      [](autograd::Function *, const std::vector<std::shared_ptr<Tensor>> &) {
        throw std::runtime_error("injected backward failure");
      });
  auto loss = branch_a->Add(branch_b);
  EXPECT_THROW(loss->Backward(ones), std::runtime_error);
  hook.reset();

  // Subsequent backward passes sharing the same leaf must still run cleanly.
  x->ZeroGrad(true);
  x->Pow(2.0f)->Backward(ones);
  ExpectTensorFloatEqual(x->grad(), 4.0f);
}

INFINI_TRAIN_REGISTER_TEST(UnusedGradTest);
}  // namespace
}  // namespace infini_train::test
