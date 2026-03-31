// 归一化算子测试：BatchNorm, Softmax。
#include "test_helpers.h"

#include <cmath>

namespace onnx_runner {
namespace test {

// --- BatchNorm ---

TEST(BatchNorm, Basic) {
    auto x = MakeTensor<float>({1, 1, 2, 2}, {0.0f, 1.0f, 2.0f, 3.0f});
    auto scale = MakeTensor<float>({1}, {2.0f});
    auto bias = MakeTensor<float>({1}, {1.0f});
    auto mean = MakeTensor<float>({1}, {1.5f});
    auto var = MakeTensor<float>({1}, {1.25f});
    Tensor out;
    auto node = MakeNode("BatchNormalization");
    SetFloatAttr(node, "epsilon", 0.0f);
    auto op = CreateOp("BatchNormalization");
    ASSERT_TRUE(op->Compute({&x, &scale, &bias, &mean, &var}, {&out}, node));
    ExpectShape(out, {1, 1, 2, 2});
    // inv_std = 1/sqrt(1.25) ≈ 0.8944
    float inv_std = 1.0f / std::sqrt(1.25f);
    ExpectClose(out, {
        2.0f * (0.0f - 1.5f) * inv_std + 1.0f,
        2.0f * (1.0f - 1.5f) * inv_std + 1.0f,
        2.0f * (2.0f - 1.5f) * inv_std + 1.0f,
        2.0f * (3.0f - 1.5f) * inv_std + 1.0f,
    }, 1e-4f);
}

TEST(BatchNorm, TwoChannels) {
    auto x = MakeTensor<float>({1, 2, 1, 2}, {1.0f, 3.0f, 5.0f, 7.0f});
    auto scale = MakeTensor<float>({2}, {1.0f, 1.0f});
    auto bias = MakeTensor<float>({2}, {0.0f, 0.0f});
    auto mean = MakeTensor<float>({2}, {2.0f, 6.0f});
    auto var = MakeTensor<float>({2}, {1.0f, 1.0f});
    Tensor out;
    auto node = MakeNode("BatchNormalization");
    auto op = CreateOp("BatchNormalization");
    ASSERT_TRUE(op->Compute({&x, &scale, &bias, &mean, &var}, {&out}, node));
    ExpectShape(out, {1, 2, 1, 2});
    float eps = 1e-5f;
    float inv0 = 1.0f / std::sqrt(1.0f + eps);
    float inv1 = 1.0f / std::sqrt(1.0f + eps);
    ExpectClose(out, {
        (1.0f - 2.0f) * inv0,
        (3.0f - 2.0f) * inv0,
        (5.0f - 6.0f) * inv1,
        (7.0f - 6.0f) * inv1,
    }, 1e-4f);
}

// --- Softmax ---

TEST(Softmax, Axis1) {
    auto x = MakeTensor<float>({2, 3}, {1.0f, 2.0f, 3.0f, 1.0f, 2.0f, 3.0f});
    Tensor out;
    auto node = MakeNode("Softmax");
    SetIntAttr(node, "axis", 1);
    auto op = CreateOp("Softmax");
    ASSERT_TRUE(op->Compute({&x}, {&out}, node));
    ExpectShape(out, {2, 3});
    // 每行 softmax 和为 1
    float const* data = out.Data<float>();
    float row0_sum = data[0] + data[1] + data[2];
    float row1_sum = data[3] + data[4] + data[5];
    EXPECT_NEAR(row0_sum, 1.0f, 1e-5f);
    EXPECT_NEAR(row1_sum, 1.0f, 1e-5f);
    // 两行输入相同，结果应该相同
    EXPECT_NEAR(data[0], data[3], 1e-6f);
    EXPECT_NEAR(data[1], data[4], 1e-6f);
    EXPECT_NEAR(data[2], data[5], 1e-6f);
    // 值递增，概率递增
    EXPECT_LT(data[0], data[1]);
    EXPECT_LT(data[1], data[2]);
}

TEST(Softmax, SingleElement) {
    auto x = MakeTensor<float>({1, 1}, {5.0f});
    Tensor out;
    auto node = MakeNode("Softmax");
    SetIntAttr(node, "axis", 1);
    auto op = CreateOp("Softmax");
    ASSERT_TRUE(op->Compute({&x}, {&out}, node));
    ExpectClose(out, {1.0f});
}

TEST(Softmax, DefaultAxis) {
    // Softmax 默认 axis=-1 (即最后一维)
    auto x = MakeTensor<float>({1, 4}, {0.0f, 1.0f, 2.0f, 3.0f});
    Tensor out;
    auto node = MakeNode("Softmax");
    auto op = CreateOp("Softmax");
    ASSERT_TRUE(op->Compute({&x}, {&out}, node));
    ExpectShape(out, {1, 4});
    float const* data = out.Data<float>();
    float sum = data[0] + data[1] + data[2] + data[3];
    EXPECT_NEAR(sum, 1.0f, 1e-5f);
}

}  // namespace test
}  // namespace onnx_runner
