// 一元算子测试：Relu, Tanh, Sqrt。
#include "test_helpers.h"

namespace onnx_runner {
namespace test {

// --- Relu ---

TEST(Relu, Basic) {
    auto x = MakeTensor<float>({6}, {-3.0f, -1.0f, 0.0f, 0.5f, 1.0f, 3.0f});
    Tensor out;
    auto node = MakeNode("Relu");
    auto op = CreateOp("Relu");
    ASSERT_TRUE(op->Compute({&x}, {&out}, node));
    ExpectShape(out, {6});
    ExpectClose(out, {0.0f, 0.0f, 0.0f, 0.5f, 1.0f, 3.0f});
}

TEST(Relu, AllNegative) {
    auto x = MakeTensor<float>({3}, {-5.0f, -2.0f, -0.1f});
    Tensor out;
    auto node = MakeNode("Relu");
    auto op = CreateOp("Relu");
    ASSERT_TRUE(op->Compute({&x}, {&out}, node));
    ExpectClose(out, {0.0f, 0.0f, 0.0f});
}

TEST(Relu, ShapePreserved) {
    auto x = MakeTensor<float>({2, 3}, {-1.0f, 2.0f, -3.0f, 4.0f, -5.0f, 6.0f});
    Tensor out;
    auto node = MakeNode("Relu");
    auto op = CreateOp("Relu");
    ASSERT_TRUE(op->Compute({&x}, {&out}, node));
    ExpectShape(out, {2, 3});
    ExpectClose(out, {0.0f, 2.0f, 0.0f, 4.0f, 0.0f, 6.0f});
}

// --- Tanh ---

TEST(Tanh, Basic) {
    auto x = MakeTensor<float>({5}, {-2.0f, -1.0f, 0.0f, 1.0f, 2.0f});
    Tensor out;
    auto node = MakeNode("Tanh");
    auto op = CreateOp("Tanh");
    ASSERT_TRUE(op->Compute({&x}, {&out}, node));
    ExpectShape(out, {5});
    ExpectClose(out, {std::tanh(-2.0f), std::tanh(-1.0f), 0.0f, std::tanh(1.0f), std::tanh(2.0f)}, 1e-5f);
}

TEST(Tanh, Zero) {
    auto x = MakeTensor<float>({1}, {0.0f});
    Tensor out;
    auto node = MakeNode("Tanh");
    auto op = CreateOp("Tanh");
    ASSERT_TRUE(op->Compute({&x}, {&out}, node));
    ExpectClose(out, {0.0f});
}

// --- Sqrt ---

TEST(Sqrt, Basic) {
    auto x = MakeTensor<float>({4}, {0.0f, 1.0f, 4.0f, 9.0f});
    Tensor out;
    auto node = MakeNode("Sqrt");
    auto op = CreateOp("Sqrt");
    ASSERT_TRUE(op->Compute({&x}, {&out}, node));
    ExpectShape(out, {4});
    ExpectClose(out, {0.0f, 1.0f, 2.0f, 3.0f});
}

TEST(Sqrt, ShapePreserved) {
    auto x = MakeTensor<float>({2, 2}, {16.0f, 25.0f, 36.0f, 49.0f});
    Tensor out;
    auto node = MakeNode("Sqrt");
    auto op = CreateOp("Sqrt");
    ASSERT_TRUE(op->Compute({&x}, {&out}, node));
    ExpectShape(out, {2, 2});
    ExpectClose(out, {4.0f, 5.0f, 6.0f, 7.0f});
}

}  // namespace test
}  // namespace onnx_runner
