// 算术算子测试：Add, Sub, Mul, Div, Pow。
#include "test_helpers.h"

namespace onnx_runner {
namespace test {

// --- Add ---

TEST(Add, SameShape) {
    auto a = MakeTensor<float>({3}, {1.0f, 2.0f, 3.0f});
    auto b = MakeTensor<float>({3}, {10.0f, 20.0f, 30.0f});
    Tensor out;
    auto node = MakeNode("Add");
    auto op = CreateOp("Add");
    ASSERT_TRUE(op->Compute({&a, &b}, {&out}, node));
    ExpectShape(out, {3});
    ExpectClose(out, {11.0f, 22.0f, 33.0f});
}

TEST(Add, BroadcastScalar) {
    auto a = MakeTensor<float>({2, 2}, {1.0f, 2.0f, 3.0f, 4.0f});
    auto b = MakeTensor<float>({}, {10.0f});
    Tensor out;
    auto node = MakeNode("Add");
    auto op = CreateOp("Add");
    ASSERT_TRUE(op->Compute({&a, &b}, {&out}, node));
    ExpectShape(out, {2, 2});
    ExpectClose(out, {11.0f, 12.0f, 13.0f, 14.0f});
}

TEST(Add, BroadcastRow) {
    auto a = MakeTensor<float>({2, 3}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
    auto b = MakeTensor<float>({3}, {10.0f, 20.0f, 30.0f});
    Tensor out;
    auto node = MakeNode("Add");
    auto op = CreateOp("Add");
    ASSERT_TRUE(op->Compute({&a, &b}, {&out}, node));
    ExpectShape(out, {2, 3});
    ExpectClose(out, {11.0f, 22.0f, 33.0f, 14.0f, 25.0f, 36.0f});
}

TEST(Add, Int32) {
    auto a = MakeTensor<int32_t>({2}, {3, 7});
    auto b = MakeTensor<int32_t>({2}, {1, 2});
    Tensor out;
    auto node = MakeNode("Add");
    auto op = CreateOp("Add");
    ASSERT_TRUE(op->Compute({&a, &b}, {&out}, node));
    ExpectEqual<int32_t>(out, {4, 9});
}

// --- Sub ---

TEST(Sub, SameShape) {
    auto a = MakeTensor<float>({3}, {10.0f, 20.0f, 30.0f});
    auto b = MakeTensor<float>({3}, {1.0f, 2.0f, 3.0f});
    Tensor out;
    auto node = MakeNode("Sub");
    auto op = CreateOp("Sub");
    ASSERT_TRUE(op->Compute({&a, &b}, {&out}, node));
    ExpectClose(out, {9.0f, 18.0f, 27.0f});
}

TEST(Sub, BroadcastScalar) {
    auto a = MakeTensor<float>({2, 2}, {5.0f, 10.0f, 15.0f, 20.0f});
    auto b = MakeTensor<float>({}, {3.0f});
    Tensor out;
    auto node = MakeNode("Sub");
    auto op = CreateOp("Sub");
    ASSERT_TRUE(op->Compute({&a, &b}, {&out}, node));
    ExpectClose(out, {2.0f, 7.0f, 12.0f, 17.0f});
}

// --- Mul ---

TEST(Mul, SameShape) {
    auto a = MakeTensor<float>({3}, {2.0f, 3.0f, 4.0f});
    auto b = MakeTensor<float>({3}, {5.0f, 6.0f, 7.0f});
    Tensor out;
    auto node = MakeNode("Mul");
    auto op = CreateOp("Mul");
    ASSERT_TRUE(op->Compute({&a, &b}, {&out}, node));
    ExpectClose(out, {10.0f, 18.0f, 28.0f});
}

TEST(Mul, BroadcastScalar) {
    auto a = MakeTensor<float>({2, 2}, {1.0f, 2.0f, 3.0f, 4.0f});
    auto b = MakeTensor<float>({}, {3.0f});
    Tensor out;
    auto node = MakeNode("Mul");
    auto op = CreateOp("Mul");
    ASSERT_TRUE(op->Compute({&a, &b}, {&out}, node));
    ExpectClose(out, {3.0f, 6.0f, 9.0f, 12.0f});
}

// --- Div ---

TEST(Div, SameShape) {
    auto a = MakeTensor<float>({3}, {10.0f, 20.0f, 30.0f});
    auto b = MakeTensor<float>({3}, {2.0f, 4.0f, 5.0f});
    Tensor out;
    auto node = MakeNode("Div");
    auto op = CreateOp("Div");
    ASSERT_TRUE(op->Compute({&a, &b}, {&out}, node));
    ExpectClose(out, {5.0f, 5.0f, 6.0f});
}

TEST(Div, BroadcastScalar) {
    auto a = MakeTensor<float>({2}, {8.0f, 12.0f});
    auto b = MakeTensor<float>({}, {4.0f});
    Tensor out;
    auto node = MakeNode("Div");
    auto op = CreateOp("Div");
    ASSERT_TRUE(op->Compute({&a, &b}, {&out}, node));
    ExpectClose(out, {2.0f, 3.0f});
}

// --- Pow ---

TEST(Pow, SameShape) {
    auto a = MakeTensor<float>({3}, {2.0f, 3.0f, 4.0f});
    auto b = MakeTensor<float>({3}, {3.0f, 2.0f, 0.5f});
    Tensor out;
    auto node = MakeNode("Pow");
    auto op = CreateOp("Pow");
    ASSERT_TRUE(op->Compute({&a, &b}, {&out}, node));
    ExpectClose(out, {8.0f, 9.0f, 2.0f});
}

TEST(Pow, BroadcastScalar) {
    auto a = MakeTensor<float>({3}, {1.0f, 2.0f, 3.0f});
    auto b = MakeTensor<float>({}, {2.0f});
    Tensor out;
    auto node = MakeNode("Pow");
    auto op = CreateOp("Pow");
    ASSERT_TRUE(op->Compute({&a, &b}, {&out}, node));
    ExpectClose(out, {1.0f, 4.0f, 9.0f});
}

}  // namespace test
}  // namespace onnx_runner
