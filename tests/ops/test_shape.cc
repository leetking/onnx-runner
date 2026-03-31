// Shape 操作算子测试：Reshape, Transpose, Squeeze, Flatten, Shape。
#include "test_helpers.h"

namespace onnx_runner {
namespace test {

// --- Reshape ---

TEST(Reshape, Basic) {
    auto x = MakeTensor<float>({2, 3}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
    auto shape = MakeTensor<int64_t>({2}, {3, 2});
    Tensor out;
    auto node = MakeNode("Reshape");
    auto op = CreateOp("Reshape");
    ASSERT_TRUE(op->Compute({&x, &shape}, {&out}, node));
    ExpectShape(out, {3, 2});
    ExpectClose(out, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
}

TEST(Reshape, InferDim) {
    // -1 推断维度
    auto x = MakeTensor<float>({2, 3}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
    auto shape = MakeTensor<int64_t>({3}, {1, -1, 2});
    Tensor out;
    auto node = MakeNode("Reshape");
    auto op = CreateOp("Reshape");
    ASSERT_TRUE(op->Compute({&x, &shape}, {&out}, node));
    ExpectShape(out, {1, 3, 2});
}

TEST(Reshape, ZeroDim) {
    // 0 表示保留原始维度
    auto x = MakeTensor<float>({2, 3}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
    auto shape = MakeTensor<int64_t>({2}, {0, -1});
    Tensor out;
    auto node = MakeNode("Reshape");
    auto op = CreateOp("Reshape");
    ASSERT_TRUE(op->Compute({&x, &shape}, {&out}, node));
    ExpectShape(out, {2, 3});
}

TEST(Reshape, Flatten) {
    auto x = MakeTensor<float>({2, 3}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
    auto shape = MakeTensor<int64_t>({1}, {-1});
    Tensor out;
    auto node = MakeNode("Reshape");
    auto op = CreateOp("Reshape");
    ASSERT_TRUE(op->Compute({&x, &shape}, {&out}, node));
    ExpectShape(out, {6});
}

// --- Transpose ---

TEST(Transpose, Basic2D) {
    auto x = MakeTensor<float>({2, 3}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
    Tensor out;
    auto node = MakeNode("Transpose");
    SetIntsAttr(node, "perm", {1, 0});
    auto op = CreateOp("Transpose");
    ASSERT_TRUE(op->Compute({&x}, {&out}, node));
    ExpectShape(out, {3, 2});
    ExpectClose(out, {1.0f, 4.0f, 2.0f, 5.0f, 3.0f, 6.0f});
}

TEST(Transpose, Basic3D) {
    auto x = MakeTensor<float>({2, 3, 1}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
    Tensor out;
    auto node = MakeNode("Transpose");
    SetIntsAttr(node, "perm", {2, 0, 1});
    auto op = CreateOp("Transpose");
    ASSERT_TRUE(op->Compute({&x}, {&out}, node));
    ExpectShape(out, {1, 2, 3});
    ExpectClose(out, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
}

// --- Squeeze ---

TEST(Squeeze, Basic) {
    auto x = MakeTensor<float>({1, 3, 1}, {1.0f, 2.0f, 3.0f});
    auto axes = MakeTensor<int64_t>({2}, {0, 2});
    Tensor out;
    auto node = MakeNode("Squeeze");
    auto op = CreateOp("Squeeze");
    ASSERT_TRUE(op->Compute({&x, &axes}, {&out}, node));
    ExpectShape(out, {3});
    ExpectClose(out, {1.0f, 2.0f, 3.0f});
}

TEST(Squeeze, SingleAxis) {
    auto x = MakeTensor<float>({1, 3}, {1.0f, 2.0f, 3.0f});
    auto axes = MakeTensor<int64_t>({1}, {0});
    Tensor out;
    auto node = MakeNode("Squeeze");
    auto op = CreateOp("Squeeze");
    ASSERT_TRUE(op->Compute({&x, &axes}, {&out}, node));
    ExpectShape(out, {3});
}

// --- Flatten ---

TEST(Flatten, DefaultAxis) {
    // 默认 axis=1: [2,3,4] → [2, 12]
    auto x = MakeTensor<float>({2, 3, 2}, {
        1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f,
        7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f,
    });
    Tensor out;
    auto node = MakeNode("Flatten");
    auto op = CreateOp("Flatten");
    ASSERT_TRUE(op->Compute({&x}, {&out}, node));
    ExpectShape(out, {2, 6});
}

TEST(Flatten, Axis0) {
    auto x = MakeTensor<float>({2, 3}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
    Tensor out;
    auto node = MakeNode("Flatten");
    SetIntAttr(node, "axis", 0);
    auto op = CreateOp("Flatten");
    ASSERT_TRUE(op->Compute({&x}, {&out}, node));
    ExpectShape(out, {1, 6});
}

// --- Shape ---

TEST(Shape, Basic) {
    auto x = MakeTensor<float>({2, 3, 4}, {
        0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
    });
    Tensor out;
    auto node = MakeNode("Shape");
    auto op = CreateOp("Shape");
    ASSERT_TRUE(op->Compute({&x}, {&out}, node));
    ExpectShape(out, {3});
    ExpectEqual<int64_t>(out, {2, 3, 4});
}

TEST(Shape, Scalar) {
    auto x = MakeTensor<float>({}, {42.0f});
    Tensor out;
    auto node = MakeNode("Shape");
    auto op = CreateOp("Shape");
    ASSERT_TRUE(op->Compute({&x}, {&out}, node));
    ExpectShape(out, {0});
}

}  // namespace test
}  // namespace onnx_runner
