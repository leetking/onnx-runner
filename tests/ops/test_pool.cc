// 池化算子测试：MaxPool, GlobalAvgPool。
#include "test_helpers.h"

namespace onnx_runner {
namespace test {

// --- MaxPool ---

TEST(MaxPool, Basic2x2) {
    auto x = MakeTensor<float>({1, 1, 4, 4}, {
        1.0f, 2.0f, 3.0f, 4.0f,
        5.0f, 6.0f, 7.0f, 8.0f,
        9.0f, 10.0f, 11.0f, 12.0f,
        13.0f, 14.0f, 15.0f, 16.0f,
    });
    Tensor out;
    auto node = MakeNode("MaxPool");
    SetIntsAttr(node, "kernel_shape", {2, 2});
    SetIntsAttr(node, "strides", {2, 2});
    auto op = CreateOp("MaxPool");
    ASSERT_TRUE(op->Compute({&x}, {&out}, node));
    ExpectShape(out, {1, 1, 2, 2});
    ExpectClose(out, {6.0f, 8.0f, 14.0f, 16.0f});
}

TEST(MaxPool, Stride1) {
    auto x = MakeTensor<float>({1, 1, 3, 3}, {
        1.0f, 3.0f, 2.0f,
        4.0f, 6.0f, 5.0f,
        7.0f, 9.0f, 8.0f,
    });
    Tensor out;
    auto node = MakeNode("MaxPool");
    SetIntsAttr(node, "kernel_shape", {2, 2});
    SetIntsAttr(node, "strides", {1, 1});
    auto op = CreateOp("MaxPool");
    ASSERT_TRUE(op->Compute({&x}, {&out}, node));
    ExpectShape(out, {1, 1, 2, 2});
    ExpectClose(out, {6.0f, 6.0f, 9.0f, 9.0f});
}

TEST(MaxPool, WithPadding) {
    auto x = MakeTensor<float>({1, 1, 2, 2}, {1.0f, 2.0f, 3.0f, 4.0f});
    Tensor out;
    auto node = MakeNode("MaxPool");
    SetIntsAttr(node, "kernel_shape", {2, 2});
    SetIntsAttr(node, "strides", {2, 2});
    SetIntsAttr(node, "pads", {0, 0, 1, 1});
    auto op = CreateOp("MaxPool");
    ASSERT_TRUE(op->Compute({&x}, {&out}, node));
    // oH = (2+0+1-2)/2+1 = 1, oW = (2+0+1-2)/2+1 = 1
    ExpectShape(out, {1, 1, 1, 1});
    ExpectClose(out, {4.0f});
}

// --- GlobalAvgPool ---

TEST(GlobalAvgPool, Basic) {
    auto x = MakeTensor<float>({1, 2, 2, 2}, {
        1.0f, 2.0f, 3.0f, 4.0f,    // channel 0: mean=2.5
        10.0f, 20.0f, 30.0f, 40.0f, // channel 1: mean=25
    });
    Tensor out;
    auto node = MakeNode("GlobalAveragePool");
    auto op = CreateOp("GlobalAveragePool");
    ASSERT_TRUE(op->Compute({&x}, {&out}, node));
    ExpectShape(out, {1, 2, 1, 1});
    ExpectClose(out, {2.5f, 25.0f});
}

TEST(GlobalAvgPool, SingleChannel) {
    auto x = MakeTensor<float>({1, 1, 3, 3}, {
        1.0f, 2.0f, 3.0f,
        4.0f, 5.0f, 6.0f,
        7.0f, 8.0f, 9.0f,
    });
    Tensor out;
    auto node = MakeNode("GlobalAveragePool");
    auto op = CreateOp("GlobalAveragePool");
    ASSERT_TRUE(op->Compute({&x}, {&out}, node));
    ExpectShape(out, {1, 1, 1, 1});
    ExpectClose(out, {5.0f});
}

}  // namespace test
}  // namespace onnx_runner
