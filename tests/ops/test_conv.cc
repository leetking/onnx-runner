// Conv 算子测试。
#include "test_helpers.h"

namespace onnx_runner {
namespace test {

TEST(Conv, Basic3x3) {
    // 1×1×5×5 input, 1×1×3×3 kernel, no padding, stride 1
    auto x = MakeTensor<float>({1, 1, 5, 5}, {
        1.0f, 2.0f, 3.0f, 4.0f, 5.0f,
        6.0f, 7.0f, 8.0f, 9.0f, 10.0f,
        11.0f, 12.0f, 13.0f, 14.0f, 15.0f,
        16.0f, 17.0f, 18.0f, 19.0f, 20.0f,
        21.0f, 22.0f, 23.0f, 24.0f, 25.0f,
    });
    auto w = MakeTensor<float>({1, 1, 3, 3}, {
        1.0f, 0.0f, -1.0f,
        1.0f, 0.0f, -1.0f,
        1.0f, 0.0f, -1.0f,
    });
    Tensor out;
    auto node = MakeNode("Conv");
    SetIntsAttr(node, "kernel_shape", {3, 3});
    SetIntsAttr(node, "strides", {1, 1});
    SetIntsAttr(node, "pads", {0, 0, 0, 0});
    auto op = CreateOp("Conv");
    ASSERT_TRUE(op->Compute({&x, &w}, {&out}, node));
    ExpectShape(out, {1, 1, 3, 3});
    // 垂直 Sobel-like 滤波：每个输出为 (left_col - right_col) 之和
    // [0,0]: (1+6+11) - (3+8+13) = 18 - 24 = -6
    ExpectClose(out, {-6.0f, -6.0f, -6.0f, -6.0f, -6.0f, -6.0f, -6.0f, -6.0f, -6.0f});
}

TEST(Conv, WithPadding) {
    // 1×1×3×3 input, 1×1×3×3 kernel, padding=1 → output 3×3
    auto x = MakeTensor<float>({1, 1, 3, 3}, {
        1.0f, 2.0f, 3.0f,
        4.0f, 5.0f, 6.0f,
        7.0f, 8.0f, 9.0f,
    });
    auto w = MakeTensor<float>({1, 1, 3, 3}, {
        0.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f,
        0.0f, 0.0f, 0.0f,
    });
    Tensor out;
    auto node = MakeNode("Conv");
    SetIntsAttr(node, "kernel_shape", {3, 3});
    SetIntsAttr(node, "pads", {1, 1, 1, 1});
    auto op = CreateOp("Conv");
    ASSERT_TRUE(op->Compute({&x, &w}, {&out}, node));
    ExpectShape(out, {1, 1, 3, 3});
    // Identity kernel with padding=1 → output = input
    ExpectClose(out, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f});
}

TEST(Conv, Stride2) {
    // 1×1×4×4 input, 1×1×2×2 kernel, stride=2
    auto x = MakeTensor<float>({1, 1, 4, 4}, {
        1.0f, 2.0f, 3.0f, 4.0f,
        5.0f, 6.0f, 7.0f, 8.0f,
        9.0f, 10.0f, 11.0f, 12.0f,
        13.0f, 14.0f, 15.0f, 16.0f,
    });
    auto w = MakeTensor<float>({1, 1, 2, 2}, {1.0f, 1.0f, 1.0f, 1.0f});
    Tensor out;
    auto node = MakeNode("Conv");
    SetIntsAttr(node, "kernel_shape", {2, 2});
    SetIntsAttr(node, "strides", {2, 2});
    auto op = CreateOp("Conv");
    ASSERT_TRUE(op->Compute({&x, &w}, {&out}, node));
    ExpectShape(out, {1, 1, 2, 2});
    // [0,0]: 1+2+5+6=14, [0,1]: 3+4+7+8=22, [1,0]: 9+10+13+14=46, [1,1]: 11+12+15+16=54
    ExpectClose(out, {14.0f, 22.0f, 46.0f, 54.0f});
}

TEST(Conv, WithBias) {
    auto x = MakeTensor<float>({1, 1, 2, 2}, {1.0f, 2.0f, 3.0f, 4.0f});
    auto w = MakeTensor<float>({1, 1, 1, 1}, {2.0f});
    auto bias = MakeTensor<float>({1}, {10.0f});
    Tensor out;
    auto node = MakeNode("Conv");
    SetIntsAttr(node, "kernel_shape", {1, 1});
    auto op = CreateOp("Conv");
    ASSERT_TRUE(op->Compute({&x, &w, &bias}, {&out}, node));
    ExpectShape(out, {1, 1, 2, 2});
    ExpectClose(out, {12.0f, 14.0f, 16.0f, 18.0f});
}

}  // namespace test
}  // namespace onnx_runner
