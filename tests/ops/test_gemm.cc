// Gemm 算子测试。
#include "test_helpers.h"

namespace onnx_runner {
namespace test {

TEST(Gemm, BasicNoTranspose) {
    // Y = 1.0 * A * B + 0
    auto a = MakeTensor<float>({2, 3}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
    auto b = MakeTensor<float>({3, 2}, {1.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f});
    Tensor out;
    auto node = MakeNode("Gemm");
    auto op = CreateOp("Gemm");
    ASSERT_TRUE(op->Compute({&a, &b}, {&out}, node));
    ExpectShape(out, {2, 2});
    // [1*1+2*0+3*1, 1*0+2*1+3*1] = [4, 5]
    // [4*1+5*0+6*1, 4*0+5*1+6*1] = [10, 11]
    ExpectClose(out, {4.0f, 5.0f, 10.0f, 11.0f});
}

TEST(Gemm, TransB) {
    // Y = A * B^T
    auto a = MakeTensor<float>({2, 3}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
    auto b = MakeTensor<float>({2, 3}, {1.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f});
    Tensor out;
    auto node = MakeNode("Gemm");
    SetIntAttr(node, "transB", 1);
    auto op = CreateOp("Gemm");
    ASSERT_TRUE(op->Compute({&a, &b}, {&out}, node));
    ExpectShape(out, {2, 2});
    // A * B^T: B^T is [3,2], B^T = [[1,0],[0,1],[1,1]]
    // row0: [1*1+2*0+3*1, 1*0+2*1+3*1] = [4, 5]
    // row1: [4*1+5*0+6*1, 4*0+5*1+6*1] = [10, 11]
    ExpectClose(out, {4.0f, 5.0f, 10.0f, 11.0f});
}

TEST(Gemm, TransA) {
    // Y = A^T * B, A=[3,2], A^T=[2,3]
    auto a = MakeTensor<float>({3, 2}, {1.0f, 4.0f, 2.0f, 5.0f, 3.0f, 6.0f});
    auto b = MakeTensor<float>({3, 2}, {1.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f});
    Tensor out;
    auto node = MakeNode("Gemm");
    SetIntAttr(node, "transA", 1);
    auto op = CreateOp("Gemm");
    ASSERT_TRUE(op->Compute({&a, &b}, {&out}, node));
    ExpectShape(out, {2, 2});
    // A^T = [[1,2,3],[4,5,6]], same as BasicNoTranspose
    ExpectClose(out, {4.0f, 5.0f, 10.0f, 11.0f});
}

TEST(Gemm, AlphaBetaBias) {
    // Y = 2.0 * A * B + 0.5 * C
    auto a = MakeTensor<float>({2, 2}, {1.0f, 2.0f, 3.0f, 4.0f});
    auto b = MakeTensor<float>({2, 2}, {1.0f, 0.0f, 0.0f, 1.0f});
    auto c = MakeTensor<float>({2}, {10.0f, 20.0f});
    Tensor out;
    auto node = MakeNode("Gemm");
    SetFloatAttr(node, "alpha", 2.0f);
    SetFloatAttr(node, "beta", 0.5f);
    auto op = CreateOp("Gemm");
    ASSERT_TRUE(op->Compute({&a, &b, &c}, {&out}, node));
    ExpectShape(out, {2, 2});
    // 2*A*I + 0.5*C: 2*[[1,2],[3,4]] + 0.5*[[10,20],[10,20]]
    // = [[2,4],[6,8]] + [[5,10],[5,10]] = [[7,14],[11,18]]
    ExpectClose(out, {7.0f, 14.0f, 11.0f, 18.0f});
}

}  // namespace test
}  // namespace onnx_runner
