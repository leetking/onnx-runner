// MatMul 算子测试。
#include "test_helpers.h"

namespace onnx_runner {
namespace test {

TEST(MatMul, Basic2D) {
    auto a = MakeTensor<float>({2, 3}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
    auto b = MakeTensor<float>({3, 2}, {7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f});
    Tensor out;
    auto node = MakeNode("MatMul");
    auto op = CreateOp("MatMul");
    ASSERT_TRUE(op->Compute({&a, &b}, {&out}, node));
    ExpectShape(out, {2, 2});
    ExpectClose(out, {58.0f, 64.0f, 139.0f, 154.0f});
}

TEST(MatMul, SquareMatrix) {
    // 2×2 × 2×2
    auto a = MakeTensor<float>({2, 2}, {1.0f, 2.0f, 3.0f, 4.0f});
    auto b = MakeTensor<float>({2, 2}, {5.0f, 6.0f, 7.0f, 8.0f});
    Tensor out;
    auto node = MakeNode("MatMul");
    auto op = CreateOp("MatMul");
    ASSERT_TRUE(op->Compute({&a, &b}, {&out}, node));
    ExpectShape(out, {2, 2});
    ExpectClose(out, {19.0f, 22.0f, 43.0f, 50.0f});
}

TEST(MatMul, ColumnTimesRow) {
    // [3,1] × [1,3] = [3,3]
    auto a = MakeTensor<float>({3, 1}, {1.0f, 2.0f, 3.0f});
    auto b = MakeTensor<float>({1, 3}, {4.0f, 5.0f, 6.0f});
    Tensor out;
    auto node = MakeNode("MatMul");
    auto op = CreateOp("MatMul");
    ASSERT_TRUE(op->Compute({&a, &b}, {&out}, node));
    ExpectShape(out, {3, 3});
    ExpectClose(out, {4.0f, 5.0f, 6.0f, 8.0f, 10.0f, 12.0f, 12.0f, 15.0f, 18.0f});
}

TEST(MatMul, Identity) {
    // A × I = A
    auto a = MakeTensor<float>({2, 2}, {3.0f, 7.0f, 2.0f, 5.0f});
    auto eye = MakeTensor<float>({2, 2}, {1.0f, 0.0f, 0.0f, 1.0f});
    Tensor out;
    auto node = MakeNode("MatMul");
    auto op = CreateOp("MatMul");
    ASSERT_TRUE(op->Compute({&a, &eye}, {&out}, node));
    ExpectClose(out, {3.0f, 7.0f, 2.0f, 5.0f});
}

// -- 1D 输入 --

TEST(MatMul, Vec1DxMat2D) {
    // [3] × [3,2] → [2]  (行向量左乘矩阵，结果去掉前导维度)
    auto a = MakeTensor<float>({3}, {1.0f, 2.0f, 3.0f});
    auto b = MakeTensor<float>({3, 2}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
    Tensor out;
    auto node = MakeNode("MatMul");
    auto op = CreateOp("MatMul");
    ASSERT_TRUE(op->Compute({&a, &b}, {&out}, node));
    ExpectShape(out, {2});
    // [1,2,3] × [[1,2],[3,4],[5,6]] = [1+6+15, 2+8+18] = [22, 28]
    ExpectClose(out, {22.0f, 28.0f});
}

TEST(MatMul, Mat2DxVec1D) {
    // [2,3] × [3] → [2]  (矩阵右乘列向量，结果去掉末尾维度)
    auto a = MakeTensor<float>({2, 3}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
    auto b = MakeTensor<float>({3}, {1.0f, 2.0f, 3.0f});
    Tensor out;
    auto node = MakeNode("MatMul");
    auto op = CreateOp("MatMul");
    ASSERT_TRUE(op->Compute({&a, &b}, {&out}, node));
    ExpectShape(out, {2});
    // [[1,2,3],[4,5,6]] × [1,2,3]^T = [1+4+9, 4+10+18] = [14, 32]
    ExpectClose(out, {14.0f, 32.0f});
}

TEST(MatMul, Vec1DxVec1D) {
    // [3] × [3] → 标量 (内积)
    auto a = MakeTensor<float>({3}, {1.0f, 2.0f, 3.0f});
    auto b = MakeTensor<float>({3}, {4.0f, 5.0f, 6.0f});
    Tensor out;
    auto node = MakeNode("MatMul");
    auto op = CreateOp("MatMul");
    ASSERT_TRUE(op->Compute({&a, &b}, {&out}, node));
    ExpectShape(out, {1});
    // 1*4 + 2*5 + 3*6 = 32
    ExpectClose(out, {32.0f});
}

// -- broadcast batch --

TEST(MatMul, Broadcast3Dx2D) {
    // [2,2,3] × [3,2] → [2,2,2]  (B 的 batch 维度 broadcast)
    auto a = MakeTensor<float>({2, 2, 3}, {
        1.0f, 2.0f, 3.0f,  4.0f,  5.0f,  6.0f,   // batch 0
        7.0f, 8.0f, 9.0f,  10.0f, 11.0f, 12.0f,   // batch 1
    });
    auto b = MakeTensor<float>({3, 2}, {
        1.0f, 0.0f,
        0.0f, 1.0f,
        1.0f, 1.0f,
    });
    Tensor out;
    auto node = MakeNode("MatMul");
    auto op = CreateOp("MatMul");
    ASSERT_TRUE(op->Compute({&a, &b}, {&out}, node));
    ExpectShape(out, {2, 2, 2});
    // batch 0: [[1,2,3],[4,5,6]] × [[1,0],[0,1],[1,1]]
    //   = [1+0+3, 0+2+3; 4+0+6, 0+5+6] = [4,5,10,11]
    // batch 1: [[7,8,9],[10,11,12]] × [[1,0],[0,1],[1,1]]
    //   = [7+0+9, 0+8+9; 10+0+12, 0+11+12] = [16,17,22,23]
    ExpectClose(out, {4.0f, 5.0f, 10.0f, 11.0f, 16.0f, 17.0f, 22.0f, 23.0f});
}

TEST(MatMul, BroadcastBothBatch) {
    // [1,2,3] × [2,3,2] → [2,2,2]  (A 的 batch 维度 1 broadcast 到 2)
    auto a = MakeTensor<float>({1, 2, 3}, {
        1.0f, 2.0f, 3.0f,
        4.0f, 5.0f, 6.0f,
    });
    auto b = MakeTensor<float>({2, 3, 2}, {
        1.0f, 0.0f,  0.0f, 1.0f,  1.0f, 0.0f,   // batch 0
        0.0f, 1.0f,  1.0f, 0.0f,  0.0f, 1.0f,   // batch 1
    });
    Tensor out;
    auto node = MakeNode("MatMul");
    auto op = CreateOp("MatMul");
    ASSERT_TRUE(op->Compute({&a, &b}, {&out}, node));
    ExpectShape(out, {2, 2, 2});
    // batch 0: [[1,2,3],[4,5,6]] × [[1,0],[0,1],[1,0]]
    //   = [1+0+3, 0+2+0; 4+0+6, 0+5+0] = [4,2,10,5]
    // batch 1: [[1,2,3],[4,5,6]] × [[0,1],[1,0],[0,1]]
    //   = [0+2+0, 1+0+3; 0+5+0, 4+0+6] = [2,4,5,10]
    ExpectClose(out, {4.0f, 2.0f, 10.0f, 5.0f, 2.0f, 4.0f, 5.0f, 10.0f});
}

TEST(MatMul, Broadcast1DxBatch3D) {
    // [4] × [2,4,3] → [2,3]  (1D 左乘 3D batch，结果去掉前导维度)
    auto a = MakeTensor<float>({4}, {1.0f, 0.0f, 1.0f, 0.0f});
    auto b = MakeTensor<float>({2, 4, 3}, {
        1.0f, 2.0f, 3.0f,  4.0f, 5.0f, 6.0f,
        7.0f, 8.0f, 9.0f,  10.0f, 11.0f, 12.0f,  // batch 0
        2.0f, 0.0f, 1.0f,  0.0f, 3.0f, 0.0f,
        1.0f, 0.0f, 2.0f,  0.0f, 0.0f, 3.0f,     // batch 1
    });
    Tensor out;
    auto node = MakeNode("MatMul");
    auto op = CreateOp("MatMul");
    ASSERT_TRUE(op->Compute({&a, &b}, {&out}, node));
    ExpectShape(out, {2, 3});
    // batch 0: [1,0,1,0] × [[1,2,3],[4,5,6],[7,8,9],[10,11,12]]
    //   = [1+0+7+0, 2+0+8+0, 3+0+9+0] = [8,10,12]
    // batch 1: [1,0,1,0] × [[2,0,1],[0,3,0],[1,0,2],[0,0,3]]
    //   = [2+0+1+0, 0+0+0+0, 1+0+2+0] = [3,0,3]
    ExpectClose(out, {8.0f, 10.0f, 12.0f, 3.0f, 0.0f, 3.0f});
}

}  // namespace test
}  // namespace onnx_runner
