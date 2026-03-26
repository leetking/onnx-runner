// CPU Gemm （GEneral Matrix to Matrix Multiplication）算子。
//
// 通用矩阵乘加: Y = alpha * A' * B' + beta * C
// 其中 A' = transA ? A^T : A,  B' = transB ? B^T : B
//
// 输入:
//   A (2D 矩阵)
//   B (2D 矩阵)
//   C (可选，支持 unidirectional broadcast 到输出 shape)
//
// 属性:
//   alpha (float, 默认 1.0): 乘法缩放因子
//   beta (float, 默认 1.0): 偏置缩放因子
//   transA (int, 默认 0): 是否转置 A
//   transB (int, 默认 0): 是否转置 B
//
// 计算步骤:
//   1. 根据 transA/transB 确定有效 shape：A'[M,K], B'[K,N]
//   2. 校验内维度 K 一致
//   3. 分配输出 [M,N]
//   4. 计算矩阵乘 alpha * A' * B'（朴素三重循环 or ikj 优化）
//   5. 若有 C，将 beta * C broadcast 加到输出每个元素
//
// 示例 (基础):
//   A = [[1,2,3],[4,5,6]]  shape=[2,3]
//   B = [[1,0],[0,1],[1,1]]  shape=[3,2]
//   alpha=1, beta=0, 无 C
//   output = [[4,5],[10,11]]  shape=[2,4]  (标准矩阵乘)
//
// 示例 (带 transB 和偏置):
//   A shape=[2,3], B shape=[4,3] (transB=1 → B' shape=[3,4])
//   C = [1,2,3,4]  shape=[4]  (broadcast 到每行)
//   alpha=1, beta=1
//   output shape=[2,4]  (A * B^T + C)
#pragma once

#include "ops/operator.h"

namespace onnx_runner {

class Gemm : public Operator
{
public:
    std::string_view OpType() const override { return "Gemm"; }
    bool Compute(std::vector<Tensor const*> const& inputs,
                 std::vector<Tensor*> const& outputs,
                 Node const& node) override;
};

}  // namespace onnx_runner
