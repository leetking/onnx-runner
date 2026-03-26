// CPU MatMul 算子。
//
// 矩阵乘法，支持完整 ONNX 语义：2D、batch N-D、1D 向量乘。
//
// 计算步骤:
//   1. 若 A 是 1D [K]，提升为 [1,K]，标记最终需去掉输出前导维
//   2. 若 B 是 1D [K]，提升为 [K,1]，标记最终需去掉输出末尾维
//   3. 提取矩阵维度：A'[..., M, K] × B'[..., K, N] → [..., M, N]
//   4. 校验内维度 K 一致
//   5. 提取 batch 维度（去掉最后两维），执行 numpy broadcast 得到输出 batch shape
//   6. 遍历 batch：将 batch flat index 展开为 batch 坐标，broadcast 回 A、B 的 batch offset
//   7. 对每个 batch 调用朴素 Gemm2D(M, K, N) 计算矩阵乘
//   8. 若步骤 1/2 标记了 squeeze，reshape 去掉对应维度
//
// 示例 (2D × 2D):
//   A = [[1,2],[3,4]]  shape=[2,2]
//   B = [[5,6],[7,8]]  shape=[2,2]
//   output = [[19,22],[43,50]]  shape=[2,2]
//
// 示例 (batch matmul):
//   A shape=[2,3,4], B shape=[2,4,5]
//   对 batch=0: A[0] shape=[3,4] × B[0] shape=[4,5] → [3,5]
//   对 batch=1: A[1] shape=[3,4] × B[1] shape=[4,5] → [3,5]
//   output shape=[2,3,5]
//
// 示例 (batch broadcast):
//   A shape=[1,12,64,32], B shape=[1,12,32,64]
//   output shape=[1,12,64,64]  (batch [1,12] broadcast 一致)
//
// 示例 (1D × 2D，向量左乘):
//   A = [1,2,3]  shape=[3]  → 提升为 [1,3]
//   B = [[1,0],[0,1],[1,1]]  shape=[3,2]
//   [1,3] × [3,2] → [1,2] → squeeze 前导维 → output = [2,4]  shape=[2]
//
// 示例 (2D × 1D，矩阵右乘向量):
//   A = [[1,2],[3,4]]  shape=[2,2]
//   B = [5,6]  shape=[2]  → 提升为 [2,1]
//   [2,2] × [2,1] → [2,1] → squeeze 末尾维 → output = [17,39]  shape=[2]
#pragma once

#include "ops/operator.h"

namespace onnx_runner {

class MatMul : public Operator
{
public:
    std::string_view OpType() const override { return "MatMul"; }
    bool Compute(std::vector<Tensor const*> const& inputs,
                 std::vector<Tensor*> const& outputs,
                 Node const& node) override;
};

}  // namespace onnx_runner
