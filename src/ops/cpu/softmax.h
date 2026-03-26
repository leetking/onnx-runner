// CPU Softmax 算子。
//
// 沿 axis 维度将输入转化为概率分布（所有值为正且和为 1）。
// opset >= 13 语义：axis 默认 -1，仅沿该单一维度计算。
//
// 公式: output[i] = exp(x[i] - max_x) / sum_j(exp(x[j] - max_x))
// 其中 max_x 是沿 axis 的最大值，用于数值稳定性。
//
// 属性:
//   axis (int, 默认 -1): softmax 计算维度，支持负索引
//
// 计算步骤:
//   1. 将 shape 分解为 outer × axis_dim × inner
//   2. 对每组 (outer, inner) 坐标：
//      a. 遍历 axis 维度，找最大值 max_val（数值稳定性）
//      b. 遍历 axis 维度，计算 exp(x - max_val) 并累加 sum
//      c. 遍历 axis 维度，除以 sum 得到归一化概率
//
// 示例 (1D):
//   输入  [1.0, 2.0, 3.0]  axis=0
//   max = 3.0
//   exp([1-3, 2-3, 3-3]) = [0.0498, 0.1353, 0.3679]
//   sum = 0.5530
//   输出 = [0.0900, 0.2447, 0.6652]  (和为 1.0)
//
// 示例 (2D, axis=1):
//   输入 = [[1, 2], [3, 4]]  shape=[2,2]
//   第 0 行: softmax([1,2]) = [0.2689, 0.7311]
//   第 1 行: softmax([3,4]) = [0.2689, 0.7311]
//   输出 = [[0.2689, 0.7311], [0.2689, 0.7311]]
#pragma once

#include "ops/operator.h"

namespace onnx_runner {

class Softmax : public Operator
{
public:
    std::string_view OpType() const override { return "Softmax"; }
    bool Compute(std::vector<Tensor const*> const& inputs,
                 std::vector<Tensor*> const& outputs,
                 Node const& node) override;
};

}  // namespace onnx_runner
