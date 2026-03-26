// CPU BatchNormalization 算子（推理模式）。
//
// 对每个通道独立做归一化：y = scale * (x - mean) / sqrt(var + epsilon) + bias
//
// 输入:
//   x[N,C,H,W]  — 输入特征图
//   scale[C]     — 每通道缩放因子
//   bias[C]      — 每通道偏置
//   mean[C]      — 预计算的通道均值
//   var[C]       — 预计算的通道方差
//
// 属性:
//   epsilon (float, 默认 1e-5): 防止除零的小常数
//
// 计算步骤:
//   1. 对每个样本 n、每个通道 c：
//      a. 计算 inv_std = 1 / sqrt(var[c] + epsilon)
//      b. 对该通道所有空间位置 (h, w)：
//         y[n,c,h,w] = scale[c] * (x[n,c,h,w] - mean[c]) * inv_std + bias[c]
//
// 示例:
//   x = [[[[0.0, 1.0], [2.0, 3.0]]]]  shape=[1,1,2,2]
//   scale = [2.0], bias = [1.0], mean = [1.5], var = [1.25], epsilon = 0
//   inv_std = 1/sqrt(1.25) ≈ 0.8944
//   output[0,0,0,0] = 2.0 * (0.0 - 1.5) * 0.8944 + 1.0 ≈ -1.683
//   output[0,0,0,1] = 2.0 * (1.0 - 1.5) * 0.8944 + 1.0 ≈  0.106
//   output[0,0,1,0] = 2.0 * (2.0 - 1.5) * 0.8944 + 1.0 ≈  1.894
//   output[0,0,1,1] = 2.0 * (3.0 - 1.5) * 0.8944 + 1.0 ≈  3.683
#pragma once

#include "ops/operator.h"

namespace onnx_runner {

class BatchNorm : public Operator
{
public:
    std::string_view OpType() const override { return "BatchNormalization"; }
    bool Compute(std::vector<Tensor const*> const& inputs,
                 std::vector<Tensor*> const& outputs,
                 Node const& node) override;
};

}  // namespace onnx_runner
