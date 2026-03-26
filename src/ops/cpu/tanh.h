// CPU Tanh 算子。
//
// 逐元素双曲正切：output[i] = tanh(input[i])
// tanh(x) = (e^x - e^{-x}) / (e^x + e^{-x})，值域 (-1, 1)。
// 仅支持 float32。
//
// 计算步骤:
//   1. 校验输入 1 个、输出 1 个、dtype 为 float32
//   2. 分配与输入同 shape 的输出张量
//   3. 逐元素调用 std::tanh
//
// 示例:
//   输入  [0.0, 1.0, -1.0, 2.0, -2.0]
//   输出  [0.0, 0.7616, -0.7616, 0.9640, -0.9640]
//
// 示例 (极端值):
//   输入  [100.0, -100.0]
//   输出  [1.0, -1.0]  (饱和到 ±1)
#pragma once

#include "ops/operator.h"

namespace onnx_runner {

class Tanh : public Operator
{
public:
    std::string_view OpType() const override { return "Tanh"; }
    bool Compute(std::vector<Tensor const*> const& inputs,
                 std::vector<Tensor*> const& outputs,
                 Node const& node) override;
};

}  // namespace onnx_runner
