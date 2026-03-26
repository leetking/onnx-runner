// CPU Relu 算子。
//
// 逐元素整流线性单元：output[i] = max(0, input[i])
// 仅支持 float32。
//
// 计算步骤:
//   1. 校验输入 1 个、输出 1 个、dtype 为 float32
//   2. 分配与输入同 shape 的输出张量
//   3. 逐元素：若 input[i] > 0 则 output[i] = input[i]，否则 output[i] = 0
//
// 示例:
//   输入  [-1.0, 0.0, 2.0, -3.0, 0.5]
//   输出  [0.0, 0.0, 2.0, 0.0, 0.5]
#pragma once

#include "ops/operator.h"

namespace onnx_runner {

class Relu : public Operator
{
public:
    std::string_view OpType() const override { return "Relu"; }
    bool Compute(std::vector<Tensor const*> const& inputs,
                 std::vector<Tensor*> const& outputs,
                 Node const& node) override;
};

}  // namespace onnx_runner
