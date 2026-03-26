// CPU Sqrt 算子。
//
// 逐元素平方根：output[i] = sqrt(input[i])，仅支持 float32。
//
// 计算步骤:
//   1. 校验输入 1 个、输出 1 个、dtype 为 float32
//   2. 分配与输入同 shape 的输出张量
//   3. 逐元素调用 std::sqrt
//
// 示例:
//   输入  [0.0, 1.0, 4.0, 9.0, 16.0]
//   输出  [0.0, 1.0, 2.0, 3.0, 4.0]
//
// 示例 (小数):
//   输入  [2.0, 0.25]
//   输出  [1.4142, 0.5]
#pragma once

#include "ops/operator.h"

namespace onnx_runner {

class Sqrt : public Operator
{
public:
    std::string_view OpType() const override { return "Sqrt"; }
    bool Compute(std::vector<Tensor const*> const& inputs,
                 std::vector<Tensor*> const& outputs,
                 Node const& node) override;
};

}  // namespace onnx_runner
