// CPU MatMulInteger 算子。
//
// 整数矩阵乘法：Y = (A - a_zero_point) * (B - b_zero_point)，输出 int32。
// 支持 batch broadcast 和 1D 输入提升（与 MatMul 相同语义）。
// A/B 类型为 uint8 或 int8，zero_point 可选。
#pragma once

#include "ops/operator.h"

namespace onnx_runner {

class MatMulInteger : public Operator
{
public:
    std::string_view OpType() const override { return "MatMulInteger"; }
    bool Compute(std::vector<Tensor const*> const& inputs,
                 std::vector<Tensor*> const& outputs,
                 Node const& node) override;
};

}  // namespace onnx_runner
