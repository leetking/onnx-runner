// CPU DequantizeLinear 算子。
//
// 将量化整数张量反量化为 float32：y = (x - zero_point) * scale
// 支持 per-tensor（标量 scale/zero_point）和 per-axis（向量 scale/zero_point）。
#pragma once

#include "ops/operator.h"

namespace onnx_runner {

class DequantizeLinear : public Operator
{
public:
    std::string_view OpType() const override { return "DequantizeLinear"; }
    bool Compute(std::vector<Tensor const*> const& inputs,
                 std::vector<Tensor*> const& outputs,
                 Node const& node) override;
};

}  // namespace onnx_runner
