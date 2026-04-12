// CPU DynamicQuantizeLinear 算子。
//
// 动态量化 float32 → uint8，同时输出 scale 和 zero_point。
// 输出：y(uint8), y_scale(float 标量), y_zero_point(uint8 标量)
#pragma once

#include "ops/operator.h"

namespace onnx_runner {

class DynamicQuantizeLinear : public Operator
{
public:
    std::string_view OpType() const override { return "DynamicQuantizeLinear"; }
    bool Compute(std::vector<Tensor const*> const& inputs,
                 std::vector<Tensor*> const& outputs,
                 Node const& node) override;
};

}  // namespace onnx_runner
