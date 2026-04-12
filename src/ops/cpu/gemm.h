// CPU Gemm （GEneral Matrix to Matrix Multiplication）算子。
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
