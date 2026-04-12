// CPU MaxPool 算子（2D）。
#pragma once

#include "ops/operator.h"

namespace onnx_runner {

class MaxPool : public Operator
{
public:
    std::string_view OpType() const override { return "MaxPool"; }
    bool Compute(std::vector<Tensor const*> const& inputs,
                 std::vector<Tensor*> const& outputs,
                 Node const& node) override;
};

}  // namespace onnx_runner
