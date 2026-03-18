// CPU Softmax 算子。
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
