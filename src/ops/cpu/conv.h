// CPU Conv 算子（2D 卷积）。
#pragma once

#include "ops/operator.h"

namespace onnx_runner {

class Conv : public Operator
{
public:
    std::string_view OpType() const override { return "Conv"; }
    bool Compute(std::vector<Tensor const*> const& inputs,
                 std::vector<Tensor*> const& outputs,
                 Node const& node) override;
};

}  // namespace onnx_runner
