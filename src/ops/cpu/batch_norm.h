// CPU BatchNormalization 算子（推理模式）。
#pragma once

#include "ops/operator.h"

namespace onnx_runner {

class BatchNorm : public Operator
{
public:
    std::string_view OpType() const override { return "BatchNormalization"; }
    bool Compute(std::vector<Tensor const*> const& inputs,
                 std::vector<Tensor*> const& outputs,
                 Node const& node) override;
};

}  // namespace onnx_runner
