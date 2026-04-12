// CPU Squeeze / Unsqueeze 算子。
#pragma once

#include "ops/operator.h"

namespace onnx_runner {

class Squeeze : public Operator
{
public:
    std::string_view OpType() const override { return "Squeeze"; }
    bool Compute(std::vector<Tensor const*> const& inputs,
                 std::vector<Tensor*> const& outputs,
                 Node const& node) override;
};

class Unsqueeze : public Operator
{
public:
    std::string_view OpType() const override { return "Unsqueeze"; }
    bool Compute(std::vector<Tensor const*> const& inputs,
                 std::vector<Tensor*> const& outputs,
                 Node const& node) override;
};

}  // namespace onnx_runner
