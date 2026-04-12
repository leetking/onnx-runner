// CPU 算术算子：Add, Sub, Mul, Div, Pow，支持 numpy broadcast。
#pragma once

#include "ops/operator.h"

namespace onnx_runner {

class Add : public Operator
{
public:
    std::string_view OpType() const override { return "Add"; }
    bool Compute(std::vector<Tensor const*> const& inputs,
                 std::vector<Tensor*> const& outputs,
                 Node const& node) override;
};

class Sub : public Operator
{
public:
    std::string_view OpType() const override { return "Sub"; }
    bool Compute(std::vector<Tensor const*> const& inputs,
                 std::vector<Tensor*> const& outputs,
                 Node const& node) override;
};

class Mul : public Operator
{
public:
    std::string_view OpType() const override { return "Mul"; }
    bool Compute(std::vector<Tensor const*> const& inputs,
                 std::vector<Tensor*> const& outputs,
                 Node const& node) override;
};

class Div : public Operator
{
public:
    std::string_view OpType() const override { return "Div"; }
    bool Compute(std::vector<Tensor const*> const& inputs,
                 std::vector<Tensor*> const& outputs,
                 Node const& node) override;
};

class Pow : public Operator
{
public:
    std::string_view OpType() const override { return "Pow"; }
    bool Compute(std::vector<Tensor const*> const& inputs,
                 std::vector<Tensor*> const& outputs,
                 Node const& node) override;
};

}  // namespace onnx_runner
