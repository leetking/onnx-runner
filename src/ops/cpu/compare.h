// CPU 比较算子：Equal, Less, Greater, LessOrEqual, GreaterOrEqual。
//
// 二元比较运算，输出 bool 张量。支持 broadcast。
// 与 arith 算子的区别：输出 dtype 固定为 bool，不随输入类型变化。
#pragma once

#include "ops/operator.h"

namespace onnx_runner {

class Equal : public Operator
{
public:
    std::string_view OpType() const override { return "Equal"; }
    bool Compute(std::vector<Tensor const*> const& inputs,
                 std::vector<Tensor*> const& outputs,
                 Node const& node) override;
};

class Less : public Operator
{
public:
    std::string_view OpType() const override { return "Less"; }
    bool Compute(std::vector<Tensor const*> const& inputs,
                 std::vector<Tensor*> const& outputs,
                 Node const& node) override;
};

class Greater : public Operator
{
public:
    std::string_view OpType() const override { return "Greater"; }
    bool Compute(std::vector<Tensor const*> const& inputs,
                 std::vector<Tensor*> const& outputs,
                 Node const& node) override;
};

class LessOrEqual : public Operator
{
public:
    std::string_view OpType() const override { return "LessOrEqual"; }
    bool Compute(std::vector<Tensor const*> const& inputs,
                 std::vector<Tensor*> const& outputs,
                 Node const& node) override;
};

class GreaterOrEqual : public Operator
{
public:
    std::string_view OpType() const override { return "GreaterOrEqual"; }
    bool Compute(std::vector<Tensor const*> const& inputs,
                 std::vector<Tensor*> const& outputs,
                 Node const& node) override;
};

}  // namespace onnx_runner
