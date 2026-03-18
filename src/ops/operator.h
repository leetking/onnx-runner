// 算子基类。所有算子实现继承此接口。
#pragma once

#include <string_view>
#include <vector>

namespace onnx_runner {

class Tensor;
struct Node;

// 算子抽象接口，与后端无关。
//
// 输入为只读 Tensor 指针，输出为可写 Tensor 指针（初始为空，算子内部 move 赋值填充）。
// Node 引用用于访问算子属性。
class Operator
{
public:
    virtual ~Operator() = default;
    virtual std::string_view OpType() const = 0;
    virtual bool Compute(std::vector<Tensor const*> const& inputs,
                         std::vector<Tensor*> const& outputs,
                         Node const& node) = 0;
};

}  // namespace onnx_runner
