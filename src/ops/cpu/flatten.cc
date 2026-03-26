// CPU Flatten 算子。
// 将输入从 axis 处展平为 2D：[d0*...*d(axis-1), d(axis)*...*d(rank-1)]。
// 默认 axis=1，即 [N, rest]。
#include "ops/cpu/flatten.h"

#include "spdlog/spdlog.h"

#include "onnx/graph.h"
#include "ops/op_registry.h"
#include "tensor/tensor.h"

namespace onnx_runner {

namespace {

int64_t GetIntAttr(Node const& node, std::string const& name, int64_t default_val)
{
    if (!node.attributes.contains(name)) return default_val;
    return node.attributes.at(name).i();
}

}  // namespace

bool Flatten::Compute(std::vector<Tensor const*> const& inputs,
                      std::vector<Tensor*> const& outputs,
                      Node const& node)
{
    if (inputs.size() != 1 || outputs.empty()) {
        spdlog::error("Flatten: expected 1 input and at least 1 output");
        return false;
    }

    auto const* x = inputs[0];
    int const rank = x->Rank();
    int64_t axis = GetIntAttr(node, "axis", 1);
    if (axis < 0) axis += rank;

    if (axis < 0 || axis > rank) {
        spdlog::error("Flatten: invalid axis {}", axis);
        return false;
    }

    auto const& x_shape = x->GetShape();

    int64_t outer = 1;
    for (int64_t i = 0; i < axis; ++i) outer *= x_shape[i];
    int64_t inner = 1;
    for (int64_t i = axis; i < rank; ++i) inner *= x_shape[i];

    Tensor result = x->Clone();
    result.Reshape({outer, inner});
    *outputs[0] = std::move(result);
    return true;
}

REGISTER_OP(Flatten);

}  // namespace onnx_runner
