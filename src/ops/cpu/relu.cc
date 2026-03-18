// CPU Relu 算子实现。
// Relu: output = max(0, input)
#include "ops/cpu/relu.h"

#include <algorithm>

#include "fmt/core.h"

#include "onnx/graph.h"
#include "ops/op_registry.h"
#include "tensor/tensor.h"

namespace onnx_runner {

bool Relu::Compute(std::vector<Tensor const*> const& inputs,
                   std::vector<Tensor*> const& outputs,
                   Node const& /*node*/)
{
    if (inputs.size() != 1 || outputs.size() != 1) {
        fmt::print(stderr, "Relu: expected 1 input and 1 output\n");
        return false;
    }

    auto const* x = inputs[0];
    if (x->GetDataType() != DataType::kFloat32) {
        fmt::print(stderr, "Relu: only float32 supported\n");
        return false;
    }

    Tensor result(x->GetShape(), DataType::kFloat32);
    float const* in = x->Data<float>();
    float* out = result.Data<float>();
    int64_t const n = x->NumElements();

    for (int64_t i = 0; i < n; ++i) {
        out[i] = std::max(0.0f, in[i]);
    }

    *outputs[0] = std::move(result);
    return true;
}

}  // namespace onnx_runner

REGISTER_OP(onnx_runner::Relu);
