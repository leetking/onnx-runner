// CPU Relu 算子。
//
// 逐元素整流线性单元：output[i] = max(0, input[i])
// 仅支持 float32。
//
// 计算步骤:
//   1. 校验输入 1 个、输出 1 个、dtype 为 float32
//   2. 分配与输入同 shape 的输出张量
//   3. 逐元素：若 input[i] > 0 则 output[i] = input[i]，否则 output[i] = 0
//
// 示例:
//   输入  [-1.0, 0.0, 2.0, -3.0, 0.5]
//   输出  [0.0, 0.0, 2.0, 0.0, 0.5]
#include "ops/cpu/relu.h"

#include <algorithm>

#include "spdlog/spdlog.h"

#include "onnx/graph.h"
#include "ops/op_registry.h"
#include "tensor/tensor.h"

namespace onnx_runner {

bool Relu::Compute(std::vector<Tensor const*> const& inputs,
                   std::vector<Tensor*> const& outputs,
                   Node const& /*node*/)
{
    if (inputs.size() != 1 || outputs.size() != 1) {
        spdlog::error("Relu: expected 1 input and 1 output");
        return false;
    }

    auto const* x = inputs[0];
    if (x->GetDataType() != DataType::kFloat32) {
        spdlog::error("Relu: only float32 supported");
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
