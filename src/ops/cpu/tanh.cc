// CPU Tanh 算子实现。
//
// 逐元素双曲正切：output[i] = tanh(input[i])
// tanh(x) = (e^x - e^{-x}) / (e^x + e^{-x})，值域 (-1, 1)。
// 仅支持 float32。
//
// 计算步骤:
//   1. 校验输入 1 个、输出 1 个、dtype 为 float32
//   2. 分配与输入同 shape 的输出张量
//   3. 逐元素调用 std::tanh
//
// 示例:
//   输入  [0.0, 1.0, -1.0, 2.0, -2.0]
//   输出  [0.0, 0.7616, -0.7616, 0.9640, -0.9640]
//
// 示例 (极端值):
//   输入  [100.0, -100.0]
//   输出  [1.0, -1.0]  (饱和到 ±1)
#include "ops/cpu/tanh.h"

#include <cmath>

#include "spdlog/spdlog.h"

#include "onnx/graph.h"
#include "ops/op_registry.h"
#include "tensor/tensor.h"

namespace onnx_runner {

bool Tanh::Compute(std::vector<Tensor const*> const& inputs,
                   std::vector<Tensor*> const& outputs,
                   Node const& /*node*/)
{
    if (inputs.size() != 1 || outputs.size() != 1) {
        spdlog::error("Tanh: expected 1 input and 1 output");
        return false;
    }

    auto const* x = inputs[0];
    if (x->GetDataType() != DataType::kFloat32) {
        spdlog::error("Tanh: only float32 supported");
        return false;
    }

    Tensor result(x->GetShape(), DataType::kFloat32);
    float const* in = x->Data<float>();
    float* out = result.Data<float>();
    int64_t const n = x->NumElements();

    for (int64_t i = 0; i < n; ++i) {
        out[i] = std::tanh(in[i]);
    }

    *outputs[0] = std::move(result);
    return true;
}

}  // namespace onnx_runner

REGISTER_OP(onnx_runner::Tanh);
