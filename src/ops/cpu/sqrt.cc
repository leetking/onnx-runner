// CPU Sqrt 算子实现。
//
// 逐元素平方根：output[i] = sqrt(input[i])，仅支持 float32。
//
// 计算步骤:
//   1. 校验输入 1 个、输出 1 个、dtype 为 float32
//   2. 分配与输入同 shape 的输出张量
//   3. 逐元素调用 std::sqrt
//
// 示例:
//   输入  [0.0, 1.0, 4.0, 9.0, 16.0]
//   输出  [0.0, 1.0, 2.0, 3.0, 4.0]
//
// 示例 (小数):
//   输入  [2.0, 0.25]
//   输出  [1.4142, 0.5]
//
// 逐元素平方根：output[i] = sqrt(input[i])，仅支持 float32。
//
// 计算步骤:
//   1. 校验输入 1 个、输出 1 个、dtype 为 float32
//   2. 分配与输入同 shape 的输出张量
//   3. 逐元素调用 std::sqrt
//
// 示例:
//   输入  [0.0, 1.0, 4.0, 9.0, 16.0]
//   输出  [0.0, 1.0, 2.0, 3.0, 4.0]
//
// 示例 (小数):
//   输入  [2.0, 0.25]
//   输出  [1.4142, 0.5]
#include "ops/cpu/sqrt.h"

#include <cmath>

#include "spdlog/spdlog.h"

#include "onnx/graph.h"
#include "ops/op_registry.h"
#include "tensor/tensor.h"

namespace onnx_runner {

bool Sqrt::Compute(std::vector<Tensor const*> const& inputs,
                   std::vector<Tensor*> const& outputs,
                   Node const& /*node*/)
{
    if (inputs.size() != 1 || outputs.size() != 1) {
        spdlog::error("Sqrt: expected 1 input and 1 output");
        return false;
    }

    auto const* x = inputs[0];
    if (x->GetDataType() != DataType::kFloat32) {
        spdlog::error("Sqrt: only float32 supported");
        return false;
    }

    Tensor result(x->GetShape(), DataType::kFloat32);
    float const* in = x->Data<float>();
    float* out = result.Data<float>();
    int64_t const n = x->NumElements();

    for (int64_t i = 0; i < n; ++i) {
        out[i] = std::sqrt(in[i]);
    }

    *outputs[0] = std::move(result);
    return true;
}

}  // namespace onnx_runner

REGISTER_OP(onnx_runner::Sqrt);
