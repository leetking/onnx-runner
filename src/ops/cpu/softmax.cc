// CPU Softmax 算子实现。
// Softmax(x, axis): 沿 axis 维度计算 softmax。
// opset < 13 时 axis 默认 1，且对 axis 及之后的维度做 flatten；
// opset >= 13 时 axis 默认 -1，仅沿该维度计算。
// 这里实现 opset >= 13 语义（纯沿 axis 维度），对 MNIST [1,10] 两种语义等价。
#include "ops/cpu/softmax.h"

#include <algorithm>
#include <cmath>

#include "fmt/core.h"

#include "onnx/graph.h"
#include "ops/op_registry.h"
#include "tensor/tensor.h"

namespace onnx_runner {

bool Softmax::Compute(std::vector<Tensor const*> const& inputs,
                      std::vector<Tensor*> const& outputs,
                      Node const& node)
{
    if (inputs.size() != 1 || outputs.size() != 1) {
        fmt::print(stderr, "Softmax: expected 1 input and 1 output\n");
        return false;
    }

    auto const* x = inputs[0];
    if (x->GetDataType() != DataType::kFloat32) {
        fmt::print(stderr, "Softmax: only float32 supported\n");
        return false;
    }

    // 读取 axis 属性，默认 -1
    int64_t axis = -1;
    if (node.attributes.contains("axis")) {
        axis = node.attributes.at("axis").i();
    }
    int const rank = x->Rank();
    if (axis < 0) axis += rank;
    if (axis < 0 || axis >= rank) {
        fmt::print(stderr, "Softmax: invalid axis {}\n", axis);
        return false;
    }

    auto const& shape = x->GetShape();

    // 将 shape 拆分为 outer × axis_dim × inner
    int64_t outer = 1;
    for (int i = 0; i < axis; ++i) outer *= shape[i];
    int64_t const axis_dim = shape[axis];
    int64_t inner = 1;
    for (int i = axis + 1; i < rank; ++i) inner *= shape[i];

    Tensor result(x->GetShape(), DataType::kFloat32);
    float const* in = x->Data<float>();
    float* out = result.Data<float>();

    for (int64_t o = 0; o < outer; ++o) {
        for (int64_t i = 0; i < inner; ++i) {
            // 找 max（数值稳定性）
            float max_val = -std::numeric_limits<float>::infinity();
            for (int64_t a = 0; a < axis_dim; ++a) {
                int64_t idx = (o * axis_dim + a) * inner + i;
                max_val = std::max(max_val, in[idx]);
            }

            // exp 并求和
            float sum = 0.0f;
            for (int64_t a = 0; a < axis_dim; ++a) {
                int64_t idx = (o * axis_dim + a) * inner + i;
                float val = std::exp(in[idx] - max_val);
                out[idx] = val;
                sum += val;
            }

            // 归一化
            for (int64_t a = 0; a < axis_dim; ++a) {
                int64_t idx = (o * axis_dim + a) * inner + i;
                out[idx] /= sum;
            }
        }
    }

    *outputs[0] = std::move(result);
    return true;
}

}  // namespace onnx_runner

REGISTER_OP(onnx_runner::Softmax);
