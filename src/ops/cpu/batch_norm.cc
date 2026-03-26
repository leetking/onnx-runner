// CPU BatchNormalization 算子（推理模式）。
// y = (x - mean) / sqrt(var + epsilon) * scale + bias
// 输入：x, scale, bias, mean, var（均为 float32）
// 属性：epsilon（默认 1e-5）

#include "ops/cpu/batch_norm.h"

#include <cmath>

#include "spdlog/spdlog.h"

#include "onnx/graph.h"
#include "ops/op_registry.h"
#include "tensor/tensor.h"

namespace onnx_runner {

namespace {

float GetFloatAttr(Node const& node, std::string const& name, float default_val)
{
    if (!node.attributes.contains(name)) return default_val;
    return node.attributes.at(name).f();
}

}  // namespace

bool BatchNorm::Compute(std::vector<Tensor const*> const& inputs,
                        std::vector<Tensor*> const& outputs,
                        Node const& node)
{
    // ONNX BatchNormalization 推理模式：5 输入，1 输出
    if (inputs.size() != 5 || outputs.empty()) {
        spdlog::error("BatchNormalization: expected 5 inputs and at least 1 output");
        return false;
    }

    auto const* x     = inputs[0];  // [N, C, ...]
    auto const* scale = inputs[1];  // [C]
    auto const* bias  = inputs[2];  // [C]
    auto const* mean  = inputs[3];  // [C]
    auto const* var   = inputs[4];  // [C]

    if (x->GetDataType() != DataType::kFloat32) {
        spdlog::error("BatchNormalization: only float32 supported");
        return false;
    }
    if (x->Rank() < 1) {
        spdlog::error("BatchNormalization: input rank must be >= 1");
        return false;
    }

    float const epsilon = GetFloatAttr(node, "epsilon", 1e-5f);

    auto const& x_shape = x->GetShape();
    int64_t const num_channels = x_shape[1];
    int64_t const num_elements = x->NumElements();

    // 每个 channel 的元素数（spatial 维度之积）
    int64_t spatial = 1;
    for (int i = 2; i < x->Rank(); ++i) spatial *= x_shape[i];

    float const* x_data     = x->Data<float>();
    float const* scale_data = scale->Data<float>();
    float const* bias_data  = bias->Data<float>();
    float const* mean_data  = mean->Data<float>();
    float const* var_data   = var->Data<float>();

    Tensor result(x_shape, DataType::kFloat32);
    float* out_data = result.Data<float>();

    // y[n, c, ...] = (x[n, c, ...] - mean[c]) / sqrt(var[c] + epsilon) * scale[c] + bias[c]
    for (int64_t i = 0; i < num_elements; ++i) {
        int64_t const c = (i / spatial) % num_channels;
        float const inv_std = 1.0f / std::sqrt(var_data[c] + epsilon);
        out_data[i] = (x_data[i] - mean_data[c]) * inv_std * scale_data[c] + bias_data[c];
    }

    *outputs[0] = std::move(result);
    return true;
}

REGISTER_OP(BatchNorm);

}  // namespace onnx_runner
