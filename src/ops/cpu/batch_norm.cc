// CPU BatchNormalization 算子（推理模式）。
//
// 对每个通道独立做归一化：y = scale * (x - mean) / sqrt(var + epsilon) + bias
//
// 输入:
//   x[N,C,H,W]  — 输入特征图
//   scale[C]     — 每通道缩放因子
//   bias[C]      — 每通道偏置
//   mean[C]      — 预计算的通道均值
//   var[C]       — 预计算的通道方差
//
// 属性:
//   epsilon (float, 默认 1e-5): 防止除零的小常数
//
// 计算步骤:
//   1. 对每个样本 n、每个通道 c：
//      a. 计算 inv_std = 1 / sqrt(var[c] + epsilon)
//      b. 对该通道所有空间位置 (h, w)：
//         y[n,c,h,w] = scale[c] * (x[n,c,h,w] - mean[c]) * inv_std + bias[c]
//
// 示例:
//   x = [[[[0.0, 1.0], [2.0, 3.0]]]]  shape=[1,1,2,2]
//   scale = [2.0], bias = [1.0], mean = [1.5], var = [1.25], epsilon = 0
//   inv_std = 1/sqrt(1.25) ≈ 0.8944
//   output[0,0,0,0] = 2.0 * (0.0 - 1.5) * 0.8944 + 1.0 ≈ -1.683
//   output[0,0,0,1] = 2.0 * (1.0 - 1.5) * 0.8944 + 1.0 ≈  0.106
//   output[0,0,1,0] = 2.0 * (2.0 - 1.5) * 0.8944 + 1.0 ≈  1.894
//   output[0,0,1,1] = 2.0 * (3.0 - 1.5) * 0.8944 + 1.0 ≈  3.683
#include "ops/cpu/batch_norm.h"

#include <cmath>

#include "spdlog/spdlog.h"

#include "onnx/graph.h"
#include "ops/op_helpers.h"
#include "ops/op_registry.h"
#include "tensor/tensor.h"

namespace onnx_runner {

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

    float const epsilon = GetAttr<float>(node, "epsilon", 1e-5f);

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
