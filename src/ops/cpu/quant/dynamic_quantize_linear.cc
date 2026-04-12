// CPU DynamicQuantizeLinear 算子实现。
//
// 运行时动态量化：从 float32 输入自动计算 scale 和 zero_point，量化为 uint8。
// 与静态量化不同，范围完全由当前输入数据决定。
//
// 输入:
//   x          (float32)       待量化的浮点张量
//
// 输出 (3 个):
//   y          (uint8)         量化后的整数张量，shape 与 x 相同
//   y_scale    (float 标量)     缩放因子
//   y_zero_point(uint8 标量)    零点偏移
//
// 计算步骤:
//   1. 计算数据范围，强制包含 0:
//        x_min = min(0, min(x)),  x_max = max(0, max(x))
//   2. 计算 scale 和 zero_point:
//        scale = (x_max - x_min) / 255
//        zero_point = clamp(round(-x_min / scale), 0, 255)
//   3. 逐元素量化:
//        y[i] = clamp(round(x[i] / scale) + zero_point, 0, 255)
//
// 示例:
//   x = [0.0, 1.0, 2.0, 3.0, 4.0, 100.0]
//   x_min = 0.0,  x_max = 100.0
//   scale = 100.0 / 255 ≈ 0.3922
//   zero_point = clamp(round(0), 0, 255) = 0
//   y = [0, 3, 5, 8, 10, 255]
//   y_scale = 0.3922
//   y_zero_point = 0
//
// 示例 (含负值):
//   x = [-1.0, 0.0, 1.0]
//   x_min = -1.0,  x_max = 1.0
//   scale = 2.0 / 255 ≈ 0.00784
//   zero_point = clamp(round(1.0 / 0.00784), 0, 255) = 128
//   y = [0, 128, 255]
#include "ops/cpu/quant/dynamic_quantize_linear.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "spdlog/spdlog.h"

#include "onnx/graph.h"
#include "ops/op_registry.h"
#include "tensor/tensor.h"

namespace onnx_runner {

bool DynamicQuantizeLinear::Compute(std::vector<Tensor const*> const& inputs,
                                    std::vector<Tensor*> const& outputs,
                                    Node const& /*node*/)
{
    if (inputs.size() != 1 || outputs.size() != 3) {
        spdlog::error("DynamicQuantizeLinear: expected 1 input and 3 outputs");
        return false;
    }

    auto const* x = inputs[0];
    if (x->GetDataType() != DataType::kFloat32) {
        spdlog::error("DynamicQuantizeLinear: input must be float32");
        return false;
    }

    float const* x_data = x->Data<float>();
    int64_t const n = x->NumElements();

    // 计算动态范围，确保包含 0
    float x_min = 0.0f;
    float x_max = 0.0f;
    #pragma omp simd
    for (int64_t i = 0; i < n; ++i) {
        x_min = std::min(x_min, x_data[i]);
        x_max = std::max(x_max, x_data[i]);
    }

    constexpr float kQmin = 0.0f;
    constexpr float kQmax = 255.0f;

    float scale = (x_max - x_min) / (kQmax - kQmin);
    if (scale == 0.0f) {
        scale = 1.0f;  // 所有值相同，避免除零
    }

    // round: 四舍五入降低系统误差
    float zp_float = kQmin - x_min / scale;
    zp_float = std::clamp(std::round(zp_float), kQmin, kQmax);
    auto zero_point = static_cast<uint8_t>(zp_float);

    // 量化
    Tensor y(x->GetShape(), DataType::kUint8);
    uint8_t* y_data = y.Data<uint8_t>();
    for (int64_t i = 0; i < n; ++i) {
        float val = std::round(x_data[i] / scale) + zp_float;
        y_data[i] = static_cast<uint8_t>(std::clamp(val, kQmin, kQmax));
    }

    // scale 标量输出
    Tensor y_scale({}, DataType::kFloat32);
    y_scale.Data<float>()[0] = scale;

    // zero_point 标量输出
    Tensor y_zp({}, DataType::kUint8);
    y_zp.Data<uint8_t>()[0] = zero_point;

    *outputs[0] = std::move(y);
    *outputs[1] = std::move(y_scale);
    *outputs[2] = std::move(y_zp);
    return true;
}

}  // namespace onnx_runner

REGISTER_OP(onnx_runner::DynamicQuantizeLinear);
