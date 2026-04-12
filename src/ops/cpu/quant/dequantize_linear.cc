// CPU DequantizeLinear 算子实现。
//
// 将量化整数张量反量化为 float32。
// 公式: y = (x - zero_point) * scale
//
// 输入:
//   x           (T1)            待反量化的整数张量，T1 = uint8 | int8 | int32
//   x_scale     (float)         缩放因子，标量或 per-axis 向量
//   x_zero_point(T1, 可选)      零点偏移，标量或 per-axis 向量，缺省为 0
//
// 输出:
//   y           (float32)       反量化后的浮点张量，shape 与 x 相同
//
// 属性:
//   axis (int, 默认 1)          per-axis 量化时，scale/zero_point 向量对应的维度
//
// 计算步骤:
//   1. 若 scale 是标量 → per-tensor: 对所有元素用同一组 (scale, zp)
//   2. 若 scale 是向量 → per-axis: 根据元素在 axis 维度上的坐标选取对应 (scale[c], zp[c])
//   3. 逐元素: y[i] = (float(x[i]) - float(zp)) * scale
//
// 示例 (per-tensor, uint8):
//   x = [0, 3, 128, 255]   x_scale = 0.1   x_zero_point = 128
//   y = [(0-128)*0.1, (3-128)*0.1, (128-128)*0.1, (255-128)*0.1]
//     = [-12.8, -12.5, 0.0, 12.7]
//
// 示例 (per-axis, axis=1, shape=[2,3]):
//   x = [[0, 1, 2],        x_scale = [0.5, 1.0, 2.0]   x_zero_point = [0, 0, 0]
//        [3, 4, 5]]
//   y = [[0*0.5, 1*1.0, 2*2.0],    = [[0.0, 1.0, 4.0],
//        [3*0.5, 4*1.0, 5*2.0]]       [1.5, 4.0, 10.0]]
#include "ops/cpu/quant/dequantize_linear.h"

#include <cstdint>

#include "spdlog/spdlog.h"

#include "onnx/graph.h"
#include "ops/op_registry.h"
#include "tensor/tensor.h"

namespace onnx_runner {

namespace {

template <typename T>
bool DequantizeImpl(Tensor const* x, Tensor const* scale, Tensor const* zero_point,
                    int axis, Tensor* output)
{
    T const* x_data = x->Data<T>();
    float const* scale_data = scale->Data<float>();
    int64_t const n = x->NumElements();
    bool const per_tensor = (scale->NumElements() == 1);

    Tensor result(x->GetShape(), DataType::kFloat32);
    float* out = result.Data<float>();

    if (per_tensor) {
        float s = scale_data[0];
        T zp = zero_point ? zero_point->Data<T>()[0] : static_cast<T>(0);
        #pragma omp simd
        for (int64_t i = 0; i < n; ++i) {
            out[i] = (static_cast<float>(x_data[i]) - static_cast<float>(zp)) * s;
        }
    } else {
        // per-axis
        T const* zp_data = zero_point ? zero_point->Data<T>() : nullptr;
        auto const& shape = x->GetShape();
        auto strides = ComputeStrides(shape);
        int64_t stride = strides[axis];
        int64_t size = shape[axis];
        #pragma omp simd
        for (int64_t i = 0; i < n; ++i) {
            int64_t c = (i / stride) % size;
            float s = scale_data[c];
            float zp = zp_data ? static_cast<float>(zp_data[c]) : 0.0f;
            out[i] = (static_cast<float>(x_data[i]) - zp) * s;
        }
    }

    *output = std::move(result);
    return true;
}

}  // namespace

bool DequantizeLinear::Compute(std::vector<Tensor const*> const& inputs,
                               std::vector<Tensor*> const& outputs,
                               Node const& node)
{
    if (inputs.size() < 2 || outputs.size() != 1) {
        spdlog::error("DequantizeLinear: expected 2-3 inputs and 1 output");
        return false;
    }

    auto const* x = inputs[0];
    auto const* scale = inputs[1];
    auto const* zero_point = (inputs.size() >= 3) ? inputs[2] : nullptr;

    // axis 属性，默认 1
    int axis = 1;
    if (auto it = node.attributes.find("axis"); it != node.attributes.end()) {
        axis = static_cast<int>(it->second.i());
    }
    if (axis < 0) {
        axis += x->Rank();
    }

    auto dtype = x->GetDataType();
    if (dtype == DataType::kUint8) {
        return DequantizeImpl<uint8_t>(x, scale, zero_point, axis, outputs[0]);
    }
    if (dtype == DataType::kInt8) {
        return DequantizeImpl<int8_t>(x, scale, zero_point, axis, outputs[0]);
    }
    if (dtype == DataType::kInt32) {
        return DequantizeImpl<int32_t>(x, scale, zero_point, axis, outputs[0]);
    }

    spdlog::error("DequantizeLinear: unsupported input dtype {}", DataTypeName(dtype));
    return false;
}

}  // namespace onnx_runner

REGISTER_OP(onnx_runner::DequantizeLinear);
