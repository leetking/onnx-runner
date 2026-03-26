// CPU ReduceMean 算子实现。
// 沿 axes 求均值，支持 keepdims。
// opset < 18: axes 从属性读取；opset >= 18: axes 从可选第二个输入读取。
#include "ops/cpu/reduce_mean.h"

#include <algorithm>
#include <numeric>

#include "spdlog/spdlog.h"

#include "onnx/graph.h"
#include "ops/op_registry.h"
#include "tensor/tensor.h"

namespace onnx_runner {

bool ReduceMean::Compute(std::vector<Tensor const*> const& inputs,
                         std::vector<Tensor*> const& outputs,
                         Node const& node)
{
    if (inputs.empty() || inputs.size() > 2 || outputs.size() != 1) {
        spdlog::error("ReduceMean: expected 1-2 inputs and 1 output");
        return false;
    }

    auto const* data = inputs[0];
    if (data->GetDataType() != DataType::kFloat32) {
        spdlog::error("ReduceMean: only float32 supported");
        return false;
    }

    auto const& in_shape = data->GetShape();
    int const rank = data->Rank();

    // keepdims 属性，默认 1
    int64_t keepdims = 1;
    if (node.attributes.contains("keepdims")) {
        keepdims = node.attributes.at("keepdims").i();
    }

    // 获取 axes
    std::vector<int64_t> axes;
    if (inputs.size() == 2 && inputs[1] != nullptr && !inputs[1]->Empty()) {
        // opset >= 18: axes 从第二个输入读取
        auto const* axes_tensor = inputs[1];
        int64_t const n = axes_tensor->NumElements();
        for (int64_t i = 0; i < n; ++i) {
            int64_t a = axes_tensor->Data<int64_t>()[i];
            if (a < 0) a += rank;
            axes.push_back(a);
        }
    } else if (node.attributes.contains("axes")) {
        // opset < 18: axes 从属性读取
        auto const& attr = node.attributes.at("axes").ints();
        for (auto a : attr) {
            if (a < 0) a += rank;
            axes.push_back(a);
        }
    } else {
        // 未指定 axes 时，规约所有维度
        for (int i = 0; i < rank; ++i) axes.push_back(i);
    }

    std::sort(axes.begin(), axes.end());

    // 标记哪些维度被规约
    std::vector<bool> reduce_dim(rank, false);
    for (auto a : axes) reduce_dim[a] = true;

    // 计算输出 shape
    Shape out_shape;
    for (int i = 0; i < rank; ++i) {
        if (reduce_dim[i]) {
            if (keepdims) out_shape.push_back(1);
        } else {
            out_shape.push_back(in_shape[i]);
        }
    }
    if (out_shape.empty()) out_shape.push_back(1);  // 标量

    // 计算被规约的元素数
    int64_t reduce_count = 1;
    for (auto a : axes) reduce_count *= in_shape[a];

    Tensor result(out_shape, DataType::kFloat32);
    int64_t const out_elements = result.NumElements();
    float* out = result.Data<float>();
    float const* in = data->Data<float>();

    // 初始化为 0
    for (int64_t i = 0; i < out_elements; ++i) out[i] = 0.0f;

    // 遍历输入所有元素，累加到对应输出位置
    auto const in_strides = ComputeStrides(in_shape);
    auto const out_strides_full = [&]() {
        // 构建与输入 rank 相同的输出 strides 映射
        // 对于被规约的维度，stride 为 0（都映射到同一输出位置）
        Shape effective_out_shape;
        for (int i = 0; i < rank; ++i) {
            effective_out_shape.push_back(reduce_dim[i] ? 1 : in_shape[i]);
        }
        return ComputeStrides(effective_out_shape);
    }();

    int64_t const in_elements = data->NumElements();
    for (int64_t flat = 0; flat < in_elements; ++flat) {
        // 将输入 flat index 展开成坐标，然后映射到输出 flat index
        int64_t out_flat = 0;
        int64_t rem = flat;
        for (int d = 0; d < rank; ++d) {
            int64_t coord = rem / in_strides[d];
            rem -= coord * in_strides[d];
            if (!reduce_dim[d]) {
                out_flat += coord * out_strides_full[d];
            }
        }
        out[out_flat] += in[flat];
    }

    // 除以规约元素数
    float const inv = 1.0f / static_cast<float>(reduce_count);
    for (int64_t i = 0; i < out_elements; ++i) out[i] *= inv;

    *outputs[0] = std::move(result);
    return true;
}

}  // namespace onnx_runner

REGISTER_OP(onnx_runner::ReduceMean);
