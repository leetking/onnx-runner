// CPU Squeeze / Unsqueeze 算子实现。
// Squeeze: 移除指定维度（size=1 的轴）。
// Unsqueeze: 在指定位置插入 size=1 的轴。
// opset < 13: axes 从属性读取；opset >= 13: axes 从第二个输入读取。
#include "ops/cpu/squeeze.h"

#include <algorithm>

#include "spdlog/spdlog.h"

#include "onnx/graph.h"
#include "ops/op_registry.h"
#include "tensor/tensor.h"

namespace onnx_runner {

bool Squeeze::Compute(std::vector<Tensor const*> const& inputs,
                      std::vector<Tensor*> const& outputs,
                      Node const& node)
{
    if (inputs.empty() || inputs.size() > 2 || outputs.size() != 1) {
        spdlog::error("Squeeze: expected 1-2 inputs and 1 output");
        return false;
    }

    auto const* data = inputs[0];
    auto const& in_shape = data->GetShape();
    int const rank = data->Rank();

    std::vector<int64_t> axes;

    if (inputs.size() == 2) {
        // opset >= 13: axes 从第二个输入张量读取
        auto const* axes_tensor = inputs[1];
        if (axes_tensor->GetDataType() != DataType::kInt64) {
            spdlog::error("Squeeze: axes tensor must be int64");
            return false;
        }
        int64_t const* axes_data = axes_tensor->Data<int64_t>();
        int64_t const n = axes_tensor->NumElements();
        for (int64_t i = 0; i < n; ++i) {
            int64_t a = axes_data[i];
            if (a < 0) a += rank;
            axes.push_back(a);
        }
    } else if (node.attributes.contains("axes")) {
        // opset < 13: axes 从属性读取
        auto const& attr = node.attributes.at("axes").ints();
        for (auto a : attr) {
            if (a < 0) a += rank;
            axes.push_back(a);
        }
    }

    // 构建新 shape
    Shape new_shape;
    if (axes.empty()) {
        // 无指定 axes 时，移除所有 size=1 的维度
        for (int i = 0; i < rank; ++i) {
            if (in_shape[i] != 1) {
                new_shape.push_back(in_shape[i]);
            }
        }
    } else {
        std::sort(axes.begin(), axes.end());
        for (int i = 0; i < rank; ++i) {
            if (std::find(axes.begin(), axes.end(), i) != axes.end()) {
                if (in_shape[i] != 1) {
                    spdlog::error("Squeeze: axis {} has size {} != 1", i, in_shape[i]);
                    return false;
                }
            } else {
                new_shape.push_back(in_shape[i]);
            }
        }
    }

    Tensor result = data->Clone();
    if (!result.Reshape(std::move(new_shape))) {
        spdlog::error("Squeeze: reshape failed");
        return false;
    }
    *outputs[0] = std::move(result);
    return true;
}

}  // namespace onnx_runner

REGISTER_OP(onnx_runner::Squeeze);

namespace onnx_runner {

bool Unsqueeze::Compute(std::vector<Tensor const*> const& inputs,
                        std::vector<Tensor*> const& outputs,
                        Node const& node)
{
    if (inputs.empty() || inputs.size() > 2 || outputs.size() != 1) {
        spdlog::error("Unsqueeze: expected 1-2 inputs and 1 output");
        return false;
    }

    auto const* data = inputs[0];
    auto const& in_shape = data->GetShape();
    int const rank = data->Rank();

    std::vector<int64_t> axes;

    if (inputs.size() == 2) {
        // opset >= 13: axes 从第二个输入张量读取
        auto const* axes_tensor = inputs[1];
        if (axes_tensor->GetDataType() != DataType::kInt64) {
            spdlog::error("Unsqueeze: axes tensor must be int64");
            return false;
        }
        int64_t const* axes_data = axes_tensor->Data<int64_t>();
        int64_t const n = axes_tensor->NumElements();
        for (int64_t i = 0; i < n; ++i) {
            axes.push_back(axes_data[i]);
        }
    } else if (node.attributes.contains("axes")) {
        // opset < 13: axes 从属性读取
        auto const& attr = node.attributes.at("axes").ints();
        axes.assign(attr.begin(), attr.end());
    } else {
        spdlog::error("Unsqueeze: axes not specified");
        return false;
    }

    int const out_rank = rank + static_cast<int>(axes.size());

    // 规范化负索引（基于输出 rank）
    for (auto& a : axes) {
        if (a < 0) a += out_rank;
    }
    std::sort(axes.begin(), axes.end());

    // 构建输出 shape：在指定位置插入 1
    Shape new_shape;
    new_shape.reserve(out_rank);
    int src = 0;
    int ax_idx = 0;
    for (int i = 0; i < out_rank; ++i) {
        if (ax_idx < static_cast<int>(axes.size()) && axes[ax_idx] == i) {
            new_shape.push_back(1);
            ++ax_idx;
        } else {
            if (src >= rank) {
                spdlog::error("Unsqueeze: too many dimensions");
                return false;
            }
            new_shape.push_back(in_shape[src]);
            ++src;
        }
    }

    Tensor result = data->Clone();
    if (!result.Reshape(std::move(new_shape))) {
        spdlog::error("Unsqueeze: reshape failed");
        return false;
    }
    *outputs[0] = std::move(result);
    return true;
}

}  // namespace onnx_runner

REGISTER_OP(onnx_runner::Unsqueeze);
