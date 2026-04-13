// CPU Squeeze / Unsqueeze 算子实现。
//
// Squeeze: 移除指定 axes 处 size=1 的维度。
// Unsqueeze: 在指定 axes 位置插入 size=1 的维度。
// opset < 13: axes 从属性读取；opset >= 13: axes 从第二个输入读取。
// 两者均为零拷贝操作（clone + reshape），不移动数据。
//
// === Squeeze ===
//
// 计算步骤:
//   1. 获取 axes（从输入或属性），规范化负索引
//   2. 若 axes 为空，移除所有 size=1 的维度
//   3. 否则校验指定 axes 处维度确为 1，构建去除这些维度后的新 shape
//   4. clone 数据 + reshape
//
// Squeeze 示例 (指定 axes):
//   输入  shape=[1, 3, 1, 4], axes=[0, 2]
//   dim 0 size=1 ✓, dim 2 size=1 ✓
//   输出  shape=[3, 4]
//
// Squeeze 示例 (axes 缺省):
//   输入  shape=[1, 3, 1, 1]
//   移除所有 size=1 的维度
//   输出  shape=[3]
//
// === Unsqueeze ===
//
// 计算步骤:
//   1. 获取 axes（从输入或属性），计算输出 rank = 原 rank + len(axes)
//   2. 规范化负索引（基于输出 rank），排序
//   3. 从 dim 0 到 out_rank-1 构建输出 shape：
//      * 若当前位置在 axes 中 → 插入 1，否则 → 从输入 shape 取下一个维度
//      * axes中的索引放置1，原来的shape元素顺序摆放
//   4. clone 数据 + reshape
//
// Unsqueeze 示例:
//   输入  shape=[3, 4], axes=[0, 2]
//   out_rank = 2+2 = 4
//   dim 0 → axes 命中 → 1
//   dim 1 → 源 dim 0 → 3
//   dim 2 → axes 命中 → 1
//   dim 3 → 源 dim 1 → 4
//   输出  shape=[1, 3, 1, 4]
//
// Unsqueeze 示例 (负索引):
//   输入  shape=[2, 3], axes=[-1]
//   out_rank = 3, axes[-1] → 2
//   输出  shape=[2, 3, 1]
#include "ops/cpu/squeeze.h"

#include <algorithm>

#include "spdlog/spdlog.h"

#include "onnx/graph.h"
#include "ops/op_helpers.h"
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

    auto axes = ReadAxes(inputs, 1, node, "axes", rank);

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
