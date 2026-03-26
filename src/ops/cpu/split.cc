// CPU Split 算子实现。
// Concat 的逆操作，沿 axis 拆分张量为多个输出。
// opset < 13: split 从属性读取；opset >= 13: split 从可选第二个输入读取。
#include "ops/cpu/split.h"

#include <cstring>

#include "spdlog/spdlog.h"

#include "onnx/graph.h"
#include "ops/op_registry.h"
#include "tensor/tensor.h"

namespace onnx_runner {

bool Split::Compute(std::vector<Tensor const*> const& inputs,
                    std::vector<Tensor*> const& outputs,
                    Node const& node)
{
    if (inputs.empty() || inputs.size() > 2 || outputs.empty()) {
        spdlog::error("Split: expected 1-2 inputs and at least 1 output");
        return false;
    }

    auto const* data = inputs[0];
    auto const& data_shape = data->GetShape();
    int const rank = data->Rank();

    int64_t axis = 0;
    if (node.attributes.contains("axis")) {
        axis = node.attributes.at("axis").i();
    }
    if (axis < 0) axis += rank;
    if (axis < 0 || axis >= rank) {
        spdlog::error("Split: invalid axis {}", axis);
        return false;
    }

    int64_t const axis_size = data_shape[axis];
    int const num_outputs = static_cast<int>(outputs.size());

    // 获取 split sizes
    std::vector<int64_t> splits;
    if (inputs.size() == 2 && inputs[1] != nullptr && !inputs[1]->Empty()) {
        // opset >= 13: split 从第二个输入读取
        auto const* split_tensor = inputs[1];
        int64_t const n = split_tensor->NumElements();
        for (int64_t i = 0; i < n; ++i) {
            if (split_tensor->GetDataType() == DataType::kInt64) {
                splits.push_back(split_tensor->Data<int64_t>()[i]);
            } else {
                splits.push_back(split_tensor->Data<int32_t>()[i]);
            }
        }
    } else if (node.attributes.contains("split")) {
        // opset < 13: split 从属性读取
        auto const& attr = node.attributes.at("split").ints();
        splits.assign(attr.begin(), attr.end());
    } else {
        // 均匀分割
        int64_t const chunk = axis_size / num_outputs;
        int64_t const remainder = axis_size % num_outputs;
        for (int i = 0; i < num_outputs; ++i) {
            splits.push_back(chunk + (i < remainder ? 1 : 0));
        }
    }

    if (static_cast<int>(splits.size()) != num_outputs) {
        spdlog::error("Split: split count {} != output count {}", splits.size(), num_outputs);
        return false;
    }

    // 计算 outer 和 inner
    int64_t outer = 1;
    for (int i = 0; i < axis; ++i) outer *= data_shape[i];
    int64_t inner = 1;
    for (int i = static_cast<int>(axis) + 1; i < rank; ++i) inner *= data_shape[i];

    size_t const elem_size = DataTypeSize(data->GetDataType());
    uint8_t const* src = data->RawData();

    int64_t axis_offset = 0;
    for (int out_idx = 0; out_idx < num_outputs; ++out_idx) {
        Shape out_shape = data_shape;
        out_shape[axis] = splits[out_idx];

        Tensor result(out_shape, data->GetDataType());
        uint8_t* dst = result.RawData();

        size_t const chunk_bytes = static_cast<size_t>(splits[out_idx] * inner) * elem_size;
        size_t const src_stride = static_cast<size_t>(axis_size * inner) * elem_size;

        for (int64_t o = 0; o < outer; ++o) {
            uint8_t const* s = src + o * src_stride + static_cast<size_t>(axis_offset * inner) * elem_size;
            uint8_t* d = dst + o * chunk_bytes;
            std::memcpy(d, s, chunk_bytes);
        }

        *outputs[out_idx] = std::move(result);
        axis_offset += splits[out_idx];
    }

    return true;
}

}  // namespace onnx_runner

REGISTER_OP(onnx_runner::Split);
