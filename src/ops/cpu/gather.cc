// CPU Gather 算子实现。
// 沿 axis 按 indices 索引取元素，支持负索引。
// output[i_0, ..., i_{axis-1}, j_0, ..., j_{q-1}, i_{axis+1}, ..., i_{r-1}]
//   = data[i_0, ..., i_{axis-1}, indices[j_0, ..., j_{q-1}], i_{axis+1}, ..., i_{r-1}]
#include "ops/cpu/gather.h"

#include <cstring>

#include "spdlog/spdlog.h"

#include "onnx/graph.h"
#include "ops/op_registry.h"
#include "tensor/tensor.h"

namespace onnx_runner {

bool Gather::Compute(std::vector<Tensor const*> const& inputs,
                     std::vector<Tensor*> const& outputs,
                     Node const& node)
{
    if (inputs.size() != 2 || outputs.size() != 1) {
        spdlog::error("Gather: expected 2 inputs and 1 output");
        return false;
    }

    auto const* data = inputs[0];
    auto const* indices = inputs[1];

    auto const& data_shape = data->GetShape();
    int const data_rank = data->Rank();

    int64_t axis = 0;
    if (node.attributes.contains("axis")) {
        axis = node.attributes.at("axis").i();
    }
    if (axis < 0) axis += data_rank;
    if (axis < 0 || axis >= data_rank) {
        spdlog::error("Gather: invalid axis {}", axis);
        return false;
    }

    int64_t const axis_size = data_shape[axis];

    // 构建输出 shape: data_shape[:axis] + indices_shape + data_shape[axis+1:]
    auto const& idx_shape = indices->GetShape();
    Shape out_shape;
    for (int i = 0; i < axis; ++i) out_shape.push_back(data_shape[i]);
    for (auto d : idx_shape) out_shape.push_back(d);
    for (int i = static_cast<int>(axis) + 1; i < data_rank; ++i) out_shape.push_back(data_shape[i]);

    Tensor result(out_shape, data->GetDataType());

    // 计算 outer/inner strides
    int64_t outer = 1;
    for (int i = 0; i < axis; ++i) outer *= data_shape[i];
    int64_t inner = 1;
    for (int i = static_cast<int>(axis) + 1; i < data_rank; ++i) inner *= data_shape[i];

    int64_t const num_indices = indices->NumElements();
    size_t const elem_size = DataTypeSize(data->GetDataType());
    size_t const inner_bytes = static_cast<size_t>(inner) * elem_size;

    uint8_t const* src = data->RawData();
    uint8_t* dst = result.RawData();

    // 读取 indices（支持 int32 和 int64）
    auto get_index = [&](int64_t i) -> int64_t {
        if (indices->GetDataType() == DataType::kInt64) {
            return indices->Data<int64_t>()[i];
        }
        return indices->Data<int32_t>()[i];
    };

    for (int64_t o = 0; o < outer; ++o) {
        for (int64_t j = 0; j < num_indices; ++j) {
            int64_t idx = get_index(j);
            if (idx < 0) idx += axis_size;

            uint8_t const* s = src + (o * axis_size + idx) * inner_bytes;
            uint8_t* d = dst + (o * num_indices + j) * inner_bytes;
            std::memcpy(d, s, inner_bytes);
        }
    }

    *outputs[0] = std::move(result);
    return true;
}

}  // namespace onnx_runner

REGISTER_OP(onnx_runner::Gather);
