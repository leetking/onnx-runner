// CPU Expand 算子实现。
// 将输入张量 broadcast 到指定 shape。等价于 numpy.broadcast_to。
//
// 输入:
//   input: 待扩展的张量
//   shape: int64 一维张量，目标 shape
//
// 输出:
//   output: broadcast 后的张量（数据拷贝）
#include "ops/cpu/expand.h"

#include <cstring>

#include "spdlog/spdlog.h"

#include "onnx/graph.h"
#include "ops/coord_helpers.h"
#include "ops/op_registry.h"
#include "tensor/tensor.h"

namespace onnx_runner {

bool Expand::Compute(std::vector<Tensor const*> const& inputs,
                     std::vector<Tensor*> const& outputs,
                     Node const& /*node*/)
{
    if (inputs.size() != 2 || outputs.size() != 1) {
        spdlog::error("Expand: expected 2 inputs and 1 output");
        return false;
    }

    auto const* input = inputs[0];
    auto const* shape_tensor = inputs[1];

    if (shape_tensor->GetDataType() != DataType::kInt64) {
        spdlog::error("Expand: shape input must be int64");
        return false;
    }

    // 读取目标 shape
    int64_t const* shape_data = shape_tensor->Data<int64_t>();
    int64_t shape_len = shape_tensor->NumElements();
    Shape target_shape(shape_data, shape_data + shape_len);

    // numpy broadcast 规则：input shape 和 target shape 做 broadcast
    auto out_shape = BroadcastShape(input->GetShape(), target_shape);
    if (!out_shape) {
        spdlog::error("Expand: incompatible shapes for broadcast");
        return false;
    }

    int64_t const n = ShapeNumElements(*out_shape);
    Tensor result(*out_shape, input->GetDataType());

    // 快速路径：shape 完全相同
    if (input->GetShape() == *out_shape) {
        std::memcpy(result.RawData(), input->RawData(), input->NumBytes());
        *outputs[0] = std::move(result);
        return true;
    }

    size_t const elem_size = DataTypeSize(input->GetDataType());
    auto const& in_shape = input->GetShape();
    auto in_strides = ComputeStrides(in_shape);
    int const out_rank = static_cast<int>(out_shape->size());

    std::vector<int64_t> coords;
    for (int64_t i = 0; i < n; ++i) {
        FlatToCoords(i, *out_shape, coords);
        int64_t src_idx = BroadcastFlatIndex(coords.data(), out_rank, in_shape, in_strides);
        std::memcpy(result.RawData() + i * elem_size,
                    input->RawData() + src_idx * elem_size,
                    elem_size);
    }

    *outputs[0] = std::move(result);
    return true;
}

}  // namespace onnx_runner

REGISTER_OP(onnx_runner::Expand);
