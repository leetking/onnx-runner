// CPU NonZero 算子实现。
// 输出非零元素坐标，shape=[rank, count]。
// 两遍扫描：第一遍计数非零元素，第二遍填充坐标。
#include "ops/cpu/nonzero.h"

#include <cstring>

#include "spdlog/spdlog.h"

#include "onnx/graph.h"
#include "ops/op_registry.h"
#include "tensor/tensor.h"

namespace onnx_runner {

namespace {

// 判断指定位置的元素是否非零（按字节比较是否全为 0）
bool IsNonZero(uint8_t const* data, size_t offset, size_t elem_size)
{
    uint8_t const* p = data + offset * elem_size;
    for (size_t i = 0; i < elem_size; ++i) {
        if (p[i] != 0) return true;
    }
    return false;
}

}  // namespace

bool NonZero::Compute(std::vector<Tensor const*> const& inputs,
                      std::vector<Tensor*> const& outputs,
                      Node const& /*node*/)
{
    if (inputs.size() != 1 || outputs.size() != 1) {
        spdlog::error("NonZero: expected 1 input and 1 output");
        return false;
    }

    auto const* x = inputs[0];
    auto const& in_shape = x->GetShape();
    int const rank = x->Rank();
    int64_t const num_elements = x->NumElements();
    size_t const elem_size = DataTypeSize(x->GetDataType());
    uint8_t const* data = x->RawData();

    // 第一遍：计数非零元素
    int64_t count = 0;
    for (int64_t i = 0; i < num_elements; ++i) {
        if (IsNonZero(data, i, elem_size)) ++count;
    }

    // 输出 shape: [rank, count]
    Tensor result(Shape{rank, count}, DataType::kInt64);
    int64_t* out = result.Data<int64_t>();

    // 第二遍：填充坐标
    auto const strides = ComputeStrides(in_shape);
    int64_t col = 0;
    for (int64_t flat = 0; flat < num_elements; ++flat) {
        if (!IsNonZero(data, flat, elem_size)) continue;

        // 展开 flat index 为 N 维坐标
        int64_t rem = flat;
        for (int d = 0; d < rank; ++d) {
            int64_t coord = rem / strides[d];
            rem -= coord * strides[d];
            out[d * count + col] = coord;
        }
        ++col;
    }

    *outputs[0] = std::move(result);
    return true;
}

}  // namespace onnx_runner

REGISTER_OP(onnx_runner::NonZero);
