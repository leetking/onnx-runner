// CPU Where 算子实现。
#include "ops/cpu/where.h"

#include <cstring>

#include "spdlog/spdlog.h"

#include "onnx/graph.h"
#include "ops/op_registry.h"
#include "tensor/tensor.h"

namespace onnx_runner {

namespace {

// 将 broadcast 后的多维坐标映射到原始张量的 flat index。
// rank_offset = out_rank - tensor_rank，用于对齐低维张量到高维输出的右侧。
int64_t BroadcastIndex(int64_t const* coords, int out_rank,
                       Shape const& shape, std::vector<int64_t> const& strides)
{
    int const tensor_rank = static_cast<int>(shape.size());
    int const offset = out_rank - tensor_rank;
    int64_t idx = 0;
    for (int i = 0; i < tensor_rank; ++i) {
        int64_t c = coords[i + offset];
        if (shape[i] == 1) c = 0;  // broadcast 维度
        idx += c * strides[i];
    }
    return idx;
}

}  // namespace

bool Where::Compute(std::vector<Tensor const*> const& inputs,
                    std::vector<Tensor*> const& outputs,
                    Node const& /*node*/)
{
    if (inputs.size() != 3 || outputs.size() != 1) {
        spdlog::error("Where: expected 3 inputs (condition, x, y) and 1 output");
        return false;
    }

    auto const* cond = inputs[0];
    auto const* x = inputs[1];
    auto const* y = inputs[2];

    if (x->GetDataType() != y->GetDataType()) {
        spdlog::error("Where: x and y must have the same dtype, got {} vs {}",
                      DataTypeName(x->GetDataType()), DataTypeName(y->GetDataType()));
        return false;
    }

    // 三路 broadcast: 先 broadcast(cond, x)，再与 y broadcast
    auto shape_cx = BroadcastShape(cond->GetShape(), x->GetShape());
    if (!shape_cx) {
        spdlog::error("Where: condition and x shapes not broadcastable");
        return false;
    }
    auto out_shape = BroadcastShape(*shape_cx, y->GetShape());
    if (!out_shape) {
        spdlog::error("Where: (condition, x) and y shapes not broadcastable");
        return false;
    }

    int const out_rank = static_cast<int>(out_shape->size());
    int64_t const num_elements = ShapeNumElements(*out_shape);

    auto const cond_strides = ComputeStrides(cond->GetShape());
    auto const x_strides = ComputeStrides(x->GetShape());
    auto const y_strides = ComputeStrides(y->GetShape());
    auto const out_strides = ComputeStrides(*out_shape);

    size_t const elem_size = DataTypeSize(x->GetDataType());
    size_t const cond_elem_size = DataTypeSize(cond->GetDataType());

    Tensor result(*out_shape, x->GetDataType());

    uint8_t const* cond_data = cond->RawData();
    uint8_t const* x_data = x->RawData();
    uint8_t const* y_data = y->RawData();
    uint8_t* out_data = result.RawData();

    std::vector<int64_t> coords(out_rank);

    for (int64_t flat = 0; flat < num_elements; ++flat) {
        // 展开 flat 到多维坐标
        int64_t rem = flat;
        for (int d = 0; d < out_rank; ++d) {
            coords[d] = rem / out_strides[d];
            rem -= coords[d] * out_strides[d];
        }

        int64_t cond_idx = BroadcastIndex(coords.data(), out_rank,
                                           cond->GetShape(), cond_strides);
        // 判断 condition 元素是否非零（逐字节检查）
        bool is_true = false;
        uint8_t const* cond_elem = cond_data + cond_idx * cond_elem_size;
        for (size_t b = 0; b < cond_elem_size; ++b) {
            if (cond_elem[b] != 0) {
                is_true = true;
                break;
            }
        }

        if (is_true) {
            int64_t x_idx = BroadcastIndex(coords.data(), out_rank,
                                            x->GetShape(), x_strides);
            std::memcpy(out_data + flat * elem_size, x_data + x_idx * elem_size, elem_size);
        } else {
            int64_t y_idx = BroadcastIndex(coords.data(), out_rank,
                                            y->GetShape(), y_strides);
            std::memcpy(out_data + flat * elem_size, y_data + y_idx * elem_size, elem_size);
        }
    }

    *outputs[0] = std::move(result);
    return true;
}

}  // namespace onnx_runner

REGISTER_OP(onnx_runner::Where);
