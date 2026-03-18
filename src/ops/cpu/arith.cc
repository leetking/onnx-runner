// CPU 算术算子实现：Add, Sub, Mul, Div。
// 共享 BroadcastBinaryOp 模板，仅运算符不同。
#include "ops/cpu/arith.h"

#include <functional>

#include "fmt/core.h"

#include "onnx/graph.h"
#include "ops/op_registry.h"
#include "tensor/tensor.h"

namespace onnx_runner {

namespace {

void FlatToCoords(int64_t flat, Shape const& shape, std::vector<int64_t>& coords)
{
    auto const rank = static_cast<int>(shape.size());
    coords.resize(rank);
    for (int i = rank - 1; i >= 0; --i) {
        coords[i] = flat % shape[i];
        flat /= shape[i];
    }
}

int64_t BroadcastFlatIndex(std::vector<int64_t> const& coords,
                           Shape const& shape,
                           std::vector<int64_t> const& strides,
                           int rank_offset)
{
    int64_t idx = 0;
    for (int i = 0; i < static_cast<int>(shape.size()); ++i) {
        int64_t c = coords[i + rank_offset];
        if (shape[i] == 1) c = 0;
        idx += c * strides[i];
    }
    return idx;
}

// 通用 broadcast 二元运算。Op 为 (float, float) -> float 的可调用对象。
template <typename Op>
bool BroadcastBinaryOp(std::vector<Tensor const*> const& inputs,
                       std::vector<Tensor*> const& outputs,
                       std::string_view op_name,
                       Op op)
{
    if (inputs.size() != 2 || outputs.size() != 1) {
        fmt::print(stderr, "{}: expected 2 inputs and 1 output\n", op_name);
        return false;
    }

    auto const* a = inputs[0];
    auto const* b = inputs[1];

    if (a->GetDataType() != DataType::kFloat32 || b->GetDataType() != DataType::kFloat32) {
        fmt::print(stderr, "{}: only float32 supported\n", op_name);
        return false;
    }

    auto out_shape = BroadcastShape(a->GetShape(), b->GetShape());
    if (!out_shape) {
        fmt::print(stderr, "{}: incompatible shapes for broadcast\n", op_name);
        return false;
    }

    int64_t const num_elements = ShapeNumElements(*out_shape);
    Tensor result(*out_shape, DataType::kFloat32);

    float const* a_data = a->Data<float>();
    float const* b_data = b->Data<float>();
    float* out_data = result.Data<float>();

    if (a->GetShape() == b->GetShape()) {
        for (int64_t i = 0; i < num_elements; ++i) {
            out_data[i] = op(a_data[i], b_data[i]);
        }
    } else {
        auto const& a_shape = a->GetShape();
        auto const& b_shape = b->GetShape();
        auto a_strides = ComputeStrides(a_shape);
        auto b_strides = ComputeStrides(b_shape);
        int const out_rank = static_cast<int>(out_shape->size());
        int const a_offset = out_rank - static_cast<int>(a_shape.size());
        int const b_offset = out_rank - static_cast<int>(b_shape.size());

        std::vector<int64_t> coords;
        for (int64_t i = 0; i < num_elements; ++i) {
            FlatToCoords(i, *out_shape, coords);
            int64_t a_idx = BroadcastFlatIndex(coords, a_shape, a_strides, a_offset);
            int64_t b_idx = BroadcastFlatIndex(coords, b_shape, b_strides, b_offset);
            out_data[i] = op(a_data[a_idx], b_data[b_idx]);
        }
    }

    *outputs[0] = std::move(result);
    return true;
}

}  // namespace

bool Add::Compute(std::vector<Tensor const*> const& inputs,
                    std::vector<Tensor*> const& outputs,
                    Node const& /*node*/)
{
    return BroadcastBinaryOp(inputs, outputs, "Add", std::plus<float>());
}

bool Sub::Compute(std::vector<Tensor const*> const& inputs,
                    std::vector<Tensor*> const& outputs,
                    Node const& /*node*/)
{
    return BroadcastBinaryOp(inputs, outputs, "Sub", std::minus<float>());
}

bool Mul::Compute(std::vector<Tensor const*> const& inputs,
                    std::vector<Tensor*> const& outputs,
                    Node const& /*node*/)
{
    return BroadcastBinaryOp(inputs, outputs, "Mul", std::multiplies<float>());
}

bool Div::Compute(std::vector<Tensor const*> const& inputs,
                    std::vector<Tensor*> const& outputs,
                    Node const& /*node*/)
{
    return BroadcastBinaryOp(inputs, outputs, "Div", std::divides<float>());
}

}  // namespace onnx_runner

REGISTER_OP(onnx_runner::Add);
REGISTER_OP(onnx_runner::Sub);
REGISTER_OP(onnx_runner::Mul);
REGISTER_OP(onnx_runner::Div);
