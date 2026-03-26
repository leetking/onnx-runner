// CPU 算术算子实现：Add, Sub, Mul, Div, Pow。
// 共享 BroadcastBinaryOp 模板，仅运算符不同。支持 float32, int32, int64, double。
#include "ops/cpu/arith.h"

#include <cmath>
#include <functional>

#include "spdlog/spdlog.h"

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

// 类型化的 broadcast 二元运算核心逻辑。
template <typename T, typename Op>
void BroadcastBinaryKernel(Tensor const* a, Tensor const* b, Tensor* result,
                           Shape const& out_shape, int64_t num_elements, Op op)
{
    T const* a_data = a->Data<T>();
    T const* b_data = b->Data<T>();
    T* out_data = result->Data<T>();

    if (a->GetShape() == b->GetShape()) {
        for (int64_t i = 0; i < num_elements; ++i) {
            out_data[i] = op(a_data[i], b_data[i]);
        }
    } else {
        auto const& a_shape = a->GetShape();
        auto const& b_shape = b->GetShape();
        auto a_strides = ComputeStrides(a_shape);
        auto b_strides = ComputeStrides(b_shape);
        int const out_rank = static_cast<int>(out_shape.size());
        int const a_offset = out_rank - static_cast<int>(a_shape.size());
        int const b_offset = out_rank - static_cast<int>(b_shape.size());

        std::vector<int64_t> coords;
        for (int64_t i = 0; i < num_elements; ++i) {
            FlatToCoords(i, out_shape, coords);
            int64_t a_idx = BroadcastFlatIndex(coords, a_shape, a_strides, a_offset);
            int64_t b_idx = BroadcastFlatIndex(coords, b_shape, b_strides, b_offset);
            out_data[i] = op(a_data[a_idx], b_data[b_idx]);
        }
    }
}

// 按 dtype 分发到类型化的 kernel。Op 是一个模板可调用对象，需要支持多种数值类型。
template <typename Op>
bool BroadcastBinaryOp(std::vector<Tensor const*> const& inputs,
                       std::vector<Tensor*> const& outputs,
                       std::string_view op_name,
                       Op op)
{
    if (inputs.size() != 2 || outputs.size() != 1) {
        spdlog::error("{}: expected 2 inputs and 1 output", op_name);
        return false;
    }

    auto const* a = inputs[0];
    auto const* b = inputs[1];

    if (a->GetDataType() != b->GetDataType()) {
        spdlog::error("{}: input dtype mismatch: {} vs {}",
                      op_name, DataTypeName(a->GetDataType()), DataTypeName(b->GetDataType()));
        return false;
    }

    auto out_shape = BroadcastShape(a->GetShape(), b->GetShape());
    if (!out_shape) {
        spdlog::error("{}: incompatible shapes for broadcast", op_name);
        return false;
    }

    DataType const dtype = a->GetDataType();
    int64_t const num_elements = ShapeNumElements(*out_shape);
    Tensor result(*out_shape, dtype);

    switch (dtype) {
        case DataType::kFloat32:
            BroadcastBinaryKernel<float>(a, b, &result, *out_shape, num_elements, op);
            break;
        case DataType::kInt64:
            BroadcastBinaryKernel<int64_t>(a, b, &result, *out_shape, num_elements, op);
            break;
        case DataType::kInt32:
            BroadcastBinaryKernel<int32_t>(a, b, &result, *out_shape, num_elements, op);
            break;
        case DataType::kDouble:
            BroadcastBinaryKernel<double>(a, b, &result, *out_shape, num_elements, op);
            break;
        default:
            spdlog::error("{}: unsupported dtype {}", op_name, DataTypeName(dtype));
            return false;
    }

    *outputs[0] = std::move(result);
    return true;
}

}  // namespace

bool Add::Compute(std::vector<Tensor const*> const& inputs,
                  std::vector<Tensor*> const& outputs,
                  Node const& /*node*/)
{
    return BroadcastBinaryOp(inputs, outputs, "Add",
                             [](auto a, auto b) { return a + b; });
}

bool Sub::Compute(std::vector<Tensor const*> const& inputs,
                  std::vector<Tensor*> const& outputs,
                  Node const& /*node*/)
{
    return BroadcastBinaryOp(inputs, outputs, "Sub",
                             [](auto a, auto b) { return a - b; });
}

bool Mul::Compute(std::vector<Tensor const*> const& inputs,
                  std::vector<Tensor*> const& outputs,
                  Node const& /*node*/)
{
    return BroadcastBinaryOp(inputs, outputs, "Mul",
                             [](auto a, auto b) { return a * b; });
}

bool Div::Compute(std::vector<Tensor const*> const& inputs,
                  std::vector<Tensor*> const& outputs,
                  Node const& /*node*/)
{
    return BroadcastBinaryOp(inputs, outputs, "Div",
                             [](auto a, auto b) { return a / b; });
}

bool Pow::Compute(std::vector<Tensor const*> const& inputs,
                  std::vector<Tensor*> const& outputs,
                  Node const& /*node*/)
{
    return BroadcastBinaryOp(inputs, outputs, "Pow",
                             [](auto a, auto b) { return static_cast<decltype(a)>(std::pow(a, b)); });
}

}  // namespace onnx_runner

REGISTER_OP(onnx_runner::Add);
REGISTER_OP(onnx_runner::Sub);
REGISTER_OP(onnx_runner::Mul);
REGISTER_OP(onnx_runner::Div);
REGISTER_OP(onnx_runner::Pow);
