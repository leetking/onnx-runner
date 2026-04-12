// CPU 算术算子：Add, Sub, Mul, Div, Pow，支持 numpy broadcast。
// 支持 float32, int32, int64, double。两个输入 dtype 须一致。
//
// 计算步骤:
//   1. 校验两个输入 dtype 一致
//   2. 对两个输入 shape 执行 numpy broadcast，得到输出 shape
//   3. 若两个输入 shape 相同，逐元素直接运算（快速路径）
//   4. 否则，遍历输出每个 flat index，展开为多维坐标 coords，
//      将 coords 分别 broadcast 回两个输入的 flat index（size=1 的维度坐标映射为 0），
//      取对应元素做运算
//
// 示例 (Add, 同 shape):
//   A = [1, 2, 3]    shape=[3]
//   B = [10, 20, 30]  shape=[3]
//   output = [11, 22, 33]
//
// 示例 (Add, broadcast):
//   A = [[1, 2], [3, 4]]  shape=[2,2]
//   B = [10, 20]           shape=[2]
//   broadcast 后 B 视为 [[10,20],[10,20]]
//   output = [[11, 22], [13, 24]]  shape=[2,2]
//
// 示例 (Sub, 标量 broadcast):
//   A = [[5, 10], [15, 20]]  shape=[2,2]
//   B = 3                    shape=[]
//   output = [[2, 7], [12, 17]]
//
// 示例 (Pow):
//   A = [2.0, 3.0, 4.0]  shape=[3]
//   B = [3.0, 2.0, 0.5]  shape=[3]
//   output = [8.0, 9.0, 2.0]  (2^3, 3^2, 4^0.5)
#include "ops/cpu/arith.h"

#include <cmath>

#include "spdlog/spdlog.h"

#include "onnx/graph.h"
#include "ops/coord_helpers.h"
#include "ops/op_registry.h"
#include "tensor/tensor.h"

namespace onnx_runner {

namespace {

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

        std::vector<int64_t> coords;
        for (int64_t i = 0; i < num_elements; ++i) {
            FlatToCoords(i, out_shape, coords);
            int64_t a_idx = BroadcastFlatIndex(coords.data(), out_rank, a_shape, a_strides);
            int64_t b_idx = BroadcastFlatIndex(coords.data(), out_rank, b_shape, b_strides);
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
