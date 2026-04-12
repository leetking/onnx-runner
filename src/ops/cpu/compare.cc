// CPU 比较算子实现：Equal, Less, Greater, LessOrEqual, GreaterOrEqual。
// 共享 BroadcastCompareOp 模板，仅比较操作不同。输出固定为 bool。
#include "ops/cpu/compare.h"

#include "spdlog/spdlog.h"

#include "onnx/graph.h"
#include "ops/coord_helpers.h"
#include "ops/op_registry.h"
#include "tensor/tensor.h"

namespace onnx_runner {

namespace {

// 类型化的 broadcast 比较核心逻辑。
template <typename T, typename Cmp>
void BroadcastCompareKernel(Tensor const* a, Tensor const* b, Tensor* result,
                            Shape const& out_shape, int64_t num_elements, Cmp cmp)
{
    T const* a_data = a->Data<T>();
    T const* b_data = b->Data<T>();
    auto* out_data = result->Data<uint8_t>();

    if (a->GetShape() == b->GetShape()) {
        for (int64_t i = 0; i < num_elements; ++i) {
            out_data[i] = cmp(a_data[i], b_data[i]) ? 1 : 0;
        }
    } else {
        auto a_strides = ComputeStrides(a->GetShape());
        auto b_strides = ComputeStrides(b->GetShape());
        int const out_rank = static_cast<int>(out_shape.size());
        std::vector<int64_t> coords;
        for (int64_t i = 0; i < num_elements; ++i) {
            FlatToCoords(i, out_shape, coords);
            int64_t ai = BroadcastFlatIndex(coords.data(), out_rank, a->GetShape(), a_strides);
            int64_t bi = BroadcastFlatIndex(coords.data(), out_rank, b->GetShape(), b_strides);
            out_data[i] = cmp(a_data[ai], b_data[bi]) ? 1 : 0;
        }
    }
}

// 按 dtype 分发到类型化 kernel。
template <typename Cmp>
bool BroadcastCompareOp(std::vector<Tensor const*> const& inputs,
                        std::vector<Tensor*> const& outputs,
                        std::string_view op_name,
                        Cmp cmp)
{
    if (inputs.size() != 2 || outputs.size() != 1) {
        spdlog::error("{}: expected 2 inputs and 1 output", op_name);
        return false;
    }

    auto const* a = inputs[0];
    auto const* b = inputs[1];

    if (a->GetDataType() != b->GetDataType()) {
        spdlog::error("{}: dtype mismatch: {} vs {}",
                      op_name, DataTypeName(a->GetDataType()), DataTypeName(b->GetDataType()));
        return false;
    }

    auto out_shape = BroadcastShape(a->GetShape(), b->GetShape());
    if (!out_shape) {
        spdlog::error("{}: incompatible shapes for broadcast", op_name);
        return false;
    }

    int64_t const n = ShapeNumElements(*out_shape);
    Tensor result(*out_shape, DataType::kBool);

    switch (a->GetDataType()) {
    case DataType::kFloat32: BroadcastCompareKernel<float>(a, b, &result, *out_shape, n, cmp); break;
    case DataType::kDouble:  BroadcastCompareKernel<double>(a, b, &result, *out_shape, n, cmp); break;
    case DataType::kInt64:   BroadcastCompareKernel<int64_t>(a, b, &result, *out_shape, n, cmp); break;
    case DataType::kInt32:   BroadcastCompareKernel<int32_t>(a, b, &result, *out_shape, n, cmp); break;
    case DataType::kInt8:    BroadcastCompareKernel<int8_t>(a, b, &result, *out_shape, n, cmp); break;
    case DataType::kUint8:   BroadcastCompareKernel<uint8_t>(a, b, &result, *out_shape, n, cmp); break;
    case DataType::kBool:    BroadcastCompareKernel<uint8_t>(a, b, &result, *out_shape, n, cmp); break;
    default:
        spdlog::error("{}: unsupported dtype {}", op_name, DataTypeName(a->GetDataType()));
        return false;
    }

    *outputs[0] = std::move(result);
    return true;
}

}  // namespace

bool Equal::Compute(std::vector<Tensor const*> const& inputs,
                    std::vector<Tensor*> const& outputs,
                    Node const& /*node*/)
{
    return BroadcastCompareOp(inputs, outputs, "Equal",
                              [](auto a, auto b) { return a == b; });
}

bool Less::Compute(std::vector<Tensor const*> const& inputs,
                   std::vector<Tensor*> const& outputs,
                   Node const& /*node*/)
{
    return BroadcastCompareOp(inputs, outputs, "Less",
                              [](auto a, auto b) { return a < b; });
}

bool Greater::Compute(std::vector<Tensor const*> const& inputs,
                      std::vector<Tensor*> const& outputs,
                      Node const& /*node*/)
{
    return BroadcastCompareOp(inputs, outputs, "Greater",
                              [](auto a, auto b) { return a > b; });
}

bool LessOrEqual::Compute(std::vector<Tensor const*> const& inputs,
                          std::vector<Tensor*> const& outputs,
                          Node const& /*node*/)
{
    return BroadcastCompareOp(inputs, outputs, "LessOrEqual",
                              [](auto a, auto b) { return a <= b; });
}

bool GreaterOrEqual::Compute(std::vector<Tensor const*> const& inputs,
                             std::vector<Tensor*> const& outputs,
                             Node const& /*node*/)
{
    return BroadcastCompareOp(inputs, outputs, "GreaterOrEqual",
                              [](auto a, auto b) { return a >= b; });
}

}  // namespace onnx_runner

REGISTER_OP(onnx_runner::Equal);
REGISTER_OP(onnx_runner::Less);
REGISTER_OP(onnx_runner::Greater);
REGISTER_OP(onnx_runner::LessOrEqual);
REGISTER_OP(onnx_runner::GreaterOrEqual);
