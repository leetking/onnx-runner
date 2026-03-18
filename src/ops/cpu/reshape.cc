// CPU Reshape 算子实现。
// ONNX Reshape: input[0]=data, input[1]=shape(int64 tensor)
// shape 中 0 表示保持原维度，-1 表示自动推断。
#include "ops/cpu/reshape.h"

#include "fmt/core.h"

#include "onnx/graph.h"
#include "ops/op_registry.h"
#include "tensor/tensor.h"

namespace onnx_runner {

bool Reshape::Compute(std::vector<Tensor const*> const& inputs,
                      std::vector<Tensor*> const& outputs,
                      Node const& /*node*/)
{
    if (inputs.size() != 2 || outputs.size() != 1) {
        fmt::print(stderr, "Reshape: expected 2 inputs and 1 output\n");
        return false;
    }

    auto const* data = inputs[0];
    auto const* shape_tensor = inputs[1];

    if (shape_tensor->GetDataType() != DataType::kInt64) {
        fmt::print(stderr, "Reshape: shape tensor must be int64\n");
        return false;
    }

    // 从 shape tensor 读取目标 shape
    int64_t const* shape_data = shape_tensor->Data<int64_t>();
    int const rank = static_cast<int>(shape_tensor->NumElements());
    Shape new_shape(rank);

    int infer_dim = -1;
    int64_t known_product = 1;
    for (int i = 0; i < rank; ++i) {
        int64_t d = shape_data[i];
        if (d == 0) {
            // 0 表示保持原维度
            if (i >= data->Rank()) {
                fmt::print(stderr, "Reshape: dim {} uses 0 but input rank is {}\n", i, data->Rank());
                return false;
            }
            d = data->GetShape()[i];
        }
        if (d == -1) {
            if (infer_dim >= 0) {
                fmt::print(stderr, "Reshape: multiple -1 in shape\n");
                return false;
            }
            infer_dim = i;
            new_shape[i] = 1;  // 占位，稍后填充
        } else {
            new_shape[i] = d;
            known_product *= d;
        }
    }

    // 推断 -1 维度
    if (infer_dim >= 0) {
        new_shape[infer_dim] = data->NumElements() / known_product;
    }

    // 验证元素总数一致
    if (ShapeNumElements(new_shape) != data->NumElements()) {
        fmt::print(stderr, "Reshape: element count mismatch: {} vs {}\n",
                   ShapeNumElements(new_shape), data->NumElements());
        return false;
    }

    // 数据不变，clone 后 reshape
    Tensor result = data->Clone();
    if (!result.Reshape(std::move(new_shape))) {
        fmt::print(stderr, "Reshape: reshape failed\n");
        return false;
    }
    *outputs[0] = std::move(result);
    return true;
}

}  // namespace onnx_runner

REGISTER_OP(onnx_runner::Reshape);
