// CPU ConstantOfShape 算子实现。
// 用输入 shape 创建张量，填充 value 属性的标量值（默认 float 0）。
#include "ops/cpu/constant_of_shape.h"

#include <cstring>

#include "spdlog/spdlog.h"

#include "onnx.pb.h"
#include "onnx/graph.h"
#include "ops/op_registry.h"
#include "tensor/tensor.h"

namespace onnx_runner {

bool ConstantOfShape::Compute(std::vector<Tensor const*> const& inputs,
                              std::vector<Tensor*> const& outputs,
                              Node const& node)
{
    if (inputs.size() != 1 || outputs.size() != 1) {
        spdlog::error("ConstantOfShape: expected 1 input and 1 output");
        return false;
    }

    auto const* shape_tensor = inputs[0];
    if (shape_tensor->GetDataType() != DataType::kInt64) {
        spdlog::error("ConstantOfShape: shape tensor must be int64");
        return false;
    }

    int64_t const* shape_data = shape_tensor->Data<int64_t>();
    int64_t const rank = shape_tensor->NumElements();
    Shape out_shape(shape_data, shape_data + rank);

    // 从 value 属性获取填充值，默认 float32 的 0
    DataType dtype = DataType::kFloat32;
    std::vector<uint8_t> fill_bytes(sizeof(float), 0);

    if (node.attributes.contains("value")) {
        auto const& tensor_proto = node.attributes.at("value").t();
        auto fill_tensor = Tensor::FromProto(tensor_proto);
        if (!fill_tensor) {
            spdlog::error("ConstantOfShape: failed to parse value TensorProto");
            return false;
        }
        dtype = fill_tensor->GetDataType();
        size_t const elem_size = DataTypeSize(dtype);
        fill_bytes.assign(fill_tensor->RawData(), fill_tensor->RawData() + elem_size);
    }

    Tensor result(out_shape, dtype);
    int64_t const n = result.NumElements();
    size_t const elem_size = DataTypeSize(dtype);
    uint8_t* out = result.RawData();

    for (int64_t i = 0; i < n; ++i) {
        std::memcpy(out + i * elem_size, fill_bytes.data(), elem_size);
    }

    *outputs[0] = std::move(result);
    return true;
}

}  // namespace onnx_runner

REGISTER_OP(onnx_runner::ConstantOfShape);
