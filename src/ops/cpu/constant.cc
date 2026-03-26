// CPU Constant 算子实现。
// 从 node 属性（value TensorProto）构造张量输出。
#include "ops/cpu/constant.h"

#include "spdlog/spdlog.h"

#include "onnx.pb.h"
#include "onnx/graph.h"
#include "ops/op_registry.h"
#include "tensor/tensor.h"

namespace onnx_runner {

bool Constant::Compute(std::vector<Tensor const*> const& /*inputs*/,
                       std::vector<Tensor*> const& outputs,
                       Node const& node)
{
    if (outputs.size() != 1) {
        spdlog::error("Constant: expected 1 output");
        return false;
    }

    if (node.attributes.contains("value")) {
        auto const& tensor_proto = node.attributes.at("value").t();
        auto tensor = Tensor::FromProto(tensor_proto);
        if (!tensor) {
            spdlog::error("Constant: failed to parse value TensorProto");
            return false;
        }
        *outputs[0] = std::move(*tensor);
        return true;
    }

    if (node.attributes.contains("value_int")) {
        int64_t val = node.attributes.at("value_int").i();
        Tensor result(Shape{}, DataType::kInt64);
        *result.Data<int64_t>() = val;
        *outputs[0] = std::move(result);
        return true;
    }

    if (node.attributes.contains("value_float")) {
        float val = node.attributes.at("value_float").f();
        Tensor result(Shape{}, DataType::kFloat32);
        *result.Data<float>() = val;
        *outputs[0] = std::move(result);
        return true;
    }

    spdlog::error("Constant: no supported value attribute found");
    return false;
}

}  // namespace onnx_runner

REGISTER_OP(onnx_runner::Constant);
