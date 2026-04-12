// CPU Constant 算子。
//
// 无输入，从 node 属性生成常量张量输出。
//
// 计算步骤:
//   1. 检查 `value` 属性 → 存在则通过 AttributeProto.t() 获取 TensorProto，
//      调用 Tensor::FromProto 构造张量
//   2. 否则检查 `value_int` 属性 → 构造标量 int64 张量
//   3. 否则检查 `value_float` 属性 → 构造标量 float32 张量
//   4. 均不存在则报错
//
// 示例 (value TensorProto):
//   属性 value = TensorProto{dims=[2,3], float_data=[1,2,3,4,5,6]}
//   输出 [[1,2,3],[4,5,6]]  dtype=float32, shape=[2,3]
//
// 示例 (value_float 标量):
//   属性 value_float = 3.14
//   输出 3.14  dtype=float32, shape=[]  (0 维标量)
//
// 示例 (value_int 标量):
//   属性 value_int = 42
//   输出 42  dtype=int64, shape=[]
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
