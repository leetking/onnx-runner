// CPU Shape 算子实现。
// 输出 int64 张量，内容为输入张量的 shape。
#include "ops/cpu/shape_op.h"

#include <cstring>

#include "spdlog/spdlog.h"

#include "onnx/graph.h"
#include "ops/op_registry.h"
#include "tensor/tensor.h"

namespace onnx_runner {

bool ShapeOp::Compute(std::vector<Tensor const*> const& inputs,
                      std::vector<Tensor*> const& outputs,
                      Node const& node)
{
    if (inputs.size() != 1 || outputs.size() != 1) {
        spdlog::error("Shape: expected 1 input and 1 output");
        return false;
    }

    auto const& in_shape = inputs[0]->GetShape();
    int const rank = static_cast<int>(in_shape.size());

    // 支持 start/end 属性（opset 15+）
    int64_t start = 0;
    int64_t end = rank;
    if (node.attributes.contains("start")) {
        start = node.attributes.at("start").i();
        if (start < 0) start += rank;
    }
    if (node.attributes.contains("end")) {
        end = node.attributes.at("end").i();
        if (end < 0) end += rank;
    }
    start = std::max(start, int64_t{0});
    end = std::min(end, static_cast<int64_t>(rank));

    int64_t const out_len = std::max(end - start, int64_t{0});
    Tensor result(Shape{out_len}, DataType::kInt64);
    int64_t* out = result.Data<int64_t>();

    for (int64_t i = 0; i < out_len; ++i) {
        out[i] = in_shape[start + i];
    }

    *outputs[0] = std::move(result);
    return true;
}

}  // namespace onnx_runner

REGISTER_OP(onnx_runner::ShapeOp);
