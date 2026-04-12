// CPU Shape 算子。
//
// 读取输入张量的 shape，输出为 int64 一维张量。
// 支持 start/end 属性截取部分维度 (opset 15+)。
//
// 属性:
//   start (int, 默认 0): 起始维度索引，支持负索引
//   end (int, 默认 rank): 结束维度索引（不包含），支持负索引
//
// 计算步骤:
//   1. 获取输入张量的 shape（纯元数据操作，不读数据内容）
//   2. 规范化 start/end（负索引转正，clamp 到有效范围）
//   3. 分配 int64 输出张量 shape=[end-start]
//   4. 将 input_shape[start..end) 逐个写入输出
//
// 示例 (完整 shape):
//   输入 shape=[2,3,4,5]
//   输出 = [2, 3, 4, 5]  dtype=int64, shape=[4]
//
// 示例 (start/end 截取):
//   输入 shape=[2,3,4,5], start=1, end=3
//   输出 = [3, 4]  shape=[2]
//
// 示例 (负索引):
//   输入 shape=[2,3,4,5], start=-2
//   start → 2, end → 4 (默认 rank)
//   输出 = [4, 5]  shape=[2]
#include "ops/cpu/shape_op.h"

#include <cstring>

#include "spdlog/spdlog.h"

#include "onnx/graph.h"
#include "ops/op_helpers.h"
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
    int64_t const rank = static_cast<int64_t>(in_shape.size());

    // 支持 start/end 属性（opset 15+）
    int64_t start = GetAttr<int64_t>(node, "start", 0);
    int64_t end = GetAttr<int64_t>(node, "end", rank);
    if (start < 0) start += rank;
    if (end < 0) end += rank;
    start = std::max(start, int64_t{0});
    end = std::min(end, rank);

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
