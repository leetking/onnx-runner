// CPU Flatten 算子。
//
// 将输入张量在 axis 处展平为 2D 矩阵。
// 输出 shape = [product(shape[:axis]), product(shape[axis:])]
//
// 属性:
//   axis (int, 默认 1): 展平分界维度，支持负索引
//
// 计算步骤:
//   1. 规范化 axis（负索引转正）
//   2. 计算 dim0 = shape[0] * shape[1] * ... * shape[axis-1]
//   3. 计算 dim1 = shape[axis] * shape[axis+1] * ... * shape[rank-1]
//   4. clone 数据，reshape 为 [dim0, dim1]
//
// 示例 (axis=1, 常规用法):
//   输入  shape=[2,3,4], axis=1
//   dim0 = 2, dim1 = 3*4 = 12
//   输出  shape=[2,12]
//
// 示例 (axis=0):
//   输入  shape=[2,3,4], axis=0
//   dim0 = 1 (空乘积), dim1 = 2*3*4 = 24
//   输出  shape=[1,24]
//
// 示例 (axis=2):
//   输入  shape=[2,3,4], axis=2
//   dim0 = 2*3 = 6, dim1 = 4
//   输出  shape=[6,4]
#include "ops/cpu/flatten.h"

#include "spdlog/spdlog.h"

#include "onnx/graph.h"
#include "ops/coord_helpers.h"
#include "ops/op_helpers.h"
#include "ops/op_registry.h"
#include "tensor/tensor.h"

namespace onnx_runner {

bool Flatten::Compute(std::vector<Tensor const*> const& inputs,
                      std::vector<Tensor*> const& outputs,
                      Node const& node)
{
    if (inputs.size() != 1 || outputs.empty()) {
        spdlog::error("Flatten: expected 1 input and at least 1 output");
        return false;
    }

    auto const* x = inputs[0];
    int const rank = x->Rank();
    auto axis = NormalizeAxisInclusive(GetAttr<int64_t>(node, "axis", 1), rank);
    if (!axis) {
        spdlog::error("Flatten: invalid axis");
        return false;
    }

    auto const& x_shape = x->GetShape();

    int64_t outer = 1;
    for (int64_t i = 0; i < *axis; ++i) outer *= x_shape[i];
    int64_t inner = 1;
    for (int64_t i = *axis; i < rank; ++i) inner *= x_shape[i];

    Tensor result = x->Clone();
    result.Reshape({outer, inner});
    *outputs[0] = std::move(result);
    return true;
}

REGISTER_OP(Flatten);

}  // namespace onnx_runner
