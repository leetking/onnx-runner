// CPU Softmax 算子。
//
// 沿 axis 维度将输入转化为概率分布（所有值为正且和为 1）。
// opset >= 13 语义：axis 默认 -1，仅沿该单一维度计算。
//
// 公式: output[i] = exp(x[i] - max_x) / sum_j(exp(x[j] - max_x))
// 其中 max_x 是沿 axis 的最大值，用于数值稳定性。
//
// 属性:
//   axis (int, 默认 -1): softmax 计算维度，支持负索引
//
// 计算步骤:
//   1. 将 shape 分解为 outer × axis_dim × inner
//   2. 对每组 (outer, inner) 坐标：
//      a. 遍历 axis 维度，找最大值 max_val（数值稳定性）
//      b. 遍历 axis 维度，计算 exp(x - max_val) 并累加 sum
//      c. 遍历 axis 维度，除以 sum 得到归一化概率
//
// 示例 (1D):
//   输入  [1.0, 2.0, 3.0]  axis=0
//   max = 3.0
//   exp([1-3, 2-3, 3-3]) = [0.0498, 0.1353, 0.3679]
//   sum = 0.5530
//   输出 = [0.0900, 0.2447, 0.6652]  (和为 1.0)
//
// 示例 (2D, axis=1):
//   输入 = [[1, 2], [3, 4]]  shape=[2,2]
//   第 0 行: softmax([1,2]) = [0.2689, 0.7311]
//   第 1 行: softmax([3,4]) = [0.2689, 0.7311]
//   输出 = [[0.2689, 0.7311], [0.2689, 0.7311]]
#include "ops/cpu/softmax.h"

#include <algorithm>
#include <cmath>

#include "spdlog/spdlog.h"

#include "onnx/graph.h"
#include "ops/coord_helpers.h"
#include "ops/op_helpers.h"
#include "ops/op_registry.h"
#include "tensor/tensor.h"

namespace onnx_runner {

bool Softmax::Compute(std::vector<Tensor const*> const& inputs,
                      std::vector<Tensor*> const& outputs,
                      Node const& node)
{
    if (inputs.size() != 1 || outputs.size() != 1) {
        spdlog::error("Softmax: expected 1 input and 1 output");
        return false;
    }

    auto const* x = inputs[0];
    if (x->GetDataType() != DataType::kFloat32) {
        spdlog::error("Softmax: only float32 supported");
        return false;
    }

    // 读取 axis 属性，默认 -1
    int const rank = x->Rank();
    auto axis = NormalizeAxis(GetAttr<int64_t>(node, "axis", -1), rank);
    if (!axis) {
        spdlog::error("Softmax: invalid axis");
        return false;
    }

    auto const& shape = x->GetShape();

    auto [outer, axis_dim, inner] = DecomposeAxis(shape, static_cast<int>(*axis));

    Tensor result(x->GetShape(), DataType::kFloat32);
    float const* in = x->Data<float>();
    float* out = result.Data<float>();

    for (int64_t o = 0; o < outer; ++o) {
        for (int64_t i = 0; i < inner; ++i) {
            // 找 max（数值稳定性）
            float max_val = -std::numeric_limits<float>::infinity();
            for (int64_t a = 0; a < axis_dim; ++a) {
                int64_t idx = (o * axis_dim + a) * inner + i;
                max_val = std::max(max_val, in[idx]);
            }

            // exp 并求和
            float sum = 0.0f;
            for (int64_t a = 0; a < axis_dim; ++a) {
                int64_t idx = (o * axis_dim + a) * inner + i;
                float val = std::exp(in[idx] - max_val);
                out[idx] = val;
                sum += val;
            }

            // 归一化
            for (int64_t a = 0; a < axis_dim; ++a) {
                int64_t idx = (o * axis_dim + a) * inner + i;
                out[idx] /= sum;
            }
        }
    }

    *outputs[0] = std::move(result);
    return true;
}

}  // namespace onnx_runner

REGISTER_OP(onnx_runner::Softmax);
