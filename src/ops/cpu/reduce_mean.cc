// CPU ReduceMean 算子。
//
// 沿指定 axes 计算算术平均值。
// opset < 18: axes 从属性读取；opset >= 18: axes 从可选第二个输入读取。
//
// 输入:
//   data (float32)
//   axes (int64, 可选, opset>=18): 规约维度列表
//
// 属性:
//   axes (list[int], 可选, opset<18): 规约维度。缺省时规约所有维度。
//   keepdims (int, 默认 1): 是否保留被规约的维度为 size=1。
//
// 计算步骤:
//   1. 读取 axes（从输入或属性），规范化负索引
//   2. 标记哪些维度被规约，计算输出 shape（被规约维度根据 keepdims 决定保留为 1 或移除）
//   3. 初始化输出为全 0
//   4. 遍历输入每个元素：将 flat index 展开为坐标，跳过规约维度得到输出 flat index，
//      累加到输出对应位置
//   5. 将输出每个元素除以规约元素数 (reduce_count = 各规约维度大小的乘积)
//
// 示例 (单轴, keepdims=1):
//   输入 = [[1, 2, 3],
//           [4, 5, 6]]  shape=[2,3], axes=[1]
//   每行求均值: [2.0, 5.0]
//   输出 = [[2.0], [5.0]]  shape=[2,1]  (保留列维度为 1)
//
// 示例 (单轴, keepdims=0):
//   同上输入, axes=[1], keepdims=0
//   输出 = [2.0, 5.0]  shape=[2]  (列维度被移除)
//
// 示例 (多轴):
//   输入 shape=[2,3,4], axes=[0,2]
//   规约 dim0(size=2) 和 dim2(size=4), reduce_count=8
//   输出 shape=[1,3,1] (keepdims=1) 或 [3] (keepdims=0)
//
// 示例 (全规约):
//   输入 = [[1, 2], [3, 4]]  shape=[2,2], axes 缺省
//   全部求均值 = (1+2+3+4)/4 = 2.5
//   输出 = [[2.5]]  shape=[1,1]  (keepdims=1)
#include "ops/cpu/reduce_mean.h"

#include <algorithm>

#include "spdlog/spdlog.h"

#include "onnx/graph.h"
#include "ops/op_helpers.h"
#include "ops/op_registry.h"
#include "tensor/tensor.h"

namespace onnx_runner {

bool ReduceMean::Compute(std::vector<Tensor const*> const& inputs,
                         std::vector<Tensor*> const& outputs,
                         Node const& node)
{
    if (inputs.empty() || inputs.size() > 2 || outputs.size() != 1) {
        spdlog::error("ReduceMean: expected 1-2 inputs and 1 output");
        return false;
    }

    auto const* data = inputs[0];
    if (data->GetDataType() != DataType::kFloat32) {
        spdlog::error("ReduceMean: only float32 supported");
        return false;
    }

    auto const& in_shape = data->GetShape();
    int const rank = data->Rank();

    // keepdims 属性，默认 1
    int64_t keepdims = GetAttr<int64_t>(node, "keepdims", 1);

    // 获取 axes
    auto axes = ReadAxes(inputs, 1, node, "axes", rank, true);

    std::sort(axes.begin(), axes.end());

    // 标记哪些维度被规约
    std::vector<bool> reduce_dim(rank, false);
    for (auto a : axes) reduce_dim[a] = true;

    // 计算输出 shape
    Shape out_shape;
    for (int i = 0; i < rank; ++i) {
        if (reduce_dim[i]) {
            if (keepdims) out_shape.push_back(1);
        } else {
            out_shape.push_back(in_shape[i]);
        }
    }
    if (out_shape.empty()) out_shape.push_back(1);  // 标量

    // 计算被规约的元素数
    int64_t reduce_count = 1;
    for (auto a : axes) reduce_count *= in_shape[a];

    Tensor result(out_shape, DataType::kFloat32);
    int64_t const out_elements = result.NumElements();
    float* out = result.Data<float>();
    float const* in = data->Data<float>();

    // 初始化为 0
    for (int64_t i = 0; i < out_elements; ++i) out[i] = 0.0f;

    // 遍历输入所有元素，累加到对应输出位置
    auto const in_strides = ComputeStrides(in_shape);
    auto const out_strides_full = [&]() {
        // 构建与输入 rank 相同的输出 strides 映射
        // 对于被规约的维度，stride 为 0（都映射到同一输出位置）
        Shape effective_out_shape;
        for (int i = 0; i < rank; ++i) {
            effective_out_shape.push_back(reduce_dim[i] ? 1 : in_shape[i]);
        }
        return ComputeStrides(effective_out_shape);
    }();

    int64_t const in_elements = data->NumElements();
    for (int64_t flat = 0; flat < in_elements; ++flat) {
        // 将输入 flat index 展开成坐标，然后映射到输出 flat index
        int64_t out_flat = 0;
        int64_t rem = flat;
        for (int d = 0; d < rank; ++d) {
            int64_t coord = rem / in_strides[d];
            rem -= coord * in_strides[d];
            if (!reduce_dim[d]) {
                out_flat += coord * out_strides_full[d];
            }
        }
        out[out_flat] += in[flat];
    }

    // 除以规约元素数
    float const inv = 1.0f / static_cast<float>(reduce_count);
    for (int64_t i = 0; i < out_elements; ++i) out[i] *= inv;

    *outputs[0] = std::move(result);
    return true;
}

}  // namespace onnx_runner

REGISTER_OP(onnx_runner::ReduceMean);
