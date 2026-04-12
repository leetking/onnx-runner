// CPU Reshape 算子。
//
// 改变张量的 shape 但不改变底层数据。支持 0 (保持原维度) 和 -1 (自动推断) 特殊值。
//
// 输入:
//   data  — 源数据张量（任意 dtype）
//   shape — 目标 shape 描述 (int64, 1D)
//
// 计算步骤:
//   1. 从第二个输入读取目标 shape 数组
//   2. 遍历目标 shape 的每个维度：
//      a. 值为 0 → 保持输入对应维度的大小（data.shape[i]）
//      b. 值为 -1 → 标记为待推断（最多一个 -1）
//      c. 其他正值 → 直接使用
//   3. 若存在 -1，计算推断值 = 输入总元素数 / 已知维度乘积
//   4. 校验输出总元素数与输入一致
//   5. clone 数据 + reshape（零拷贝，仅更新 shape/strides 元数据）
//
// 示例 (基础):
//   data shape=[2,3,4] (24 元素), shape=[6,4]
//   输出 shape=[6,4]
//
// 示例 (-1 推断):
//   data shape=[2,3,4] (24 元素), shape=[2,-1]
//   -1 推断为 24/2 = 12
//   输出 shape=[2,12]
//
// 示例 (0 保持):
//   data shape=[2,3,4], shape=[0,2,-1]
//   0→保持 2, -1 推断为 24/(2*2)=6
//   输出 shape=[2,2,6]
//
// 示例 (展平为 1D):
//   data shape=[2,3,4], shape=[-1]
//   输出 shape=[24]
#include "ops/cpu/reshape.h"

#include "spdlog/spdlog.h"

#include "onnx/graph.h"
#include "ops/op_registry.h"
#include "tensor/tensor.h"

namespace onnx_runner {

bool Reshape::Compute(std::vector<Tensor const*> const& inputs,
                      std::vector<Tensor*> const& outputs,
                      Node const& /*node*/)
{
    if (inputs.size() != 2 || outputs.size() != 1) {
        spdlog::error("Reshape: expected 2 inputs and 1 output");
        return false;
    }

    auto const* data = inputs[0];
    auto const* shape_tensor = inputs[1];

    if (shape_tensor->GetDataType() != DataType::kInt64) {
        spdlog::error("Reshape: shape tensor must be int64");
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
                spdlog::error("Reshape: dim {} uses 0 but input rank is {}", i, data->Rank());
                return false;
            }
            d = data->GetShape()[i];
        }
        if (d == -1) {
            if (infer_dim >= 0) {
                spdlog::error("Reshape: multiple -1 in shape");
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
        spdlog::error("Reshape: element count mismatch: {} vs {}",
                      ShapeNumElements(new_shape), data->NumElements());
        return false;
    }

    // 数据不变，clone 后 reshape
    Tensor result = data->Clone();
    if (!result.Reshape(std::move(new_shape))) {
        spdlog::error("Reshape: reshape failed");
        return false;
    }
    *outputs[0] = std::move(result);
    return true;
}

}  // namespace onnx_runner

REGISTER_OP(onnx_runner::Reshape);
