// CPU Concat 算子。
//
// 沿指定 axis 拼接多个张量为一个。所有输入除 axis 维度外 shape 须一致。
// 支持任意 dtype（按字节 memcpy）。
//
// 属性:
//   axis (int, 必需): 拼接维度，支持负索引
//
// 计算步骤:
//   1. 规范化 axis（负索引转正）
//   2. 校验所有输入 rank 相同，非 axis 维度一致
//   3. 输出 shape = 输入 shape，axis 维度为所有输入该维度之和
//   4. 将 shape 分解为 pre_size × axis_size × post_size 三段
//   5. 对每个 pre 切片，依次将各输入的 axis 段数据 memcpy 到输出连续区域
//
// 示例 (axis=0):
//   A = [[1, 2], [3, 4]]  shape=[2,2]
//   B = [[5, 6]]           shape=[1,2]
//   output = [[1, 2], [3, 4], [5, 6]]  shape=[3,2]
//
// 示例 (axis=1):
//   A = [[1, 2], [3, 4]]  shape=[2,2]
//   B = [[5], [6]]         shape=[2,1]
//   output = [[1, 2, 5], [3, 4, 6]]  shape=[2,3]
#include "ops/cpu/concat.h"

#include "spdlog/spdlog.h"

#include "onnx/graph.h"
#include "ops/coord_helpers.h"
#include "ops/op_helpers.h"
#include "ops/op_registry.h"
#include "tensor/tensor.h"

namespace onnx_runner {

bool Concat::Compute(std::vector<Tensor const*> const& inputs,
                     std::vector<Tensor*> const& outputs,
                     Node const& node)
{
    if (inputs.empty() || outputs.size() != 1) {
        spdlog::error("Concat: expected at least 1 input and 1 output");
        return false;
    }

    auto const& first_shape = inputs[0]->GetShape();
    int const ndim = static_cast<int>(first_shape.size());
    auto axis = NormalizeAxis(GetAttr<int64_t>(node, "axis", 0), ndim);
    if (!axis) {
        spdlog::error("Concat: invalid axis for shape with {} dims", ndim);
        return false;
    }

    std::vector<int64_t> out_shape = first_shape;
    out_shape[*axis] = 0;
    for (auto const* in : inputs) {
        auto const& in_shape = in->GetShape();
        if (in_shape.size() != static_cast<size_t>(ndim)) {
            spdlog::error("Concat: all inputs must have the same rank");
            return false;
        }
        for (int i = 0; i < ndim; ++i) {
            if (i != *axis && in_shape[i] != first_shape[i]) {
                spdlog::error("Concat: inputs dimensions must match except at axis");
                return false;
            }
        }
        out_shape[*axis] += in_shape[*axis];
    }

    Tensor result(out_shape, inputs[0]->GetDataType());

    int64_t pre_size = 1;
    for (int i = 0; i < *axis; ++i) {
        pre_size *= out_shape[i];
    }
    
    int64_t post_size = 1;
    for (size_t i = *axis + 1; i < out_shape.size(); ++i) {
        post_size *= out_shape[i];
    }

    auto* out_data = result.RawData();
    size_t const element_size = DataTypeSize(inputs[0]->GetDataType());

    int64_t out_stride = out_shape[*axis] * post_size * element_size;

    for (int64_t p = 0; p < pre_size; ++p) {
        uint8_t* out_ptr = out_data + p * out_stride;
        for (auto const* in : inputs) {
            int64_t in_axis_dim = in->GetShape()[*axis];
            int64_t in_size = in_axis_dim * post_size * element_size;
            auto const* in_data = in->RawData() + p * in_size;
            
            std::memcpy(out_ptr, in_data, in_size);
            out_ptr += in_size;
        }
    }

    *outputs[0] = std::move(result);
    return true;
}

}  // namespace onnx_runner

REGISTER_OP(onnx_runner::Concat);
