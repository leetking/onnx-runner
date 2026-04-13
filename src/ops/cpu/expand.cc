// CPU Expand 算子实现。
//
// 将输入张量 broadcast 到指定 shape，等价于 numpy.broadcast_to。
// 输入的每个维度要么与目标 shape 相同，要么为 1（可广播）。
// 支持任意 dtype（按字节 memcpy）。
//
// 输入:
//   input  (T)        源张量
//   shape  (int64)    目标 shape，一维 int64 张量
//
// 输出:
//   output (T)        广播后的张量，dtype 与 input 相同
//
// 计算步骤:
//   1. 读取 shape 输入得到目标维度
//   2. 对 input shape 和目标 shape 做 numpy broadcast 校验
//   3. 遍历输出每个 flat index，展开为多维坐标，
//      对 size=1 的维度映射坐标为 0，取输入对应元素
//
// 示例 (标量 broadcast):
//   input = 3.0           shape=[3]
//   output = [3.0, 3.0, 3.0]
//
// 示例 (行 broadcast):
//   input = [[1, 2, 3]]   shape=[2, 3]    (input shape=[1, 3])
//   output = [[1, 2, 3],
//             [1, 2, 3]]
//
// 示例 (列 broadcast):
//   input = [[1],          shape=[2, 3]    (input shape=[2, 1])
//            [2]]
//   output = [[1, 1, 1],
//             [2, 2, 2]]
//
// 示例 (高维 broadcast):
//   input shape=[1, 3, 1],  target shape=[2, 3, 4]
//   output shape=[2, 3, 4]
//   维度 0: 1→2 广播，维度 1: 3=3 不变，维度 2: 1→4 广播
//
// 示例 (增加前导维度):
//   input shape=[3],  target shape=[2, 3]
//   等价于先 reshape 为 [1, 3]，再沿维度 0 广播为 [2, 3]
#include "ops/cpu/expand.h"

#include <cstring>

#include "spdlog/spdlog.h"

#include "onnx/graph.h"
#include "ops/coord_helpers.h"
#include "ops/op_registry.h"
#include "tensor/tensor.h"

namespace onnx_runner {

bool Expand::Compute(std::vector<Tensor const*> const& inputs,
                     std::vector<Tensor*> const& outputs,
                     Node const& /*node*/)
{
    if (inputs.size() != 2 || outputs.size() != 1) {
        spdlog::error("Expand: expected 2 inputs and 1 output");
        return false;
    }

    auto const* input = inputs[0];
    auto const* shape_tensor = inputs[1];

    if (shape_tensor->GetDataType() != DataType::kInt64) {
        spdlog::error("Expand: shape input must be int64");
        return false;
    }

    // 读取目标 shape
    int64_t const* shape_data = shape_tensor->Data<int64_t>();
    int64_t shape_len = shape_tensor->NumElements();
    Shape target_shape(shape_data, shape_data + shape_len);

    // numpy broadcast 规则：input shape 和 target shape 做 broadcast
    auto out_shape = BroadcastShape(input->GetShape(), target_shape);
    if (!out_shape) {
        spdlog::error("Expand: incompatible shapes for broadcast");
        return false;
    }

    int64_t const n = ShapeNumElements(*out_shape);
    Tensor result(*out_shape, input->GetDataType());

    // 快速路径：shape 完全相同
    if (input->GetShape() == *out_shape) {
        std::memcpy(result.RawData(), input->RawData(), input->NumBytes());
        *outputs[0] = std::move(result);
        return true;
    }

    size_t const elem_size = DataTypeSize(input->GetDataType());
    auto const& in_shape = input->GetShape();
    auto in_strides = ComputeStrides(in_shape);
    int const out_rank = static_cast<int>(out_shape->size());

    std::vector<int64_t> coords;
    for (int64_t i = 0; i < n; ++i) {
        FlatToCoords(i, *out_shape, coords);
        int64_t src_idx = BroadcastFlatIndex(coords.data(), out_rank, in_shape, in_strides);
        std::memcpy(result.RawData() + i * elem_size,
                    input->RawData() + src_idx * elem_size,
                    elem_size);
    }

    *outputs[0] = std::move(result);
    return true;
}

}  // namespace onnx_runner

REGISTER_OP(onnx_runner::Expand);
