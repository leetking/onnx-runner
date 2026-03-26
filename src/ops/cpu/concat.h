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
#pragma once

#include "ops/operator.h"

namespace onnx_runner {

class Concat : public Operator
{
public:
    std::string_view OpType() const override { return "Concat"; }
    bool Compute(std::vector<Tensor const*> const& inputs,
                 std::vector<Tensor*> const& outputs,
                 Node const& node) override;
};

}  // namespace onnx_runner