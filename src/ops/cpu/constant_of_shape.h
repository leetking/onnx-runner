// CPU ConstantOfShape 算子。
//
// 根据输入的 shape 张量创建一个新张量，所有元素填充为 value 属性指定的标量值。
//
// 输入:
//   shape (int64, 1D): 目标张量的维度描述
//
// 属性:
//   value (TensorProto, 可选): 单元素张量，指定填充值和 dtype。缺省为 float32 的 0.0。
//
// 计算步骤:
//   1. 从输入 int64 张量读取目标 shape
//   2. 从 value 属性解析填充值和 dtype（缺省 float32 零值）
//   3. 分配目标 shape 的零初始化张量
//   4. 逐元素将填充值的原始字节 memcpy 到输出的每个位置
//
// 示例 (指定 value):
//   输入 shape = [2, 3]
//   属性 value = TensorProto{float_data=[1.5]}
//   输出 [[1.5, 1.5, 1.5], [1.5, 1.5, 1.5]]  dtype=float32, shape=[2,3]
//
// 示例 (缺省 value):
//   输入 shape = [4]
//   属性 value 缺省
//   输出 [0.0, 0.0, 0.0, 0.0]  dtype=float32, shape=[4]
//
// 示例 (int64 填充):
//   输入 shape = [3]
//   属性 value = TensorProto{int64_data=[7]}
//   输出 [7, 7, 7]  dtype=int64, shape=[3]
#pragma once

#include "ops/operator.h"

namespace onnx_runner {

class ConstantOfShape : public Operator
{
public:
    std::string_view OpType() const override { return "ConstantOfShape"; }
    bool Compute(std::vector<Tensor const*> const& inputs,
                 std::vector<Tensor*> const& outputs,
                 Node const& node) override;
};

}  // namespace onnx_runner
