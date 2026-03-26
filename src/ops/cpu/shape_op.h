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
#pragma once

#include "ops/operator.h"

namespace onnx_runner {

class ShapeOp : public Operator
{
public:
    std::string_view OpType() const override { return "Shape"; }
    bool Compute(std::vector<Tensor const*> const& inputs,
                 std::vector<Tensor*> const& outputs,
                 Node const& node) override;
};

}  // namespace onnx_runner
