// CPU Gather 算子。
//
// 沿 axis 按 indices 索引取元素，支持负索引和多维 indices。
// 输出 shape = data_shape[:axis] + indices_shape + data_shape[axis+1:]
//
// 输入:
//   data    — 源数据张量
//   indices — 索引张量 (int32 或 int64)，负值表示从末尾倒数
//
// 属性:
//   axis (int, 默认 0): 取元素的维度
//
// 计算步骤:
//   1. 规范化 axis（负索引转正）
//   2. 将 data shape 分解为 outer × axis_size × inner
//   3. 构建输出 shape: data_shape[:axis] + indices_shape + data_shape[axis+1:]
//   4. 三重循环：outer → 每个 index → 拷贝 inner 段数据
//      对每个 index，规范化负值后，从 data 的 (outer, index, inner) 位置
//      memcpy inner_bytes 到输出对应位置
//
// 示例 (1D data, axis=0):
//   data = [10, 20, 30, 40, 50]  shape=[5]
//   indices = [1, 3]              shape=[2]
//   output = [20, 40]             shape=[2]
//
// 示例 (2D data, axis=0):
//   data = [[1, 2], [3, 4], [5, 6]]  shape=[3,2]
//   indices = [0, 2]                   shape=[2]
//   output = [[1, 2], [5, 6]]          shape=[2,2]
//
// 示例 (2D data, axis=1):
//   data = [[1, 2, 3], [4, 5, 6]]  shape=[2,3]
//   indices = [2, 0]                 shape=[2]
//   output = [[3, 1], [6, 4]]        shape=[2,2]
//
// 示例 (负索引):
//   data = [10, 20, 30]  shape=[3]
//   indices = [-1, -2]    shape=[2]
//   output = [30, 20]  (-1→index 2, -2→index 1)
#pragma once

#include "ops/operator.h"

namespace onnx_runner {

class Gather : public Operator
{
public:
    std::string_view OpType() const override { return "Gather"; }
    bool Compute(std::vector<Tensor const*> const& inputs,
                 std::vector<Tensor*> const& outputs,
                 Node const& node) override;
};

}  // namespace onnx_runner
