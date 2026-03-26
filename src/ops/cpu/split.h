// CPU Split 算子。
//
// Concat 的逆操作，沿 axis 将一个张量拆分为多个输出。
// opset < 13: split sizes 从属性读取；opset >= 13: split sizes 从可选第二个输入读取。
// 未指定 split sizes 时均匀分割（余数分配给靠前的输出）。
//
// 输入:
//   data               — 源数据张量
//   split (可选, int64) — 每个输出在 axis 维度的大小
//
// 属性:
//   axis (int, 默认 0): 拆分维度，支持负索引
//   split (list[int], opset<13): 各输出在 axis 维度的大小
//
// 计算步骤:
//   1. 确定 split sizes（从输入/属性/均匀分割）
//   2. 校验 split sizes 之和等于 data.shape[axis]
//   3. 将 data shape 分解为 outer × axis_size × inner
//   4. 对每个输出：构建 out_shape（axis 维度改为 split[i]），
//      对每个 outer 切片，从 data 的对应 axis 偏移处 memcpy 一段 inner 数据
//
// 示例 (指定 split):
//   data = [1, 2, 3, 4, 5, 6]  shape=[6], axis=0, split=[2, 4]
//   输出 0 = [1, 2]        shape=[2]
//   输出 1 = [3, 4, 5, 6]  shape=[4]
//
// 示例 (均匀分割):
//   data = [[1,2],[3,4],[5,6],[7,8]]  shape=[4,2], axis=0, 2 个输出
//   每个输出 axis size = 4/2 = 2
//   输出 0 = [[1,2],[3,4]]  shape=[2,2]
//   输出 1 = [[5,6],[7,8]]  shape=[2,2]
//
// 示例 (axis=1):
//   data = [[1,2,3],[4,5,6]]  shape=[2,3], axis=1, split=[1,2]
//   输出 0 = [[1],[4]]      shape=[2,1]
//   输出 1 = [[2,3],[5,6]]  shape=[2,2]
#pragma once

#include "ops/operator.h"

namespace onnx_runner {

class Split : public Operator
{
public:
    std::string_view OpType() const override { return "Split"; }
    bool Compute(std::vector<Tensor const*> const& inputs,
                 std::vector<Tensor*> const& outputs,
                 Node const& node) override;
};

}  // namespace onnx_runner
