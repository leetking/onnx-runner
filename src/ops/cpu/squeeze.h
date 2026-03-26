// CPU Squeeze / Unsqueeze 算子。
//
// Squeeze: 移除指定 axes 处 size=1 的维度。
// Unsqueeze: 在指定 axes 位置插入 size=1 的维度。
// opset < 13: axes 从属性读取；opset >= 13: axes 从第二个输入读取。
// 两者均为零拷贝操作（clone + reshape），不移动数据。
//
// === Squeeze ===
//
// 计算步骤:
//   1. 获取 axes（从输入或属性），规范化负索引
//   2. 若 axes 为空，移除所有 size=1 的维度
//   3. 否则校验指定 axes 处维度确为 1，构建去除这些维度后的新 shape
//   4. clone 数据 + reshape
//
// Squeeze 示例 (指定 axes):
//   输入  shape=[1, 3, 1, 4], axes=[0, 2]
//   dim 0 size=1 ✓, dim 2 size=1 ✓
//   输出  shape=[3, 4]
//
// Squeeze 示例 (axes 缺省):
//   输入  shape=[1, 3, 1, 1]
//   移除所有 size=1 的维度
//   输出  shape=[3]
//
// === Unsqueeze ===
//
// 计算步骤:
//   1. 获取 axes（从输入或属性），计算输出 rank = 原 rank + len(axes)
//   2. 规范化负索引（基于输出 rank），排序
//   3. 从 dim 0 到 out_rank-1 构建输出 shape：
//      若当前位置在 axes 中 → 插入 1，否则 → 从输入 shape 取下一个维度
//   4. clone 数据 + reshape
//
// Unsqueeze 示例:
//   输入  shape=[3, 4], axes=[0, 2]
//   out_rank = 2+2 = 4
//   dim 0 → axes 命中 → 1
//   dim 1 → 源 dim 0 → 3
//   dim 2 → axes 命中 → 1
//   dim 3 → 源 dim 1 → 4
//   输出  shape=[1, 3, 1, 4]
//
// Unsqueeze 示例 (负索引):
//   输入  shape=[2, 3], axes=[-1]
//   out_rank = 3, axes[-1] → 2
//   输出  shape=[2, 3, 1]
#pragma once

#include "ops/operator.h"

namespace onnx_runner {

class Squeeze : public Operator
{
public:
    std::string_view OpType() const override { return "Squeeze"; }
    bool Compute(std::vector<Tensor const*> const& inputs,
                 std::vector<Tensor*> const& outputs,
                 Node const& node) override;
};

class Unsqueeze : public Operator
{
public:
    std::string_view OpType() const override { return "Unsqueeze"; }
    bool Compute(std::vector<Tensor const*> const& inputs,
                 std::vector<Tensor*> const& outputs,
                 Node const& node) override;
};

}  // namespace onnx_runner
