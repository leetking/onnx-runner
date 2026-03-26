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
#pragma once

#include "ops/operator.h"

namespace onnx_runner {

class Reshape : public Operator
{
public:
    std::string_view OpType() const override { return "Reshape"; }
    bool Compute(std::vector<Tensor const*> const& inputs,
                 std::vector<Tensor*> const& outputs,
                 Node const& node) override;
};

}  // namespace onnx_runner
