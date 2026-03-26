// CPU Slice 算子。
//
// 按 starts/ends/axes/steps 对张量进行多维切片。等价于 numpy 的高级切片语法。
// 支持负索引（从末尾倒数）和负 step（反向切片）。
//
// 输入:
//   data           — 源数据张量
//   starts (int64) — 每个切片轴的起始索引
//   ends (int64)   — 每个切片轴的结束索引（不包含）
//   axes (int64, 可选) — 切片作用的维度，缺省为 [0,1,...,len(starts)-1]
//   steps (int64, 可选) — 每个轴的步长，缺省为全 1
//
// 计算步骤:
//   1. 读取 starts, ends, axes, steps，缺省值填充
//   2. 对每个切片轴：规范化负索引，clamp 到有效范围
//      - step > 0: start clamp [0, dim_size], end clamp [0, dim_size]
//      - step < 0: start clamp [0, dim_size-1], end clamp [-1, dim_size-1]
//   3. 计算每个维度的输出大小：ceil((end - start) / step)（step<0 时取绝对值）
//   4. 遍历输出每个 flat index，展开为输出坐标 out_coords，
//      映射回源坐标 src_coord = start + out_coord * step，
//      用源 strides 算出源 flat index，逐元素 memcpy
//
// 示例 (正向切片):
//   data = [[1, 2, 3, 4],
//           [5, 6, 7, 8]]  shape=[2,4]
//   starts=[1], ends=[3], axes=[1], steps=[1]
//   → 在 axis=1 上取 [1,3)
//   output = [[2, 3], [6, 7]]  shape=[2,2]
//
// 示例 (多轴):
//   data shape=[3,4,5]
//   starts=[0, 1], ends=[2, 4], axes=[0, 2]
//   → axis=0 取 [0,2), axis=2 取 [1,4)
//   output shape=[2, 4, 3]
//
// 示例 (负索引):
//   data = [10, 20, 30, 40, 50]  shape=[5]
//   starts=[-3], ends=[-1], axes=[0], steps=[1]
//   start → 2, end → 4
//   output = [30, 40]
//
// 示例 (负 step, 反转):
//   data = [1, 2, 3, 4, 5]  shape=[5]
//   starts=[4], ends=[0], axes=[0], steps=[-1]
//   → 从 index 4 到 index 1（不含 0），步长 -1
//   output = [5, 4, 3, 2]
#pragma once

#include "ops/operator.h"

namespace onnx_runner {

class Slice : public Operator
{
public:
    std::string_view OpType() const override { return "Slice"; }
    bool Compute(std::vector<Tensor const*> const& inputs,
                 std::vector<Tensor*> const& outputs,
                 Node const& node) override;
};

}  // namespace onnx_runner
