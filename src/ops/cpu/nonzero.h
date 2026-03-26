// CPU NonZero 算子。
//
// 找出输入张量中所有非零元素的多维坐标。
// 输出 shape = [rank, count]，其中 rank 是输入维数，count 是非零元素个数。
// 输出第 d 行存储非零元素在第 d 维的坐标。
// 支持任意 dtype（按字节判断是否全为 0）。
//
// 计算步骤:
//   1. 第一遍扫描：遍历所有元素，计数非零元素个数 count
//   2. 分配输出张量 shape=[rank, count]，dtype=int64
//   3. 第二遍扫描：对每个非零元素，将其 flat index 展开为多维坐标，
//      写入输出的对应列：out[d][col] = coord_d
//
// 示例 (2D):
//   输入 = [[1, 0, 0],
//           [0, 2, 0],
//           [3, 0, 4]]  shape=[3,3]
//   非零位置: (0,0)=1, (1,1)=2, (2,0)=3, (2,2)=4 → count=4
//   输出 = [[0, 1, 2, 2],    ← 行坐标
//           [0, 1, 0, 2]]    ← 列坐标
//   shape=[2,4]
//
// 示例 (1D):
//   输入 = [0, 5, 0, 3, 0]  shape=[5]
//   非零位置: index 1 和 3 → count=2
//   输出 = [[1, 3]]  shape=[1,2]
//
// 示例 (全零):
//   输入 = [[0, 0], [0, 0]]  shape=[2,2]
//   输出 shape=[2, 0]  (空张量)
#pragma once

#include "ops/operator.h"

namespace onnx_runner {

class NonZero : public Operator
{
public:
    std::string_view OpType() const override { return "NonZero"; }
    bool Compute(std::vector<Tensor const*> const& inputs,
                 std::vector<Tensor*> const& outputs,
                 Node const& node) override;
};

}  // namespace onnx_runner
