// CPU Transpose 算子。
//
// 对输入张量的维度进行置换重排。支持任意 dtype（按字节 memcpy）。
//
// 属性:
//   perm (list[int], 可选): 目标维度排列顺序，长度须等于 rank。缺省时反转所有维度。
//
// 计算步骤:
//   1. 读取 perm 属性；缺省时生成逆序 [rank-1, rank-2, ..., 0]
//   2. 计算输出 shape: out_shape[i] = in_shape[perm[i]]
//   3. 计算输入和输出的 strides
//   4. 遍历输出每个 flat index：
//      a. 展开为输出多维坐标 out_coords
//      b. 通过 perm 映射回输入坐标：in_flat += out_coords[d] * in_strides[perm[d]]
//      c. memcpy 单个元素从源到目标
//
// 示例 (3D 维度置换):
//   输入  shape=[2,3,4], perm=[0,2,1]
//   输出  shape=[2,4,3]
//   语义: output[i][k][j] = input[i][j][k]
//
// 示例 (2D 矩阵转置):
//   输入 = [[1, 2, 3],
//           [4, 5, 6]]  shape=[2,3], perm 缺省 → [1,0]
//   输出 = [[1, 4],
//           [2, 5],
//           [3, 6]]  shape=[3,2]
//   语义: output[j][i] = input[i][j]
//
// 示例 (4D, attention 常用):
//   输入  shape=[1,12,64,32], perm=[0,1,3,2]
//   输出  shape=[1,12,32,64]  (交换最后两维)
#pragma once

#include "ops/operator.h"

namespace onnx_runner {

class Transpose : public Operator
{
public:
    std::string_view OpType() const override { return "Transpose"; }
    bool Compute(std::vector<Tensor const*> const& inputs,
                 std::vector<Tensor*> const& outputs,
                 Node const& node) override;
};

}  // namespace onnx_runner
