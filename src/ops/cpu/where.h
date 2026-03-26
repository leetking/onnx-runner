// CPU Where 算子。
//
// 三元条件选择，等价于 numpy.where(condition, x, y)。
// 三个输入均支持 numpy broadcast。支持任意 dtype（按字节 memcpy）。
//
// 输入:
//   condition (bool/uint8 张量): 条件掩码，非零为 true
//   x (任意类型张量): condition 为 true 时选取的值
//   y (同 x 类型张量): condition 为 false 时选取的值
//
// 输出:
//   output[i] = condition[i] ? x[i] : y[i]  （broadcast 语义下）
//
// 计算步骤:
//   1. 校验 x 和 y dtype 一致
//   2. 三路 broadcast：先 broadcast(cond, x) 得到中间 shape，再与 y broadcast 得到输出 shape
//   3. 计算 condition, x, y 各自的 strides
//   4. 遍历输出每个 flat index：
//      a. 展开为多维坐标 coords
//      b. 将 coords broadcast 回 condition 的 flat index，读取并判断是否非零
//      c. 若为 true → broadcast 到 x 的 flat index，memcpy 到输出
//      d. 若为 false → broadcast 到 y 的 flat index，memcpy 到输出
//
// 示例 (同 shape):
//   condition = [[1, 0], [1, 1]]   shape=[2,2]
//   x         = [[1, 2], [3, 4]]   shape=[2,2]
//   y         = [[9, 8], [7, 6]]   shape=[2,2]
//   output    = [[1, 8], [3, 4]]
//   解释: (0,1) cond=0 → 取 y=8; (1,0) cond=1 → 取 x=3
//
// 示例 (broadcast):
//   condition = [1, 0]              shape=[2]
//   x         = [[1, 2], [3, 4]]   shape=[2,2]
//   y         = 0                   shape=[]  (标量)
//   broadcast 后 output shape=[2,2]
//   output = [[1, 0], [3, 0]]
//   解释: cond 按列 broadcast，cond[0]=1 选 x, cond[1]=0 选 y=0
#pragma once

#include "ops/operator.h"

namespace onnx_runner {

class Where : public Operator
{
public:
    std::string_view OpType() const override { return "Where"; }
    bool Compute(std::vector<Tensor const*> const& inputs,
                 std::vector<Tensor*> const& outputs,
                 Node const& node) override;
};

}  // namespace onnx_runner
