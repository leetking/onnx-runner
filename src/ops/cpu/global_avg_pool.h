// CPU GlobalAveragePool 算子。
//
// 对每个通道的所有空间维度求平均，将 H×W 压缩为 1×1。
// 等价于 kernel_size=(H,W) 的 AvgPool。
//
// 输入:  x[N, C, H, W]
// 输出:  y[N, C, 1, 1]
//
// 计算步骤:
//   1. 对每个样本 n、每个通道 c：
//      a. 累加 x[n, c, 0..H-1, 0..W-1] 的所有值
//      b. 除以 H*W 得到均值
//      c. 写入 y[n, c, 0, 0]
//
// 示例:
//   x = [[[[1, 2, 3],
//           [4, 5, 6],
//           [7, 8, 9]]]]  shape=[1,1,3,3]
//   sum = 1+2+3+4+5+6+7+8+9 = 45
//   output = [[[[5.0]]]]  shape=[1,1,1,1]  (45 / 9 = 5.0)
//
// 示例 (多通道):
//   x shape=[1,2,2,2], x[0,0] = [[1,2],[3,4]], x[0,1] = [[10,20],[30,40]]
//   output[0,0,0,0] = (1+2+3+4)/4 = 2.5
//   output[0,1,0,0] = (10+20+30+40)/4 = 25.0
#pragma once

#include "ops/operator.h"

namespace onnx_runner {

class GlobalAveragePool : public Operator
{
public:
    std::string_view OpType() const override { return "GlobalAveragePool"; }
    bool Compute(std::vector<Tensor const*> const& inputs,
                 std::vector<Tensor*> const& outputs,
                 Node const& node) override;
};

}  // namespace onnx_runner
