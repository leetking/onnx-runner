// CPU MaxPool 算子（2D）。
//
// 在每个滑动窗口内取最大值，实现空间下采样。输入 shape=[N,C,H,W]。
//
// 属性:
//   kernel_shape (list[int], 必需): 池化窗口大小 [kH, kW]
//   strides (list[int], 默认 [1,1]): 窗口滑动步长
//   pads (list[int], 默认 [0,0,0,0]): 填充 [top, left, bottom, right]
//   dilations (list[int], 默认 [1,1]): 窗口膨胀率
//   ceil_mode (int, 默认 0): 0=floor 模式, 1=ceil 模式计算输出尺寸
//
// 计算步骤:
//   1. 计算输出空间尺寸：oH = (H + pad_t + pad_b - dkH) / sH + 1
//   2. 五重循环：n → c → oh → ow → kh × kw
//      a. 对每个输出位置 (oh, ow)，在输入上的 kH×kW 窗口内取最大值
//      b. 窗口外（padding 区域）忽略
//
// 示例:
//   x = [[[[1, 2, 3, 4],
//           [5, 6, 7, 8],
//           [9, 10,11,12],
//           [0, 1, 2, 3]]]]  shape=[1,1,4,4]
//   kernel_shape=[2,2], strides=[2,2]
//   输出 = [[[[6, 8],
//             [10, 12]]]]  shape=[1,1,2,2]
//   (左上 2×2 max=6, 右上 max=8, 左下 max=10, 右下 max=12)
#pragma once

#include "ops/operator.h"

namespace onnx_runner {

class MaxPool : public Operator
{
public:
    std::string_view OpType() const override { return "MaxPool"; }
    bool Compute(std::vector<Tensor const*> const& inputs,
                 std::vector<Tensor*> const& outputs,
                 Node const& node) override;
};

}  // namespace onnx_runner
