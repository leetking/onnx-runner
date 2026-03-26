// CPU Conv 算子（2D 卷积）。
//
// 对输入特征图执行 2D 卷积运算，支持 padding、stride、dilation、group。
//
// 输入:
//   x[N,C,H,W]             — 输入特征图
//   weight[M,C/g,kH,kW]    — 卷积核
//   bias[M] (可选)          — 输出通道偏置
//
// 属性:
//   kernel_shape (list[int]): 卷积核大小 [kH, kW]
//   strides (list[int], 默认 [1,1]): 步长
//   pads (list[int], 默认 [0,0,0,0]): 填充 [top, left, bottom, right]
//   dilations (list[int], 默认 [1,1]): 膨胀率
//   group (int, 默认 1): 分组卷积组数
//   auto_pad (string, 默认 "NOTSET"): 自动 padding 模式
//
// 计算步骤:
//   1. 解析属性，处理 auto_pad 计算实际 padding
//   2. 计算输出空间尺寸：oH = (H + pad_top + pad_bottom - dkH) / sH + 1
//   3. 六重循环：n → m → oh → ow → (c/g) → kh → kw
//      对每个输出位置累加输入与卷积核的乘积
//   4. 加偏置（如有）
//
// 示例:
//   x shape=[1,1,5,5], weight shape=[1,1,3,3], strides=[1,1], pads=[0,0,0,0]
//   输出 shape=[1,1,3,3]  (oH = (5-3)/1 + 1 = 3)
//
// 示例 (带 padding):
//   x shape=[1,1,3,3], weight shape=[1,1,3,3], strides=[1,1], pads=[1,1,1,1]
//   输出 shape=[1,1,3,3]  (oH = (3+2-3)/1 + 1 = 3)
#pragma once

#include "ops/operator.h"

namespace onnx_runner {

class Conv : public Operator
{
public:
    std::string_view OpType() const override { return "Conv"; }
    bool Compute(std::vector<Tensor const*> const& inputs,
                 std::vector<Tensor*> const& outputs,
                 Node const& node) override;
};

}  // namespace onnx_runner
