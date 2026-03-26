// CPU ReduceMean 算子。
//
// 沿指定 axes 计算算术平均值。
// opset < 18: axes 从属性读取；opset >= 18: axes 从可选第二个输入读取。
//
// 输入:
//   data (float32)
//   axes (int64, 可选, opset>=18): 规约维度列表
//
// 属性:
//   axes (list[int], 可选, opset<18): 规约维度。缺省时规约所有维度。
//   keepdims (int, 默认 1): 是否保留被规约的维度为 size=1。
//
// 计算步骤:
//   1. 读取 axes（从输入或属性），规范化负索引
//   2. 标记哪些维度被规约，计算输出 shape（被规约维度根据 keepdims 决定保留为 1 或移除）
//   3. 初始化输出为全 0
//   4. 遍历输入每个元素：将 flat index 展开为坐标，跳过规约维度得到输出 flat index，
//      累加到输出对应位置
//   5. 将输出每个元素除以规约元素数 (reduce_count = 各规约维度大小的乘积)
//
// 示例 (单轴, keepdims=1):
//   输入 = [[1, 2, 3],
//           [4, 5, 6]]  shape=[2,3], axes=[1]
//   每行求均值: [2.0, 5.0]
//   输出 = [[2.0], [5.0]]  shape=[2,1]  (保留列维度为 1)
//
// 示例 (单轴, keepdims=0):
//   同上输入, axes=[1], keepdims=0
//   输出 = [2.0, 5.0]  shape=[2]  (列维度被移除)
//
// 示例 (多轴):
//   输入 shape=[2,3,4], axes=[0,2]
//   规约 dim0(size=2) 和 dim2(size=4), reduce_count=8
//   输出 shape=[1,3,1] (keepdims=1) 或 [3] (keepdims=0)
//
// 示例 (全规约):
//   输入 = [[1, 2], [3, 4]]  shape=[2,2], axes 缺省
//   全部求均值 = (1+2+3+4)/4 = 2.5
//   输出 = [[2.5]]  shape=[1,1]  (keepdims=1)
#pragma once

#include "ops/operator.h"

namespace onnx_runner {

class ReduceMean : public Operator
{
public:
    std::string_view OpType() const override { return "ReduceMean"; }
    bool Compute(std::vector<Tensor const*> const& inputs,
                 std::vector<Tensor*> const& outputs,
                 Node const& node) override;
};

}  // namespace onnx_runner
