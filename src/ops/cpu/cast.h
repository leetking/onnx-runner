// CPU Cast 算子。
//
// 将输入张量的每个元素从源数据类型转换为目标数据类型（通过 static_cast）。
// 支持 float32, double, int32, int64, int8, uint8, bool 之间的相互转换。
//
// 属性:
//   to (int, 必需): 目标 ONNX DataType 枚举值 (1=float32, 6=int32, 7=int64, 9=bool, 11=double ...)
//
// 计算步骤:
//   1. 读取 `to` 属性，映射为内部 DataType 枚举
//   2. 若源和目标类型相同，直接 clone 返回
//   3. 否则按 (src_dtype, dst_dtype) 双重分派，逐元素 static_cast 转换
//
// 示例 (float → int64):
//   输入  [1.5, 2.7, -0.3]  dtype=float32, to=7
//   输出  [1, 2, 0]          dtype=int64  (截断取整)
//
// 示例 (int64 → bool):
//   输入  [0, 5, -1, 0]  dtype=int64, to=9
//   输出  [0, 1, 1, 0]    dtype=bool  (非零为 true)
//
// 示例 (float → double):
//   输入  [3.14]  dtype=float32, to=11
//   输出  [3.14]  dtype=float64  (精度提升)
#pragma once

#include "ops/operator.h"

namespace onnx_runner {

class Cast : public Operator
{
public:
    std::string_view OpType() const override { return "Cast"; }
    bool Compute(std::vector<Tensor const*> const& inputs,
                 std::vector<Tensor*> const& outputs,
                 Node const& node) override;
};

}  // namespace onnx_runner
