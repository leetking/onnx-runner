// CPU 算术算子：Add, Sub, Mul, Div, Pow，支持 numpy broadcast。
// 支持 float32, int32, int64, double。两个输入 dtype 须一致。
//
// 计算步骤:
//   1. 校验两个输入 dtype 一致
//   2. 对两个输入 shape 执行 numpy broadcast，得到输出 shape
//   3. 若两个输入 shape 相同，逐元素直接运算（快速路径）
//   4. 否则，遍历输出每个 flat index，展开为多维坐标 coords，
//      将 coords 分别 broadcast 回两个输入的 flat index（size=1 的维度坐标映射为 0），
//      取对应元素做运算
//
// 示例 (Add, 同 shape):
//   A = [1, 2, 3]    shape=[3]
//   B = [10, 20, 30]  shape=[3]
//   output = [11, 22, 33]
//
// 示例 (Add, broadcast):
//   A = [[1, 2], [3, 4]]  shape=[2,2]
//   B = [10, 20]           shape=[2]
//   broadcast 后 B 视为 [[10,20],[10,20]]
//   output = [[11, 22], [13, 24]]  shape=[2,2]
//
// 示例 (Sub, 标量 broadcast):
//   A = [[5, 10], [15, 20]]  shape=[2,2]
//   B = 3                    shape=[]
//   output = [[2, 7], [12, 17]]
//
// 示例 (Pow):
//   A = [2.0, 3.0, 4.0]  shape=[3]
//   B = [3.0, 2.0, 0.5]  shape=[3]
//   output = [8.0, 9.0, 2.0]  (2^3, 3^2, 4^0.5)
#pragma once

#include "ops/operator.h"

namespace onnx_runner {

class Add : public Operator
{
public:
    std::string_view OpType() const override { return "Add"; }
    bool Compute(std::vector<Tensor const*> const& inputs,
                 std::vector<Tensor*> const& outputs,
                 Node const& node) override;
};

class Sub : public Operator
{
public:
    std::string_view OpType() const override { return "Sub"; }
    bool Compute(std::vector<Tensor const*> const& inputs,
                 std::vector<Tensor*> const& outputs,
                 Node const& node) override;
};

class Mul : public Operator
{
public:
    std::string_view OpType() const override { return "Mul"; }
    bool Compute(std::vector<Tensor const*> const& inputs,
                 std::vector<Tensor*> const& outputs,
                 Node const& node) override;
};

class Div : public Operator
{
public:
    std::string_view OpType() const override { return "Div"; }
    bool Compute(std::vector<Tensor const*> const& inputs,
                 std::vector<Tensor*> const& outputs,
                 Node const& node) override;
};

class Pow : public Operator
{
public:
    std::string_view OpType() const override { return "Pow"; }
    bool Compute(std::vector<Tensor const*> const& inputs,
                 std::vector<Tensor*> const& outputs,
                 Node const& node) override;
};

}  // namespace onnx_runner
