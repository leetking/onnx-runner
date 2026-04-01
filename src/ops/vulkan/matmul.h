// Vulkan MatMul 算子。
//
// GPU 加速的矩阵乘法，使用 tiled shared-memory compute shader。
// 支持与 CPU MatMul 相同的完整 ONNX 语义：2D、batch N-D、1D 向量乘。
#pragma once

#include "ops/operator.h"

namespace onnx_runner {

class VulkanMatMul : public Operator
{
public:
    std::string_view OpType() const override { return "MatMul"; }
    bool Compute(std::vector<Tensor const*> const& inputs,
                 std::vector<Tensor*> const& outputs,
                 Node const& node) override;
};

}  // namespace onnx_runner
