// CPU MatMul 算子实现。
// MatMul: 矩阵乘法，支持 2D×2D。
#include "ops/cpu/matmul.h"

#include "fmt/core.h"

#include "onnx/graph.h"
#include "ops/op_registry.h"
#include "tensor/tensor.h"

namespace onnx_runner {

bool MatMul::Compute(std::vector<Tensor const*> const& inputs,
                     std::vector<Tensor*> const& outputs,
                     Node const& /*node*/)
{
    if (inputs.size() != 2 || outputs.size() != 1) {
        fmt::print(stderr, "MatMul: expected 2 inputs and 1 output\n");
        return false;
    }

    auto const* a = inputs[0];
    auto const* b = inputs[1];

    if (a->GetDataType() != DataType::kFloat32 || b->GetDataType() != DataType::kFloat32) {
        fmt::print(stderr, "MatMul: only float32 supported\n");
        return false;
    }
    if (a->Rank() != 2 || b->Rank() != 2) {
        fmt::print(stderr, "MatMul: only 2D matrices supported\n");
        return false;
    }

    auto const& a_shape = a->GetShape();
    auto const& b_shape = b->GetShape();
    int64_t const m = a_shape[0];
    int64_t const k = a_shape[1];
    int64_t const n = b_shape[1];

    if (k != b_shape[0]) {
        fmt::print(stderr, "MatMul: inner dimensions mismatch: {} vs {}\n", k, b_shape[0]);
        return false;
    }

    Shape out_shape = {m, n};
    Tensor result(out_shape, DataType::kFloat32);

    float const* a_data = a->Data<float>();
    float const* b_data = b->Data<float>();
    float* out_data = result.Data<float>();

    // 朴素矩阵乘：C[i,j] = sum_p A[i,p] * B[p,j]
    for (int64_t i = 0; i < m; ++i) {
        for (int64_t j = 0; j < n; ++j) {
            float sum = 0.0f;
            for (int64_t p = 0; p < k; ++p) {
                sum += a_data[i * k + p] * b_data[p * n + j];
            }
            out_data[i * n + j] = sum;
        }
    }

    *outputs[0] = std::move(result);
    return true;
}

}  // namespace onnx_runner

REGISTER_OP(onnx_runner::MatMul);
