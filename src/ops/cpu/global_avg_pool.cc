// CPU GlobalAveragePool 算子。
// 对每个 (N, C) 的所有 spatial 元素求均值，输出 [N, C, 1, 1]。
#include "ops/cpu/global_avg_pool.h"

#include "spdlog/spdlog.h"

#include "onnx/graph.h"
#include "ops/op_registry.h"
#include "tensor/tensor.h"

namespace onnx_runner {

bool GlobalAveragePool::Compute(std::vector<Tensor const*> const& inputs,
                                std::vector<Tensor*> const& outputs,
                                Node const& /*node*/)
{
    if (inputs.size() != 1 || outputs.empty()) {
        spdlog::error("GlobalAveragePool: expected 1 input and at least 1 output");
        return false;
    }

    auto const* x = inputs[0];
    if (x->GetDataType() != DataType::kFloat32) {
        spdlog::error("GlobalAveragePool: only float32 supported");
        return false;
    }
    if (x->Rank() < 2) {
        spdlog::error("GlobalAveragePool: input rank must be >= 2");
        return false;
    }

    auto const& x_shape = x->GetShape();
    int64_t const n = x_shape[0];
    int64_t const c = x_shape[1];

    int64_t spatial = 1;
    for (int i = 2; i < x->Rank(); ++i) spatial *= x_shape[i];

    // 输出形状：[N, C, 1, 1]（保留 rank）
    Shape out_shape(x->Rank(), 1);
    out_shape[0] = n;
    out_shape[1] = c;

    Tensor result(out_shape, DataType::kFloat32);
    float const* x_data = x->Data<float>();
    float* out_data = result.Data<float>();

    for (int64_t ni = 0; ni < n; ++ni) {
        for (int64_t ci = 0; ci < c; ++ci) {
            float sum = 0.0f;
            int64_t const base = (ni * c + ci) * spatial;
            for (int64_t s = 0; s < spatial; ++s) {
                sum += x_data[base + s];
            }
            out_data[ni * c + ci] = sum / static_cast<float>(spatial);
        }
    }

    *outputs[0] = std::move(result);
    return true;
}

REGISTER_OP(GlobalAveragePool);

}  // namespace onnx_runner
