// CPU Gemm 算子。
// Y = alpha * op(A) * op(B) + beta * C
// op(X) = X^T if transX=1, else X（默认不转置）。
// C 可选，支持 [M, N] 或 [N]（broadcast）。
#include "ops/cpu/gemm.h"

#include "spdlog/spdlog.h"

#include "onnx/graph.h"
#include "ops/op_registry.h"
#include "tensor/tensor.h"

namespace onnx_runner {

namespace {

float GetFloatAttr(Node const& node, std::string const& name, float default_val)
{
    if (!node.attributes.contains(name)) return default_val;
    return node.attributes.at(name).f();
}

int64_t GetIntAttr(Node const& node, std::string const& name, int64_t default_val)
{
    if (!node.attributes.contains(name)) return default_val;
    return node.attributes.at(name).i();
}

}  // namespace

bool Gemm::Compute(std::vector<Tensor const*> const& inputs,
                   std::vector<Tensor*> const& outputs,
                   Node const& node)
{
    if (inputs.size() < 2 || outputs.empty()) {
        spdlog::error("Gemm: expected at least 2 inputs and 1 output");
        return false;
    }

    auto const* a = inputs[0];
    auto const* b = inputs[1];
    Tensor const* c = (inputs.size() >= 3) ? inputs[2] : nullptr;

    if (a->GetDataType() != DataType::kFloat32 || b->GetDataType() != DataType::kFloat32) {
        spdlog::error("Gemm: only float32 supported");
        return false;
    }
    if (a->Rank() != 2 || b->Rank() != 2) {
        spdlog::error("Gemm: A and B must be 2D tensors");
        return false;
    }

    float const alpha  = GetFloatAttr(node, "alpha", 1.0f);
    float const beta   = GetFloatAttr(node, "beta", 1.0f);
    int64_t const trans_a = GetIntAttr(node, "transA", 0);
    int64_t const trans_b = GetIntAttr(node, "transB", 0);

    auto const& a_shape = a->GetShape();
    auto const& b_shape = b->GetShape();

    int64_t const m = trans_a ? a_shape[1] : a_shape[0];
    int64_t const k = trans_a ? a_shape[0] : a_shape[1];
    int64_t const k2 = trans_b ? b_shape[1] : b_shape[0];
    int64_t const n = trans_b ? b_shape[0] : b_shape[1];

    if (k != k2) {
        spdlog::error("Gemm: inner dimensions mismatch: {} vs {}", k, k2);
        return false;
    }

    float const* a_data = a->Data<float>();
    float const* b_data = b->Data<float>();

    Tensor result({m, n}, DataType::kFloat32);
    float* out_data = result.Data<float>();

    for (int64_t mi = 0; mi < m; ++mi) {
        for (int64_t ni = 0; ni < n; ++ni) {
            float sum = 0.0f;
            for (int64_t ki = 0; ki < k; ++ki) {
                float const av = trans_a ? a_data[ki * m + mi] : a_data[mi * k + ki];
                float const bv = trans_b ? b_data[ni * k + ki] : b_data[ki * n + ni];
                sum += av * bv;
            }
            out_data[mi * n + ni] = alpha * sum;
        }
    }

    // 加 C（支持 [M, N] 或 [N] broadcast）
    if (c != nullptr && beta != 0.0f) {
        float const* c_data = c->Data<float>();
        int64_t const c_elems = c->NumElements();
        for (int64_t mi = 0; mi < m; ++mi) {
            for (int64_t ni = 0; ni < n; ++ni) {
                float const cv = c_elems == n ? c_data[ni] : c_data[mi * n + ni];
                out_data[mi * n + ni] += beta * cv;
            }
        }
    }

    *outputs[0] = std::move(result);
    return true;
}

REGISTER_OP(Gemm);

}  // namespace onnx_runner
