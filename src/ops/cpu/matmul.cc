// CPU MatMul 算子实现。
// 支持 ONNX MatMul 的完整语义：
//   - 2D × 2D: 普通矩阵乘
//   - N-D × N-D: batch 矩阵乘，batch 维度支持 numpy broadcast
//   - 1D × 2D: 向量左乘矩阵 (1D 视为行向量，结果去掉前导维度)
//   - 2D × 1D: 矩阵右乘向量 (1D 视为列向量，结果去掉末尾维度)
//   - 1D × 1D: 内积，输出标量
//
// 示例（batch matmul）:
//   A shape=[2,3,4], B shape=[2,4,5]
//   对 batch dim 2，各做 [3,4]×[4,5] = [3,5]
//   输出 shape=[2,3,5]
//
// 示例（broadcast batch）:
//   A shape=[1,12,64,64], B shape=[1,12,64,64]
//   输出 shape=[1,12,64,64]
//
//   A shape=[12,64,64], B shape=[1,12,64,64]
//   A broadcast 为 [1,12,64,64]
//   输出 shape=[1,12,64,64]
#include "ops/cpu/matmul.h"

#include "spdlog/spdlog.h"

#include "onnx/graph.h"
#include "ops/cpu/compute_helpers.h"
#include "ops/op_registry.h"
#include "tensor/tensor.h"

namespace onnx_runner {

bool MatMul::Compute(std::vector<Tensor const*> const& inputs,
                     std::vector<Tensor*> const& outputs,
                     Node const& /*node*/)
{
    if (inputs.size() != 2 || outputs.size() != 1) {
        spdlog::error("MatMul: expected 2 inputs and 1 output");
        return false;
    }

    auto const* a = inputs[0];
    auto const* b = inputs[1];

    if (a->GetDataType() != DataType::kFloat32 || b->GetDataType() != DataType::kFloat32) {
        spdlog::error("MatMul: only float32 supported");
        return false;
    }

    auto a_shape = a->GetShape();
    auto b_shape = b->GetShape();
    int const a_rank = static_cast<int>(a_shape.size());
    int const b_rank = static_cast<int>(b_shape.size());

    // 记录是否需要在最终输出中去掉维度（1D 输入的特殊处理）
    bool squeeze_front = false;  // A 是 1D
    bool squeeze_back = false;   // B 是 1D

    // 1D 输入：临时提升为 2D
    if (a_rank == 1) {
        squeeze_front = true;
        a_shape.insert(a_shape.begin(), 1);  // [K] → [1, K]
    }
    if (b_rank == 1) {
        squeeze_back = true;
        b_shape.push_back(1);  // [K] → [K, 1]
    }

    int const a_nd = static_cast<int>(a_shape.size());
    int const b_nd = static_cast<int>(b_shape.size());

    // 矩阵维度：最后两维
    int64_t const m = a_shape[a_nd - 2];
    int64_t const k = a_shape[a_nd - 1];
    int64_t const n = b_shape[b_nd - 1];

    if (k != b_shape[b_nd - 2]) {
        spdlog::error("MatMul: inner dimensions mismatch: {} vs {}", k, b_shape[b_nd - 2]);
        return false;
    }

    // 提取 batch 维度并 broadcast
    Shape a_batch(a_shape.begin(), a_shape.end() - 2);
    Shape b_batch(b_shape.begin(), b_shape.end() - 2);

    auto bc = BroadcastShape(a_batch, b_batch);
    if (!bc) {
        spdlog::error("MatMul: batch dimensions not broadcastable");
        return false;
    }
    Shape out_batch = *bc;

    // 构建输出 shape
    Shape out_shape = out_batch;
    out_shape.push_back(m);
    out_shape.push_back(n);

    Tensor result(out_shape, DataType::kFloat32);
    float const* a_data = a->Data<float>();
    float const* b_data = b->Data<float>();
    float* out_data = result.Data<float>();

    int64_t const mat_a_size = m * k;
    int64_t const mat_b_size = k * n;
    int64_t const mat_c_size = m * n;

    int64_t const batch_count = ShapeNumElements(out_batch);

    auto a_batch_strides = ComputeStrides(a_batch);
    auto b_batch_strides = ComputeStrides(b_batch);
    auto out_batch_strides = ComputeStrides(out_batch);

    // 预计算每个 batch 的 A、B 偏移（处理 broadcast）
    std::vector<int64_t> a_offsets(batch_count);
    std::vector<int64_t> b_offsets(batch_count);
    int const a_batch_rank = static_cast<int>(a_batch.size());
    int const b_batch_rank = static_cast<int>(b_batch.size());
    int const batch_rank = static_cast<int>(out_batch.size());
    int const a_boff = batch_rank - a_batch_rank;
    int const b_boff = batch_rank - b_batch_rank;
    for (int64_t batch = 0; batch < batch_count; ++batch) {
        int64_t a_offset = 0;
        int64_t b_offset = 0;
        int64_t rem = batch;

        for (int d = 0; d < batch_rank; ++d) {
            int64_t coord = rem / out_batch_strides[d];
            rem -= coord * out_batch_strides[d];

            int const ad = d - a_boff;
            if (ad >= 0) {
                int64_t ac = (a_batch[ad] == 1) ? 0 : coord;
                a_offset += ac * a_batch_strides[ad];
            }
            int const bd = d - b_boff;
            if (bd >= 0) {
                int64_t bc = (b_batch[bd] == 1) ? 0 : coord;
                b_offset += bc * b_batch_strides[bd];
            }
        }

        a_offsets[batch] = a_offset * mat_a_size;
        b_offsets[batch] = b_offset * mat_b_size;
    }

    // 当3个矩阵工作集不能放到 L2 缓存时，需要分块
    // batch 并行：A tile + B tile + C tile = 3 个 T×T 子块
    int64_t const tile_size = ComputeTileSize();
    int64_t tot_flops = batch_count * 2 * m * k * n;
    int num_threads = ComputeNumThreads(tot_flops);

    if (m * k + k * n + m * n <= tile_size * tile_size) {
        #pragma omp parallel for schedule(static) num_threads(num_threads) if (num_threads > 1)
        for (int64_t batch = 0; batch < batch_count; ++batch) {
            float const* a_ptr = a_data + a_offsets[batch];
            float const* b_ptr = b_data + b_offsets[batch];
            float* c_ptr = out_data + batch * mat_c_size;
            for (int i = 0; i < m; ++i) {
                for (int p = 0; p < k; ++p) {
                    float t = a_ptr[i * k + p];
                    #pragma omp simd
                    for (int j = 0; j < n; ++j) {
                        c_ptr[i * n + j] += t * b_ptr[p * n + j];
                    }
                }
            }
        }
    } else {
        #pragma omp parallel for schedule(static) num_threads(num_threads) if (num_threads > 1)
        for (int64_t batch = 0; batch < batch_count; ++batch) {
            float const* a_ptr = a_data + a_offsets[batch];
            float const* b_ptr = b_data + b_offsets[batch];
            float* c_ptr = out_data + batch * mat_c_size;
            // note: jj-kk-ii
            for (int64_t jj = 0; jj < n; jj += tile_size) {
                for (int64_t kk = 0; kk < k; kk += tile_size) {
                    for (int64_t ii = 0; ii < m; ii += tile_size) {
                        auto i_end = std::min(ii + tile_size, m);
                        auto k_end = std::min(kk + tile_size, k);
                        auto j_end = std::min(jj + tile_size, n);
                        // i-k-j
                        for (int64_t i = ii; i < i_end; ++i) {
                            auto const* a_row = a_ptr + i * k;
                            auto* c_row = c_ptr + i * n;
                            for (int64_t p = kk; p < k_end; ++p) {
                                auto t = a_row[p];
                                auto const* b_row = b_ptr + p * n;
                                #pragma omp simd
                                for (int64_t j = jj; j < j_end; ++j) {
                                    c_row[j] += t * b_row[j];
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // 如果原始输入是 1D，去掉对应维度
    if (squeeze_front || squeeze_back) {
        Shape final_shape = out_batch;
        if (!squeeze_front) final_shape.push_back(m);
        if (!squeeze_back) final_shape.push_back(n);
        if (final_shape.empty()) final_shape.push_back(1);  // 标量 → [1]
        result.Reshape(std::move(final_shape));
    }

    *outputs[0] = std::move(result);
    return true;
}

}  // namespace onnx_runner

REGISTER_OP(onnx_runner::MatMul);
