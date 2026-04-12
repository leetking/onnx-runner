// CPU Gemm （GEneral Matrix to Matrix Multiplication）算子。
//
// 通用矩阵乘加: Y = alpha * A' * B' + beta * C
// 其中 A' = transA ? A^T : A,  B' = transB ? B^T : B
//
// 输入:
//   A (2D 矩阵)
//   B (2D 矩阵)
//   C (可选，支持 unidirectional broadcast 到输出 shape)
//
// 属性:
//   alpha (float, 默认 1.0): 乘法缩放因子
//   beta (float, 默认 1.0): 偏置缩放因子
//   transA (int, 默认 0): 是否转置 A
//   transB (int, 默认 0): 是否转置 B
//
// 计算步骤:
//   1. 根据 transA/transB 确定有效 shape：A'[M,K], B'[K,N]
//   2. 校验内维度 K 一致
//   3. 分配输出 [M,N]
//   4. 计算矩阵乘 alpha * A' * B'（朴素三重循环 or ikj 优化）
//   5. 若有 C，将 beta * C broadcast 加到输出每个元素
//
// 示例 (基础):
//   A = [[1,2,3],[4,5,6]]  shape=[2,3]
//   B = [[1,0],[0,1],[1,1]]  shape=[3,2]
//   alpha=1, beta=0, 无 C
//   output = [[4,5],[10,11]]  shape=[2,4]  (标准矩阵乘)
//
// 示例 (带 transB 和偏置):
//   A shape=[2,3], B shape=[4,3] (transB=1 → B' shape=[3,4])
//   C = [1,2,3,4]  shape=[4]  (broadcast 到每行)
//   alpha=1, beta=1
//   output shape=[2,4]  (A * B^T + C)
#include "ops/cpu/gemm.h"

#include "spdlog/spdlog.h"

#include "onnx/graph.h"
#include "ops/cpu/compute_helpers.h"
#include "ops/op_helpers.h"
#include "ops/op_registry.h"
#include "tensor/tensor.h"

namespace onnx_runner {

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

    float const alpha  = GetAttr(node, "alpha", 1.0f);
    float const beta   = GetAttr(node, "beta", 1.0f);
    int64_t const trans_a = GetAttr<int64_t>(node, "transA", 0);
    int64_t const trans_b = GetAttr<int64_t>(node, "transB", 0);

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

    // 加 C（支持 [M, N] 或 [N] broadcast）
    if (c != nullptr && beta != 0.0f) {
        float const* c_data = c->Data<float>();
        int64_t const c_elems = c->NumElements();
        int64_t b = 0;
        for (int64_t i = 0; i < m; ++i) {
            #pragma omp simd
            for (int64_t j = 0; j < n; ++j) {
                out_data[i * n + j] = beta * c_data[b+j];
            }
            b += (c_elems == n ? 0 : n);
        }
    }

    // 转置分支外提，避免内层循环判断。
    // tiling: jj → kk → i（外层固定 B 的 tile 常驻 L2，所有 i 行复用）
    // A 原始 shape: transA ? [K, M] : [M, K]
    // B 原始 shape: transB ? [N, K] : [K, N]
    // A[i,p] 逻辑索引:  transA ? a[p * m + i] : a[i * k + p]
    // B[p,j] 逻辑索引:  transB ? b[j * k + p] : b[p * n + j]

    // OMP: 按计算量决定线程数，在 m 维度并行（各行写 C 的不同区域，无竞争）
    int const num_threads = ComputeNumThreads(2 * m * k * n);
    int64_t const tile_size = ComputeTileSize(1);

    // NN ikj 核心：A[rows, inner] × B[inner, cols]，结果累加到 dst[rows, cols]
    // 调用者保证 dst 已初始化（零或 beta*C）
    auto nn_kernel = [&](float const* A, int64_t rows, int64_t inner, int64_t cols,
                         float const* B, float scale, float* dst) {
        int64_t const rpt = std::max(rows / num_threads, int64_t{1});
        bool const need_tile = (rpt * inner + inner * cols) > tile_size * tile_size;
        if (!need_tile) {
            #pragma omp parallel for schedule(static) num_threads(num_threads) if(num_threads > 1)
            for (int64_t i = 0; i < rows; ++i) {
                float const* l_row = A + i * inner;
                float* d_row = dst + i * cols;
                for (int64_t p = 0; p < inner; ++p) {
                    float t = scale * l_row[p];
                    float const* r_row = B + p * cols;
                    #pragma omp simd
                    for (int64_t j = 0; j < cols; ++j) {
                        d_row[j] += t * r_row[j];
                    }
                }
            }
        } else {
            #pragma omp parallel for schedule(static) num_threads(num_threads) if(num_threads > 1)
            for (int64_t i = 0; i < rows; ++i) {
                float const* l_row = A + i * inner;
                float* d_row = dst + i * cols;
                for (int64_t jj = 0; jj < cols; jj += tile_size) {
                    int64_t const j_end = std::min(jj + tile_size, cols);
                    for (int64_t kk = 0; kk < inner; kk += tile_size) {
                        int64_t const k_end = std::min(kk + tile_size, inner);
                        for (int64_t p = kk; p < k_end; ++p) {
                            float t = scale * l_row[p];
                            float const* r_row = B + p * cols;
                            #pragma omp simd
                            for (int64_t j = jj; j < j_end; ++j) {
                                d_row[j] += t * r_row[j];
                            }
                        }
                    }
                }
            }
        }
    };

    if (!trans_a && !trans_b) {
        // A[M,K] × B[K,N] — 标准 NN
        nn_kernel(a_data, m, k, n, b_data, alpha, out_data);
    } else if (trans_a && !trans_b) {
        // A 存储为 [K,M]，转置为 A'[M,K] 后复用 NN 核心
        std::vector<float> a_t(m * k);
        for (int64_t p = 0; p < k; ++p) {
            for (int64_t i = 0; i < m; ++i) {
                a_t[i * k + p] = a_data[p * m + i];
            }
        }
        nn_kernel(a_t.data(), m, k, n, b_data, alpha, out_data);
    } else if (!trans_a && trans_b) {
        // A: a[i*k+p] 行连续, B 存储为 [N, K]: b[j*k+p]
        // 内积模式：每次内层访问 A 一行 + B 一行，工作集很小，不需要 tiling
        #pragma omp parallel for schedule(static) num_threads(num_threads) if(num_threads > 1)
        for (int64_t i = 0; i < m; ++i) {
            float const* a_row = a_data + i * k;
            float* c_row = out_data + i * n;
            for (int64_t j = 0; j < n; ++j) {
                float sum = 0.0f;
                float const* b_row = b_data + j * k;
                #pragma omp simd reduction(+:sum)
                for (int64_t p = 0; p < k; ++p) {
                    sum += a_row[p] * b_row[p];
                }
                c_row[j] += alpha * sum;
            }
        }
    } else {
        // transA && transB: A^T * B^T = (B * A)^T
        // B 存储为 [N,K]，A 存储为 [K,M] — 恰好是 NN 布局
        // 先算 D[N,M] = B[N,K] × A[K,M]，再转置写回 out[M,N]
        std::vector<float> d_buf(n * m, 0.0f);
        nn_kernel(b_data, n, k, m, a_data, alpha, d_buf.data());

        // 转置 D[N,M] → out[M,N]
        #pragma omp parallel for schedule(static) num_threads(num_threads) if(num_threads > 1)
        for (int64_t i = 0; i < m; ++i) {
            float* c_row = out_data + i * n;
            for (int64_t j = 0; j < n; ++j) {
                c_row[j] += d_buf[j * m + i];
            }
        }
    }

    *outputs[0] = std::move(result);
    return true;
}

REGISTER_OP(Gemm);

}  // namespace onnx_runner
