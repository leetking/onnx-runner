// CPU MatMulInteger 算子实现。
//
// 整数矩阵乘法，用于量化推理。在 int 域完成乘法，避免反量化到 float 的精度和性能损失。
// 公式: Y[int32] = (A - a_zero_point) * (B - b_zero_point)
//
// 输入:
//   A             (T1)          左矩阵，T1 = uint8 | int8
//   B             (T2)          右矩阵，T2 = uint8 | int8
//   a_zero_point  (T1, 可选)    A 的零点偏移（标量），缺省为 0
//   b_zero_point  (T2, 可选)    B 的零点偏移（标量），缺省为 0
//
// 输出:
//   Y             (int32)       结果矩阵，累加用 int32 防溢出
//
// 语义与 MatMul 完全一致（batch broadcast、1D 提升），仅内核为整数运算:
//   - 2D × 2D: (A-azp)[M,K] × (B-bzp)[K,N] → Y[M,N]
//   - N-D × N-D: batch 维度 numpy broadcast
//   - 1D × 2D / 2D × 1D: 向量左/右乘，结果去掉对应维度
//
// 典型量化推理流水线:
//   DynamicQuantizeLinear(float_input) → (uint8, scale_a, zp_a)
//   MatMulInteger(uint8_input, int8_weight, zp_a, zp_b) → int32
//   DequantizeLinear(int32, scale_a * scale_b) → float_output
//
// 示例 (2D, uint8):
//   A = [[1, 2],     a_zero_point = 0
//        [3, 4]]
//   B = [[5, 6],     b_zero_point = 0
//        [7, 8]]
//   Y = [[1*5+2*7, 1*6+2*8],   = [[19, 22],
//        [3*5+4*7, 3*6+4*8]]      [43, 50]]
//
// 示例 (带 zero_point):
//   A = [[128, 130]]  a_zero_point = 128
//   B = [[1],         b_zero_point = 0
//        [2]]
//   Y = [[(128-128)*1 + (130-128)*2]] = [[4]]
#include "ops/cpu/quant/matmul_integer.h"

#include <cstdint>
#include <vector>

#include "spdlog/spdlog.h"

#include "onnx/graph.h"
#include "ops/op_registry.h"
#include "tensor/tensor.h"

namespace onnx_runner {

namespace {

// 读取标量 zero_point，支持 uint8/int8。不存在时返回 0。
int32_t ReadZeroPoint(Tensor const* zp)
{
    if (!zp) return 0;
    if (zp->GetDataType() == DataType::kUint8) return zp->Data<uint8_t>()[0];
    if (zp->GetDataType() == DataType::kInt8) return zp->Data<int8_t>()[0];
    return 0;
}

// 整数矩阵乘内核，A/B 独立模板化以支持 uint8×int8 等混合类型。
// 所有元素先提升到 int32 再减去 zero_point，避免类型转换歧义。
template <typename TA, typename TB>
void GemmInt(TA const* a, TB const* b, int32_t* c,
             int64_t m, int64_t k, int64_t n,
             int32_t a_zp, int32_t b_zp)
{
    for (int64_t i = 0; i < m; ++i) {
        for (int64_t p = 0; p < k; ++p) {
            int32_t a_val = static_cast<int32_t>(a[i * k + p]) - a_zp;
            #pragma omp simd
            for (int64_t j = 0; j < n; ++j) {
                c[i * n + j] += a_val * (static_cast<int32_t>(b[p * n + j]) - b_zp);
            }
        }
    }
}

}  // namespace

bool MatMulInteger::Compute(std::vector<Tensor const*> const& inputs,
                            std::vector<Tensor*> const& outputs,
                            Node const& /*node*/)
{
    if (inputs.size() < 2 || inputs.size() > 4 || outputs.size() != 1) {
        spdlog::error("MatMulInteger: expected 2-4 inputs and 1 output");
        return false;
    }

    auto const* a = inputs[0];
    auto const* b = inputs[1];
    auto const* a_zp_tensor = (inputs.size() >= 3) ? inputs[2] : nullptr;
    auto const* b_zp_tensor = (inputs.size() >= 4) ? inputs[3] : nullptr;

    bool a_is_u8 = (a->GetDataType() == DataType::kUint8);
    bool a_is_i8 = (a->GetDataType() == DataType::kInt8);
    bool b_is_u8 = (b->GetDataType() == DataType::kUint8);
    bool b_is_i8 = (b->GetDataType() == DataType::kInt8);
    if ((!a_is_u8 && !a_is_i8) || (!b_is_u8 && !b_is_i8)) {
        spdlog::error("MatMulInteger: A/B must be uint8 or int8");
        return false;
    }

    int32_t a_zp = ReadZeroPoint(a_zp_tensor);
    int32_t b_zp = ReadZeroPoint(b_zp_tensor);

    auto a_shape = a->GetShape();
    auto b_shape = b->GetShape();

    // 1D 输入提升为 2D
    bool squeeze_front = false;
    bool squeeze_back = false;
    if (a_shape.size() == 1) {
        squeeze_front = true;
        a_shape.insert(a_shape.begin(), 1);
    }
    if (b_shape.size() == 1) {
        squeeze_back = true;
        b_shape.push_back(1);
    }

    int const a_nd = static_cast<int>(a_shape.size());
    int const b_nd = static_cast<int>(b_shape.size());

    int64_t const m = a_shape[a_nd - 2];
    int64_t const k = a_shape[a_nd - 1];
    int64_t const n = b_shape[b_nd - 1];

    if (k != b_shape[b_nd - 2]) {
        spdlog::error("MatMulInteger: inner dimensions mismatch: {} vs {}", k, b_shape[b_nd - 2]);
        return false;
    }

    // Batch broadcast
    Shape a_batch(a_shape.begin(), a_shape.end() - 2);
    Shape b_batch(b_shape.begin(), b_shape.end() - 2);

    auto bc_shape = BroadcastShape(a_batch, b_batch);
    if (!bc_shape) {
        spdlog::error("MatMulInteger: batch dimensions not broadcastable");
        return false;
    }
    Shape out_batch = *bc_shape;

    Shape out_shape = out_batch;
    out_shape.push_back(m);
    out_shape.push_back(n);

    Tensor result(out_shape, DataType::kInt32);
    int32_t* out_data = result.Data<int32_t>();

    int64_t const mat_a_size = m * k;
    int64_t const mat_b_size = k * n;
    int64_t const mat_c_size = m * n;
    int64_t const batch_count = ShapeNumElements(out_batch);

    // 预计算每个 batch 的 A、B 偏移（处理 broadcast）
    auto a_batch_strides = ComputeStrides(a_batch);
    auto b_batch_strides = ComputeStrides(b_batch);
    auto out_batch_strides = ComputeStrides(out_batch);

    std::vector<int64_t> a_offsets(batch_count);
    std::vector<int64_t> b_offsets(batch_count);
    int const batch_rank = static_cast<int>(out_batch.size());
    int const a_boff = batch_rank - static_cast<int>(a_batch.size());
    int const b_boff = batch_rank - static_cast<int>(b_batch.size());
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
                int64_t bcoord = (b_batch[bd] == 1) ? 0 : coord;
                b_offset += bcoord * b_batch_strides[bd];
            }
        }

        a_offsets[batch] = a_offset * mat_a_size;
        b_offsets[batch] = b_offset * mat_b_size;
    }

    // 按 dtype 组合在循环外分派，保证热路径上直接调用具体模板实例
    for (int64_t batch = 0; batch < batch_count; ++batch) {
        int32_t* c_ptr = out_data + batch * mat_c_size;
        if (a_is_u8 && b_is_u8) {
            GemmInt(a->Data<uint8_t>() + a_offsets[batch],
                    b->Data<uint8_t>() + b_offsets[batch],
                    c_ptr, m, k, n, a_zp, b_zp);
        } else if (a_is_i8 && b_is_i8) {
            GemmInt(a->Data<int8_t>() + a_offsets[batch],
                    b->Data<int8_t>() + b_offsets[batch],
                    c_ptr, m, k, n, a_zp, b_zp);
        } else if (a_is_u8 && b_is_i8) {
            GemmInt(a->Data<uint8_t>() + a_offsets[batch],
                    b->Data<int8_t>() + b_offsets[batch],
                    c_ptr, m, k, n, a_zp, b_zp);
        } else {
            GemmInt(a->Data<int8_t>() + a_offsets[batch],
                    b->Data<uint8_t>() + b_offsets[batch],
                    c_ptr, m, k, n, a_zp, b_zp);
        }
    }

    // 1D squeeze
    if (squeeze_front || squeeze_back) {
        Shape final_shape = out_batch;
        if (!squeeze_front) final_shape.push_back(m);
        if (!squeeze_back) final_shape.push_back(n);
        if (final_shape.empty()) final_shape.push_back(1);
        result.Reshape(std::move(final_shape));
    }

    *outputs[0] = std::move(result);
    return true;
}

}  // namespace onnx_runner

REGISTER_OP(onnx_runner::MatMulInteger);
