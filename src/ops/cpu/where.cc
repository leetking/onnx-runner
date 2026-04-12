// CPU Where 算子实现。
//
// 三元条件选择，等价于 numpy.where(condition, x, y)。
// 三个输入均支持 numpy broadcast。支持任意 dtype（按字节 memcpy）。
//
// 输入:
//   condition (bool/uint8 张量): 条件掩码，非零为 true
//   x (任意类型张量): condition 为 true 时选取的值
//   y (同 x 类型张量): condition 为 false 时选取的值
//
// 输出:
//   output[i] = condition[i] ? x[i] : y[i]  （broadcast 语义下）
//
// 计算步骤:
//   1. 校验 x 和 y dtype 一致
//   2. 三路 broadcast：先 broadcast(cond, x) 得到中间 shape，再与 y broadcast 得到输出 shape
//   3. 计算 condition, x, y 各自的 strides
//   4. 遍历输出每个 flat index：
//      a. 展开为多维坐标 coords
//      b. 将 coords broadcast 回 condition 的 flat index，读取并判断是否非零
//      c. 若为 true → broadcast 到 x 的 flat index，memcpy 到输出
//      d. 若为 false → broadcast 到 y 的 flat index，memcpy 到输出
//
// 示例 (同 shape):
//   condition = [[1, 0], [1, 1]]   shape=[2,2]
//   x         = [[1, 2], [3, 4]]   shape=[2,2]
//   y         = [[9, 8], [7, 6]]   shape=[2,2]
//   output    = [[1, 8], [3, 4]]
//   解释: (0,1) cond=0 → 取 y=8; (1,0) cond=1 → 取 x=3
//
// 示例 (broadcast):
//   condition = [1, 0]              shape=[2]
//   x         = [[1, 2], [3, 4]]   shape=[2,2]
//   y         = 0                   shape=[]  (标量)
//   broadcast 后 output shape=[2,2]
//   output = [[1, 0], [3, 0]]
//   解释: cond 按列 broadcast，cond[0]=1 选 x, cond[1]=0 选 y=0
#include "ops/cpu/where.h"

#include <cstring>

#include "spdlog/spdlog.h"

#include "onnx/graph.h"
#include "ops/coord_helpers.h"
#include "ops/op_registry.h"
#include "tensor/tensor.h"

namespace onnx_runner {

bool Where::Compute(std::vector<Tensor const*> const& inputs,
                    std::vector<Tensor*> const& outputs,
                    Node const& /*node*/)
{
    if (inputs.size() != 3 || outputs.size() != 1) {
        spdlog::error("Where: expected 3 inputs (condition, x, y) and 1 output");
        return false;
    }

    auto const* cond = inputs[0];
    auto const* x = inputs[1];
    auto const* y = inputs[2];

    if (x->GetDataType() != y->GetDataType()) {
        spdlog::error("Where: x and y must have the same dtype, got {} vs {}",
                      DataTypeName(x->GetDataType()), DataTypeName(y->GetDataType()));
        return false;
    }

    // 三路 broadcast: 先 broadcast(cond, x)，再与 y broadcast
    auto shape_cx = BroadcastShape(cond->GetShape(), x->GetShape());
    if (!shape_cx) {
        spdlog::error("Where: condition and x shapes not broadcastable");
        return false;
    }
    auto out_shape = BroadcastShape(*shape_cx, y->GetShape());
    if (!out_shape) {
        spdlog::error("Where: (condition, x) and y shapes not broadcastable");
        return false;
    }

    int const out_rank = static_cast<int>(out_shape->size());
    int64_t const num_elements = ShapeNumElements(*out_shape);

    auto const cond_strides = ComputeStrides(cond->GetShape());
    auto const x_strides = ComputeStrides(x->GetShape());
    auto const y_strides = ComputeStrides(y->GetShape());
    auto const out_strides = ComputeStrides(*out_shape);

    size_t const elem_size = DataTypeSize(x->GetDataType());
    size_t const cond_elem_size = DataTypeSize(cond->GetDataType());

    Tensor result(*out_shape, x->GetDataType());

    uint8_t const* cond_data = cond->RawData();
    uint8_t const* x_data = x->RawData();
    uint8_t const* y_data = y->RawData();
    uint8_t* out_data = result.RawData();

    std::vector<int64_t> coords(out_rank);

    for (int64_t flat = 0; flat < num_elements; ++flat) {
        // 展开 flat 到多维坐标
        int64_t rem = flat;
        for (int d = 0; d < out_rank; ++d) {
            coords[d] = rem / out_strides[d];
            rem -= coords[d] * out_strides[d];
        }

        int64_t cond_idx = BroadcastFlatIndex(coords.data(), out_rank,
                                              cond->GetShape(), cond_strides);
        // 判断 condition 元素是否非零（逐字节检查）
        bool is_true = false;
        uint8_t const* cond_elem = cond_data + cond_idx * cond_elem_size;
        for (size_t b = 0; b < cond_elem_size; ++b) {
            if (cond_elem[b] != 0) {
                is_true = true;
                break;
            }
        }

        if (is_true) {
            int64_t x_idx = BroadcastFlatIndex(coords.data(), out_rank,
                                               x->GetShape(), x_strides);
            std::memcpy(out_data + flat * elem_size, x_data + x_idx * elem_size, elem_size);
        } else {
            int64_t y_idx = BroadcastFlatIndex(coords.data(), out_rank,
                                               y->GetShape(), y_strides);
            std::memcpy(out_data + flat * elem_size, y_data + y_idx * elem_size, elem_size);
        }
    }

    *outputs[0] = std::move(result);
    return true;
}

}  // namespace onnx_runner

REGISTER_OP(onnx_runner::Where);
