// CPU Slice 算子。
//
// 按 starts/ends/axes/steps 对张量进行多维切片。等价于 numpy 的高级切片语法。
// 支持负索引（从末尾倒数）和负 step（反向切片）。
//
// 输入:
//   data           — 源数据张量
//   starts (int64) — 每个切片轴的起始索引
//   ends (int64)   — 每个切片轴的结束索引（不包含）
//   axes (int64, 可选) — 切片作用的维度，缺省为 [0,1,...,len(starts)-1]
//   steps (int64, 可选) — 每个轴的步长，缺省为全 1
//
// 计算步骤:
//   1. 读取 starts, ends, axes, steps，缺省值填充
//   2. 对每个切片轴：规范化负索引，clamp 到有效范围
//      - step > 0: start clamp [0, dim_size], end clamp [0, dim_size]
//      - step < 0: start clamp [0, dim_size-1], end clamp [-1, dim_size-1]
//   3. 计算每个维度的输出大小：ceil((end - start) / step)（step<0 时取绝对值）
//   4. 遍历输出每个 flat index，展开为输出坐标 out_coords，
//      映射回源坐标 src_coord = start + out_coord * step，
//      用源 strides 算出源 flat index，逐元素 memcpy
//
// 示例 (正向切片):
//   data = [[1, 2, 3, 4],
//           [5, 6, 7, 8]]  shape=[2,4]
//   starts=[1], ends=[3], axes=[1], steps=[1]
//   → 在 axis=1 上取 [1,3)
//   output = [[2, 3], [6, 7]]  shape=[2,2]
//
// 示例 (多轴):
//   data shape=[3,4,5]
//   starts=[0, 1], ends=[2, 4], axes=[0, 2]
//   → axis=0 取 [0,2), axis=2 取 [1,4)
//   output shape=[2, 4, 3]
//
// 示例 (负索引):
//   data = [10, 20, 30, 40, 50]  shape=[5]
//   starts=[-3], ends=[-1], axes=[0], steps=[1]
//   start → 2, end → 4
//   output = [30, 40]
//
// 示例 (负 step, 反转):
//   data = [1, 2, 3, 4, 5]  shape=[5]
//   starts=[4], ends=[0], axes=[0], steps=[-1]
//   → 从 index 4 到 index 1（不含 0），步长 -1
//   output = [5, 4, 3, 2]
#include "ops/cpu/slice.h"

#include <algorithm>
#include <cstring>
#include <limits>

#include "spdlog/spdlog.h"

#include "onnx/graph.h"
#include "ops/op_registry.h"
#include "tensor/tensor.h"

namespace onnx_runner {

namespace {

int64_t ReadInt64(Tensor const* t, int64_t i)
{
    if (t->GetDataType() == DataType::kInt64) return t->Data<int64_t>()[i];
    if (t->GetDataType() == DataType::kInt32) return t->Data<int32_t>()[i];
    return 0;
}

// Clamp value to [lo, hi]
int64_t Clamp(int64_t val, int64_t lo, int64_t hi)
{
    return std::max(lo, std::min(val, hi));
}

}  // namespace

bool Slice::Compute(std::vector<Tensor const*> const& inputs,
                    std::vector<Tensor*> const& outputs,
                    Node const& /*node*/)
{
    if (inputs.size() < 3 || inputs.size() > 5 || outputs.size() != 1) {
        spdlog::error("Slice: expected 3-5 inputs and 1 output");
        return false;
    }

    auto const* data = inputs[0];
    auto const* starts_t = inputs[1];
    auto const* ends_t = inputs[2];

    auto const& data_shape = data->GetShape();
    int const rank = data->Rank();
    int64_t const num_slices = starts_t->NumElements();

    // 构建 axes 和 steps
    std::vector<int64_t> axes(num_slices);
    std::vector<int64_t> steps(num_slices, 1);

    if (inputs.size() >= 4 && inputs[3] != nullptr && !inputs[3]->Empty()) {
        for (int64_t i = 0; i < num_slices; ++i) axes[i] = ReadInt64(inputs[3], i);
    } else {
        for (int64_t i = 0; i < num_slices; ++i) axes[i] = i;
    }

    if (inputs.size() >= 5 && inputs[4] != nullptr && !inputs[4]->Empty()) {
        for (int64_t i = 0; i < num_slices; ++i) steps[i] = ReadInt64(inputs[4], i);
    }

    // 规范化 axes 和计算每个维度的 start/end/step
    std::vector<int64_t> dim_start(rank, 0);
    std::vector<int64_t> dim_end(rank);
    std::vector<int64_t> dim_step(rank, 1);
    for (int i = 0; i < rank; ++i) dim_end[i] = data_shape[i];

    for (int64_t i = 0; i < num_slices; ++i) {
        int64_t a = axes[i];
        if (a < 0) a += rank;
        int64_t const dim_size = data_shape[a];
        int64_t step = steps[i];
        if (step == 0) {
            spdlog::error("Slice: step cannot be 0");
            return false;
        }

        int64_t start = ReadInt64(starts_t, i);
        int64_t end = ReadInt64(ends_t, i);

        // 规范化负索引
        if (start < 0) start += dim_size;
        if (end < 0) end += dim_size;

        if (step > 0) {
            start = Clamp(start, 0, dim_size);
            end = Clamp(end, 0, dim_size);
        } else {
            start = Clamp(start, 0, dim_size - 1);
            end = Clamp(end, -1, dim_size - 1);
        }

        dim_start[a] = start;
        dim_end[a] = end;
        dim_step[a] = step;
    }

    // 计算输出 shape
    Shape out_shape(rank);
    for (int i = 0; i < rank; ++i) {
        if (dim_step[i] > 0) {
            out_shape[i] = std::max((dim_end[i] - dim_start[i] + dim_step[i] - 1) / dim_step[i], int64_t{0});
        } else {
            out_shape[i] = std::max((dim_start[i] - dim_end[i] - dim_step[i] - 1) / (-dim_step[i]), int64_t{0});
        }
    }

    Tensor result(out_shape, data->GetDataType());
    size_t const elem_size = DataTypeSize(data->GetDataType());

    auto const data_strides = ComputeStrides(data_shape);

    // 递归/迭代遍历所有输出坐标
    int64_t const out_elements = ShapeNumElements(out_shape);
    auto const out_strides = ComputeStrides(out_shape);

    uint8_t const* src = data->RawData();
    uint8_t* dst = result.RawData();

    for (int64_t flat = 0; flat < out_elements; ++flat) {
        // 将 flat 展开成输出坐标，然后映射回源坐标
        int64_t src_offset = 0;
        int64_t rem = flat;
        for (int d = 0; d < rank; ++d) {
            int64_t coord = (out_strides[d] > 0) ? rem / out_strides[d] : 0;
            rem -= coord * out_strides[d];
            int64_t src_coord = dim_start[d] + coord * dim_step[d];
            src_offset += src_coord * data_strides[d];
        }
        std::memcpy(dst + flat * elem_size, src + src_offset * elem_size, elem_size);
    }

    *outputs[0] = std::move(result);
    return true;
}

}  // namespace onnx_runner

REGISTER_OP(onnx_runner::Slice);
