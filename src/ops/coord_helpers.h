// 坐标变换与轴操作辅助函数。无 protobuf 依赖。
#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "tensor/tensor.h"

namespace onnx_runner {

// 规范化 axis 到 [0, rank)。失败返回 nullopt。
inline std::optional<int64_t> NormalizeAxis(int64_t axis, int rank)
{
    if (axis < 0) axis += rank;
    if (axis < 0 || axis >= rank) return std::nullopt;
    return axis;
}

// 规范化 axis 到 [0, rank]（含 rank，用于 Flatten 等场景）。
inline std::optional<int64_t> NormalizeAxisInclusive(int64_t axis, int rank)
{
    if (axis < 0) axis += rank;
    if (axis < 0 || axis > rank) return std::nullopt;
    return axis;
}

// flat index → N 维坐标。
inline void FlatToCoords(int64_t flat, Shape const& shape, std::vector<int64_t>& coords)
{
    auto const rank = static_cast<int>(shape.size());
    coords.resize(rank);
    for (int i = rank - 1; i >= 0; --i) {
        coords[i] = flat % shape[i];
        flat /= shape[i];
    }
}

// broadcast 坐标 → 原张量 flat index。
// coords 指向 out_rank 个元素，shape/strides 属于原始张量。
// rank_offset = out_rank - tensor_rank 自动计算。
inline int64_t BroadcastFlatIndex(int64_t const* coords, int out_rank,
                                  Shape const& shape, std::vector<int64_t> const& strides)
{
    int const tensor_rank = static_cast<int>(shape.size());
    int const offset = out_rank - tensor_rank;
    int64_t idx = 0;
    for (int i = 0; i < tensor_rank; ++i) {
        int64_t c = coords[i + offset];
        if (shape[i] == 1) c = 0;
        idx += c * strides[i];
    }
    return idx;
}

// 轴分解：shape → outer × axis_dim × inner。
struct AxisDecomposition {
    int64_t outer;
    int64_t axis_dim;
    int64_t inner;
};

inline AxisDecomposition DecomposeAxis(Shape const& shape, int axis)
{
    int const rank = static_cast<int>(shape.size());
    int64_t outer = 1;
    for (int i = 0; i < axis; ++i) outer *= shape[i];
    int64_t inner = 1;
    for (int i = axis + 1; i < rank; ++i) inner *= shape[i];
    return {outer, shape[axis], inner};
}

}  // namespace onnx_runner
