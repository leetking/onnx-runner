// CPU Transpose 算子实现。
//
// 对输入张量的维度进行置换重排。支持任意 dtype（按字节 memcpy）。
//
// 属性:
//   perm (list[int], 可选): 目标维度排列顺序，长度须等于 rank。缺省时反转所有维度。
//
// 计算步骤:
//   1. 读取 perm 属性；缺省时生成逆序 [rank-1, rank-2, ..., 0]
//   2. 计算输出 shape: out_shape[i] = in_shape[perm[i]]
//   3. 计算输入和输出的 strides
//   4. 遍历输出每个 flat index：
//      a. 展开为输出多维坐标 out_coords
//      b. 通过 perm 映射回输入坐标：in_flat += out_coords[d] * in_strides[perm[d]]
//      c. memcpy 单个元素从源到目标
//
// 示例 (3D 维度置换):
//   输入  shape=[2,3,4], perm=[0,2,1]
//   输出  shape=[2,4,3]
//   语义: output[i][k][j] = input[i][j][k]
//
// 示例 (2D 矩阵转置):
//   输入 = [[1, 2, 3],
//           [4, 5, 6]]  shape=[2,3], perm 缺省 → [1,0]
//   输出 = [[1, 4],
//           [2, 5],
//           [3, 6]]  shape=[3,2]
//   语义: output[j][i] = input[i][j]
//
// 示例 (4D, attention 常用):
//   输入  shape=[1,12,64,32], perm=[0,1,3,2]
//   输出  shape=[1,12,32,64]  (交换最后两维)
//
// 对输入张量的维度进行置换重排。支持任意 dtype（按字节 memcpy）。
//
// 属性:
//   perm (list[int], 可选): 目标维度排列顺序，长度须等于 rank。缺省时反转所有维度。
//
// 计算步骤:
//   1. 读取 perm 属性；缺省时生成逆序 [rank-1, rank-2, ..., 0]
//   2. 计算输出 shape: out_shape[i] = in_shape[perm[i]]
//   3. 计算输入和输出的 strides
//   4. 遍历输出每个 flat index：
//      a. 展开为输出多维坐标 out_coords
//      b. 通过 perm 映射回输入坐标：in_flat += out_coords[d] * in_strides[perm[d]]
//      c. memcpy 单个元素从源到目标
//
// 示例 (3D 维度置换):
//   输入  shape=[2,3,4], perm=[0,2,1]
//   输出  shape=[2,4,3]
//   语义: output[i][k][j] = input[i][j][k]
//
// 示例 (2D 矩阵转置):
//   输入 = [[1, 2, 3],
//           [4, 5, 6]]  shape=[2,3], perm 缺省 → [1,0]
//   输出 = [[1, 4],
//           [2, 5],
//           [3, 6]]  shape=[3,2]
//   语义: output[j][i] = input[i][j]
//
// 示例 (4D, attention 常用):
//   输入  shape=[1,12,64,32], perm=[0,1,3,2]
//   输出  shape=[1,12,32,64]  (交换最后两维)
#include "ops/cpu/transpose.h"

#include <algorithm>
#include <cstring>
#include <numeric>

#include "spdlog/spdlog.h"

#include "onnx/graph.h"
#include "ops/op_registry.h"
#include "tensor/tensor.h"

namespace onnx_runner {

bool Transpose::Compute(std::vector<Tensor const*> const& inputs,
                        std::vector<Tensor*> const& outputs,
                        Node const& node)
{
    if (inputs.size() != 1 || outputs.size() != 1) {
        spdlog::error("Transpose: expected 1 input and 1 output");
        return false;
    }

    auto const* data = inputs[0];
    auto const& in_shape = data->GetShape();
    int const rank = data->Rank();

    // 读取 perm 属性，缺省时反转维度
    std::vector<int64_t> perm;
    if (node.attributes.contains("perm")) {
        auto const& attr = node.attributes.at("perm").ints();
        perm.assign(attr.begin(), attr.end());
    } else {
        perm.resize(rank);
        for (int i = 0; i < rank; ++i) {
            perm[i] = rank - 1 - i;
        }
    }

    if (static_cast<int>(perm.size()) != rank) {
        spdlog::error("Transpose: perm size {} != rank {}", perm.size(), rank);
        return false;
    }

    // 计算输出 shape: out_shape[i] = in_shape[perm[i]]
    Shape out_shape(rank);
    for (int i = 0; i < rank; ++i) {
        out_shape[i] = in_shape[perm[i]];
    }

    Tensor result(out_shape, data->GetDataType());
    size_t const elem_size = DataTypeSize(data->GetDataType());
    int64_t const num_elements = data->NumElements();

    auto const in_strides = ComputeStrides(in_shape);
    auto const out_strides = ComputeStrides(out_shape);

    uint8_t const* src = data->RawData();
    uint8_t* dst = result.RawData();

    // 遍历输出所有元素：将输出坐标通过 perm 映射回输入坐标
    for (int64_t flat = 0; flat < num_elements; ++flat) {
        // 展开 flat 为输出坐标
        int64_t in_flat = 0;
        int64_t rem = flat;
        for (int d = 0; d < rank; ++d) {
            int64_t coord = rem / out_strides[d];
            rem -= coord * out_strides[d];
            // out 第 d 维对应 in 第 perm[d] 维
            in_flat += coord * in_strides[perm[d]];
        }
        std::memcpy(dst + flat * elem_size, src + in_flat * elem_size, elem_size);
    }

    *outputs[0] = std::move(result);
    return true;
}

}  // namespace onnx_runner

REGISTER_OP(onnx_runner::Transpose);
