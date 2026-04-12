// CPU GlobalAveragePool 算子。
//
// 对每个通道的所有空间维度求平均，将 H×W 压缩为 1×1。
// 等价于 kernel_size=(H,W) 的 AvgPool。
//
// 输入:  x[N, C, H, W]
// 输出:  y[N, C, 1, 1]
//
// 计算步骤:
//   1. 对每个样本 n、每个通道 c：
//      a. 累加 x[n, c, 0..H-1, 0..W-1] 的所有值
//      b. 除以 H*W 得到均值
//      c. 写入 y[n, c, 0, 0]
//
// 示例:
//   x = [[[[1, 2, 3],
//           [4, 5, 6],
//           [7, 8, 9]]]]  shape=[1,1,3,3]
//   sum = 1+2+3+4+5+6+7+8+9 = 45
//   output = [[[[5.0]]]]  shape=[1,1,1,1]  (45 / 9 = 5.0)
//
// 示例 (多通道):
//   x shape=[1,2,2,2], x[0,0] = [[1,2],[3,4]], x[0,1] = [[10,20],[30,40]]
//   output[0,0,0,0] = (1+2+3+4)/4 = 2.5
//   output[0,1,0,0] = (10+20+30+40)/4 = 25.0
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
