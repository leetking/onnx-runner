// CPU MaxPool 算子（2D）。
//
// 在每个滑动窗口内取最大值，实现空间下采样。输入 shape=[N,C,H,W]。
//
// 属性:
//   kernel_shape (list[int], 必需): 池化窗口大小 [kH, kW]
//   strides (list[int], 默认 [1,1]): 窗口滑动步长
//   pads (list[int], 默认 [0,0,0,0]): 填充 [top, left, bottom, right]
//   dilations (list[int], 默认 [1,1]): 窗口膨胀率
//   ceil_mode (int, 默认 0): 0=floor 模式, 1=ceil 模式计算输出尺寸
//
// 计算步骤:
//   1. 计算输出空间尺寸：oH = (H + pad_t + pad_b - dkH) / sH + 1
//   2. 五重循环：n → c → oh → ow → kh × kw
//      a. 对每个输出位置 (oh, ow)，在输入上的 kH×kW 窗口内取最大值
//      b. 窗口外（padding 区域）忽略
//
// 示例:
//   x = [[[[1, 2, 3, 4],
//           [5, 6, 7, 8],
//           [9, 10,11,12],
//           [0, 1, 2, 3]]]]  shape=[1,1,4,4]
//   kernel_shape=[2,2], strides=[2,2]
//   输出 = [[[[6, 8],
//             [10, 12]]]]  shape=[1,1,2,2]
//   (左上 2×2 max=6, 右上 max=8, 左下 max=10, 右下 max=12)
#include "ops/cpu/maxpool.h"

#include <limits>

#include "spdlog/spdlog.h"

#include "onnx/graph.h"
#include "ops/op_helpers.h"
#include "ops/op_registry.h"
#include "tensor/tensor.h"

namespace onnx_runner {

bool MaxPool::Compute(std::vector<Tensor const*> const& inputs,
                      std::vector<Tensor*> const& outputs,
                      Node const& node)
{
    // MaxPool 可以有 1 或 2 个输出（第 2 个是 indices，可选）
    if (inputs.size() != 1 || outputs.empty()) {
        spdlog::error("MaxPool: expected 1 input and at least 1 output");
        return false;
    }

    auto const* x = inputs[0];  // [N, C, H, W]
    if (x->GetDataType() != DataType::kFloat32) {
        spdlog::error("MaxPool: only float32 supported");
        return false;
    }
    if (x->Rank() != 4) {
        spdlog::error("MaxPool: only 2D pooling supported");
        return false;
    }

    auto kernel_shape = GetAttr<std::vector<int64_t>>(node, "kernel_shape", {});
    if (kernel_shape.size() != 2) {
        spdlog::error("MaxPool: kernel_shape must have 2 elements");
        return false;
    }

    auto strides = GetAttr<std::vector<int64_t>>(node, "strides", kernel_shape);
    auto pads = GetAttr<std::vector<int64_t>>(node, "pads", {0, 0, 0, 0});

    auto const& shape = x->GetShape();
    int64_t const batch = shape[0];
    int64_t const channels = shape[1];
    int64_t const in_h = shape[2];
    int64_t const in_w = shape[3];
    int64_t const kh = kernel_shape[0];
    int64_t const kw = kernel_shape[1];
    int64_t const stride_h = strides[0];
    int64_t const stride_w = strides[1];
    int64_t const pad_top = pads[0];
    int64_t const pad_left = pads[1];
    int64_t const pad_bottom = pads[2];
    int64_t const pad_right = pads[3];

    int64_t const out_h = (in_h + pad_top + pad_bottom - kh) / stride_h + 1;
    int64_t const out_w = (in_w + pad_left + pad_right - kw) / stride_w + 1;

    Shape out_shape = {batch, channels, out_h, out_w};
    Tensor result(out_shape, DataType::kFloat32);

    float const* x_data = x->Data<float>();
    float* out_data = result.Data<float>();

    for (int64_t n = 0; n < batch; ++n) {
        for (int64_t c = 0; c < channels; ++c) {
            for (int64_t oh = 0; oh < out_h; ++oh) {
                for (int64_t ow = 0; ow < out_w; ++ow) {
                    float max_val = -std::numeric_limits<float>::infinity();

                    for (int64_t r = 0; r < kh; ++r) {
                        int64_t const ih = oh * stride_h - pad_top + r;
                        if (ih < 0 || ih >= in_h) continue;
                        for (int64_t s = 0; s < kw; ++s) {
                            int64_t const iw = ow * stride_w - pad_left + s;
                            if (iw < 0 || iw >= in_w) continue;
                            int64_t idx = ((n * channels + c) * in_h + ih) * in_w + iw;
                            max_val = std::max(max_val, x_data[idx]);
                        }
                    }

                    int64_t out_idx = ((n * channels + c) * out_h + oh) * out_w + ow;
                    out_data[out_idx] = max_val;
                }
            }
        }
    }

    *outputs[0] = std::move(result);
    return true;
}

}  // namespace onnx_runner

REGISTER_OP(onnx_runner::MaxPool);
