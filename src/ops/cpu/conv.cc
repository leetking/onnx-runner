// CPU Conv 算子（2D 卷积）。
//
// 对输入特征图执行 2D 卷积运算，支持 padding、stride、dilation、group。
//
// 输入:
//   x[N,C,H,W]             — 输入特征图
//   weight[M,C/g,kH,kW]    — 卷积核
//   bias[M] (可选)          — 输出通道偏置
//
// 属性:
//   kernel_shape (list[int]): 卷积核大小 [kH, kW]
//   strides (list[int], 默认 [1,1]): 步长
//   pads (list[int], 默认 [0,0,0,0]): 填充 [top, left, bottom, right]
//   dilations (list[int], 默认 [1,1]): 膨胀率
//   group (int, 默认 1): 分组卷积组数
//   auto_pad (string, 默认 "NOTSET"): 自动 padding 模式
//
// 计算步骤:
//   1. 解析属性，处理 auto_pad 计算实际 padding
//   2. 计算输出空间尺寸：oH = (H + pad_top + pad_bottom - dkH) / sH + 1
//   3. 六重循环：n → m → oh → ow → (c/g) → kh → kw
//      对每个输出位置累加输入与卷积核的乘积
//   4. 加偏置（如有）
//
// 示例:
//   x shape=[1,1,5,5], weight shape=[1,1,3,3], strides=[1,1], pads=[0,0,0,0]
//   输出 shape=[1,1,3,3]  (oH = (5-3)/1 + 1 = 3)
//
// 示例 (带 padding):
//   x shape=[1,1,3,3], weight shape=[1,1,3,3], strides=[1,1], pads=[1,1,1,1]
//   输出 shape=[1,1,3,3]  (oH = (3+2-3)/1 + 1 = 3)
#include "ops/cpu/conv.h"

#include "spdlog/spdlog.h"

#include "onnx/graph.h"
#include "ops/op_helpers.h"
#include "ops/op_registry.h"
#include "tensor/tensor.h"
#include <vector>

namespace onnx_runner {

bool Conv::Compute(std::vector<Tensor const*> const& inputs,
                   std::vector<Tensor*> const& outputs,
                   Node const& node)
{
    using namespace std::string_literals;

    if (inputs.size() < 2 || inputs.size() > 3 || outputs.size() != 1) {
        spdlog::error("Conv: expected 2-3 inputs and 1 output");
        return false;
    }

    auto const* x = inputs[0];     // [N, C, H, W]
    auto const* w = inputs[1];     // [M, C/group, kH, kW]
    Tensor const* bias = (inputs.size() == 3) ? inputs[2] : nullptr;

    if (x->GetDataType() != DataType::kFloat32 || w->GetDataType() != DataType::kFloat32) {
        spdlog::error("Conv: only float32 supported");
        return false;
    }
    if (x->Rank() != 4 || w->Rank() != 4) {
        spdlog::error("Conv: only 2D convolution supported (4D tensors)");
        return false;
    }

    auto const& x_shape = x->GetShape();
    auto const& w_shape = w->GetShape();
    int64_t const batch = x_shape[0];
    int64_t const in_c = x_shape[1];
    int64_t const in_h = x_shape[2];
    int64_t const in_w = x_shape[3];
    int64_t const out_c = w_shape[0];
    int64_t const kh = w_shape[2];
    int64_t const kw = w_shape[3];

    int64_t const group = GetAttr<int64_t>(node, "group", 1);
    auto strides = GetAttr(node, "strides", std::vector<int64_t>{1, 1});
    auto pads = GetAttr(node, "pads", std::vector<int64_t>{0, 0, 0, 0});
    auto dilations = GetAttr(node, "dilations", std::vector<int64_t>{1, 1});
    // auto_pad 属性覆盖 pads
    std::string auto_pad = GetAttr(node, "auto_pad", ""s);
    if (auto_pad == "SAME_UPPER" || auto_pad == "SAME_LOWER") {
        int64_t const dil_h = dilations[0];
        int64_t const dil_w = dilations[1];
        int64_t const total_pad_h = (in_h - 1) * (strides[0] - 1) + dil_h * (kh - 1);
        int64_t const total_pad_w = (in_w - 1) * (strides[1] - 1) + dil_w * (kw - 1);
        if (auto_pad == "SAME_UPPER") {
            pads = {total_pad_h / 2, total_pad_w / 2,
                    (total_pad_h + 1) / 2, (total_pad_w + 1) / 2};
        } else {
            pads = {(total_pad_h + 1) / 2, (total_pad_w + 1) / 2,
                    total_pad_h / 2, total_pad_w / 2};
        }
    }

    int64_t const stride_h = strides[0];
    int64_t const stride_w = strides[1];
    int64_t const pad_top = pads[0];
    int64_t const pad_left = pads[1];
    int64_t const pad_bottom = pads[2];
    int64_t const pad_right = pads[3];
    int64_t const dil_h = dilations[0];
    int64_t const dil_w = dilations[1];

    int64_t const out_h = (in_h + pad_top + pad_bottom - dil_h * (kh - 1) - 1) / stride_h + 1;
    int64_t const out_w = (in_w + pad_left + pad_right - dil_w * (kw - 1) - 1) / stride_w + 1;

    Shape out_shape = {batch, out_c, out_h, out_w};
    Tensor result(out_shape, DataType::kFloat32);

    float const* x_data = x->Data<float>();
    float const* w_data = w->Data<float>();
    float const* bias_data = bias ? bias->Data<float>() : nullptr;
    float* out_data = result.Data<float>();

    int64_t const c_per_group = in_c / group;
    int64_t const m_per_group = out_c / group;

    // 直接卷积：遍历 [batch, group, m_per_group, out_h, out_w, c_per_group, kh, kw]
    for (int64_t n = 0; n < batch; ++n) {
        for (int64_t g = 0; g < group; ++g) {
            for (int64_t m = 0; m < m_per_group; ++m) {
                int64_t const oc = g * m_per_group + m;
                for (int64_t oh = 0; oh < out_h; ++oh) {
                    for (int64_t ow = 0; ow < out_w; ++ow) {
                        float sum = bias_data ? bias_data[oc] : 0.0f;

                        for (int64_t c = 0; c < c_per_group; ++c) {
                            int64_t const ic = g * c_per_group + c;
                            for (int64_t r = 0; r < kh; ++r) {
                                int64_t const ih = oh * stride_h - pad_top + r * dil_h;
                                if (ih < 0 || ih >= in_h) continue;
                                for (int64_t s = 0; s < kw; ++s) {
                                    int64_t const iw = ow * stride_w - pad_left + s * dil_w;
                                    if (iw < 0 || iw >= in_w) continue;

                                    // X: [N, C, H, W]
                                    int64_t x_idx = ((n * in_c + ic) * in_h + ih) * in_w + iw;
                                    // W: [M, C/group, kH, kW]
                                    int64_t w_idx = ((oc * c_per_group + c) * kh + r) * kw + s;
                                    sum += x_data[x_idx] * w_data[w_idx];
                                }
                            }
                        }

                        int64_t out_idx = ((n * out_c + oc) * out_h + oh) * out_w + ow;
                        out_data[out_idx] = sum;
                    }
                }
            }
        }
    }

    *outputs[0] = std::move(result);
    return true;
}

}  // namespace onnx_runner

REGISTER_OP(onnx_runner::Conv);
