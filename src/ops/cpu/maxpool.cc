// CPU MaxPool 算子实现（2D）。
// MaxPool: 滑动窗口取最大值。
#include "ops/cpu/maxpool.h"

#include <limits>
#include <string>
#include <vector>

#include "fmt/core.h"

#include "onnx/graph.h"
#include "ops/op_registry.h"
#include "tensor/tensor.h"

namespace onnx_runner {

namespace {

std::vector<int64_t> GetIntsAttr(Node const& node, std::string const& name,
                                 std::vector<int64_t> default_val)
{
    if (!node.attributes.contains(name)) return default_val;
    auto const& attr = node.attributes.at(name);
    return {attr.ints().begin(), attr.ints().end()};
}

}  // namespace

bool MaxPool::Compute(std::vector<Tensor const*> const& inputs,
                      std::vector<Tensor*> const& outputs,
                      Node const& node)
{
    // MaxPool 可以有 1 或 2 个输出（第 2 个是 indices，可选）
    if (inputs.size() != 1 || outputs.empty()) {
        fmt::print(stderr, "MaxPool: expected 1 input and at least 1 output\n");
        return false;
    }

    auto const* x = inputs[0];  // [N, C, H, W]
    if (x->GetDataType() != DataType::kFloat32) {
        fmt::print(stderr, "MaxPool: only float32 supported\n");
        return false;
    }
    if (x->Rank() != 4) {
        fmt::print(stderr, "MaxPool: only 2D pooling supported\n");
        return false;
    }

    auto kernel_shape = GetIntsAttr(node, "kernel_shape", {});
    if (kernel_shape.size() != 2) {
        fmt::print(stderr, "MaxPool: kernel_shape must have 2 elements\n");
        return false;
    }

    auto strides = GetIntsAttr(node, "strides", kernel_shape);  // 默认等于 kernel_shape
    auto pads = GetIntsAttr(node, "pads", {0, 0, 0, 0});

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
