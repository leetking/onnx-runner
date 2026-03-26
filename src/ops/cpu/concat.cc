// CPU Concat 算子实现。
#include "ops/cpu/concat.h"

#include <numeric>

#include "spdlog/spdlog.h"

#include "onnx/graph.h"
#include "ops/op_registry.h"
#include "tensor/tensor.h"

namespace onnx_runner {

namespace {
int64_t GetIntAttr(Node const& node, std::string const& name, int64_t default_val)
{
    if (!node.attributes.contains(name)) {
        return default_val;
    }
    auto const& attr = node.attributes.at(name);
    if (attr.type() != onnx::AttributeProto::INT) {
        return default_val;
    }
    return attr.i();
}
} // namespace

bool Concat::Compute(std::vector<Tensor const*> const& inputs,
                     std::vector<Tensor*> const& outputs,
                     Node const& node)
{
    if (inputs.empty() || outputs.size() != 1) {
        spdlog::error("Concat: expected at least 1 input and 1 output");
        return false;
    }

    int64_t axis = GetIntAttr(node, "axis", 0);
    
    auto const& first_shape = inputs[0]->GetShape();
    int64_t ndim = first_shape.size();
    if (axis < 0) {
        axis += ndim;
    }
    if (axis < 0 || axis >= ndim) {
        spdlog::error("Concat: invalid axis {} for shape with {} dims", axis, ndim);
        return false;
    }

    std::vector<int64_t> out_shape = first_shape;
    out_shape[axis] = 0;
    for (auto const* in : inputs) {
        auto const& in_shape = in->GetShape();
        if (in_shape.size() != static_cast<size_t>(ndim)) {
            spdlog::error("Concat: all inputs must have the same rank");
            return false;
        }
        for (int i = 0; i < ndim; ++i) {
            if (i != axis && in_shape[i] != first_shape[i]) {
                spdlog::error("Concat: inputs dimensions must match except at axis");
                return false;
            }
        }
        out_shape[axis] += in_shape[axis];
    }

    Tensor result(out_shape, inputs[0]->GetDataType());
    
    // Optimize concatenation
    int64_t pre_size = 1;
    for (int i = 0; i < axis; ++i) {
        pre_size *= out_shape[i];
    }
    
    int64_t post_size = 1;
    for (size_t i = axis + 1; i < out_shape.size(); ++i) {
        post_size *= out_shape[i];
    }

    auto* out_data = result.RawData();
    size_t const element_size = DataTypeSize(inputs[0]->GetDataType());

    int64_t out_stride = out_shape[axis] * post_size * element_size;

    for (int64_t p = 0; p < pre_size; ++p) {
        uint8_t* out_ptr = out_data + p * out_stride;
        for (auto const* in : inputs) {
            int64_t in_axis_dim = in->GetShape()[axis];
            int64_t in_size = in_axis_dim * post_size * element_size;
            auto const* in_data = in->RawData() + p * in_size;
            
            std::memcpy(out_ptr, in_data, in_size);
            out_ptr += in_size;
        }
    }

    *outputs[0] = std::move(result);
    return true;
}

}  // namespace onnx_runner

REGISTER_OP(onnx_runner::Concat);
