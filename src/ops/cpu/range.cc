// CPU Range 算子实现。
// 生成等差数列，等价于 numpy.arange(start, limit, delta)。
//
// 输入（3 个标量张量）:
//   start: 起始值
//   limit: 终止值（不包含）
//   delta: 步长
//
// 输出:
//   一维张量 [start, start+delta, start+2*delta, ...]
#include "ops/cpu/range.h"

#include <cmath>

#include "spdlog/spdlog.h"

#include "onnx/graph.h"
#include "ops/op_registry.h"
#include "tensor/tensor.h"

namespace onnx_runner {

namespace {

template <typename T>
bool RangeKernel(T start, T limit, T delta, Tensor* output, DataType dtype)
{
    if (delta == T(0)) {
        spdlog::error("Range: delta must not be zero");
        return false;
    }

    int64_t n = static_cast<int64_t>(std::ceil(static_cast<double>(limit - start) / static_cast<double>(delta)));
    if (n < 0) n = 0;

    Tensor result(Shape{n}, dtype);
    T* data = result.Data<T>();
    T val = start;
    for (int64_t i = 0; i < n; ++i) {
        data[i] = val;
        val += delta;
    }

    *output = std::move(result);
    return true;
}

}  // namespace

bool Range::Compute(std::vector<Tensor const*> const& inputs,
                    std::vector<Tensor*> const& outputs,
                    Node const& /*node*/)
{
    if (inputs.size() != 3 || outputs.size() != 1) {
        spdlog::error("Range: expected 3 inputs and 1 output");
        return false;
    }

    auto dtype = inputs[0]->GetDataType();

    switch (dtype) {
    case DataType::kFloat32:
        return RangeKernel<float>(
            inputs[0]->Data<float>()[0],
            inputs[1]->Data<float>()[0],
            inputs[2]->Data<float>()[0],
            outputs[0], dtype);
    case DataType::kDouble:
        return RangeKernel<double>(
            inputs[0]->Data<double>()[0],
            inputs[1]->Data<double>()[0],
            inputs[2]->Data<double>()[0],
            outputs[0], dtype);
    case DataType::kInt64:
        return RangeKernel<int64_t>(
            inputs[0]->Data<int64_t>()[0],
            inputs[1]->Data<int64_t>()[0],
            inputs[2]->Data<int64_t>()[0],
            outputs[0], dtype);
    case DataType::kInt32:
        return RangeKernel<int32_t>(
            inputs[0]->Data<int32_t>()[0],
            inputs[1]->Data<int32_t>()[0],
            inputs[2]->Data<int32_t>()[0],
            outputs[0], dtype);
    default:
        spdlog::error("Range: unsupported dtype {}", DataTypeName(dtype));
        return false;
    }
}

}  // namespace onnx_runner

REGISTER_OP(onnx_runner::Range);
