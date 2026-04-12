// CPU Cast 算子。
//
// 将输入张量的每个元素从源数据类型转换为目标数据类型（通过 static_cast）。
// 支持 float32, double, int32, int64, int8, uint8, bool 之间的相互转换。
//
// 属性:
//   to (int, 必需): 目标 ONNX DataType 枚举值 (1=float32, 6=int32, 7=int64, 9=bool, 11=double ...)
//
// 计算步骤:
//   1. 读取 `to` 属性，映射为内部 DataType 枚举
//   2. 若源和目标类型相同，直接 clone 返回
//   3. 否则按 (src_dtype, dst_dtype) 双重分派，逐元素 static_cast 转换
//
// 示例 (float → int64):
//   输入  [1.5, 2.7, -0.3]  dtype=float32, to=7
//   输出  [1, 2, 0]          dtype=int64  (截断取整)
//
// 示例 (int64 → bool):
//   输入  [0, 5, -1, 0]  dtype=int64, to=9
//   输出  [0, 1, 1, 0]    dtype=bool  (非零为 true)
//
// 示例 (float → double):
//   输入  [3.14]  dtype=float32, to=11
//   输出  [3.14]  dtype=float64  (精度提升)
#include "ops/cpu/cast.h"

#include "spdlog/spdlog.h"

#include "onnx/graph.h"
#include "ops/op_registry.h"
#include "tensor/tensor.h"

namespace onnx_runner {

namespace {

// 逐元素类型转换。
template <typename Src, typename Dst>
void CastElements(Src const* src, Dst* dst, int64_t n)
{
    for (int64_t i = 0; i < n; ++i) {
        dst[i] = static_cast<Dst>(src[i]);
    }
}

// 从 src 张量读取数据，逐元素转为 dst_dtype 写入 result。
template <typename Src>
bool DispatchDst(Tensor const& src, Tensor& result, DataType dst_dtype)
{
    int64_t const n = src.NumElements();
    Src const* in = src.Data<Src>();

    switch (dst_dtype) {
    case DataType::kFloat32: CastElements(in, result.Data<float>(), n);   return true;
    case DataType::kDouble:  CastElements(in, result.Data<double>(), n);  return true;
    case DataType::kInt32:   CastElements(in, result.Data<int32_t>(), n); return true;
    case DataType::kInt64:   CastElements(in, result.Data<int64_t>(), n); return true;
    case DataType::kInt8:    CastElements(in, result.Data<int8_t>(), n);  return true;
    case DataType::kUint8:   CastElements(in, result.Data<uint8_t>(), n); return true;
    case DataType::kBool:    CastElements(in, result.Data<bool>(), n);    return true;
    default: return false;
    }
}

// 双重分派：先按 src dtype 选模板，再按 dst dtype 选模板。
bool DispatchCast(Tensor const& src, Tensor& result, DataType dst_dtype)
{
    switch (src.GetDataType()) {
    case DataType::kFloat32: return DispatchDst<float>(src, result, dst_dtype);
    case DataType::kDouble:  return DispatchDst<double>(src, result, dst_dtype);
    case DataType::kInt32:   return DispatchDst<int32_t>(src, result, dst_dtype);
    case DataType::kInt64:   return DispatchDst<int64_t>(src, result, dst_dtype);
    case DataType::kInt8:    return DispatchDst<int8_t>(src, result, dst_dtype);
    case DataType::kUint8:   return DispatchDst<uint8_t>(src, result, dst_dtype);
    case DataType::kBool:    return DispatchDst<bool>(src, result, dst_dtype);
    default: return false;
    }
}

}  // namespace

bool Cast::Compute(std::vector<Tensor const*> const& inputs,
                   std::vector<Tensor*> const& outputs,
                   Node const& node)
{
    if (inputs.size() != 1 || outputs.size() != 1) {
        spdlog::error("Cast: expected 1 input and 1 output");
        return false;
    }

    // `to` 属性必须存在，值为 ONNX TensorProto::DataType 枚举。
    if (!node.attributes.contains("to")) {
        spdlog::error("Cast: missing required attribute 'to'");
        return false;
    }
    auto const dst_dtype = static_cast<DataType>(node.attributes.at("to").i());

    if (DataTypeSize(dst_dtype) == 0) {
        spdlog::error("Cast: unsupported target data type {}", static_cast<int>(dst_dtype));
        return false;
    }

    auto const* x = inputs[0];

    // 源与目标类型相同时直接 clone，避免多余转换。
    if (x->GetDataType() == dst_dtype) {
        *outputs[0] = x->Clone();
        return true;
    }

    Tensor result(x->GetShape(), dst_dtype);

    if (!DispatchCast(*x, result, dst_dtype)) {
        spdlog::error("Cast: unsupported conversion from {} to {}",
                      DataTypeName(x->GetDataType()), DataTypeName(dst_dtype));
        return false;
    }

    *outputs[0] = std::move(result);
    return true;
}

}  // namespace onnx_runner

REGISTER_OP(onnx_runner::Cast);
