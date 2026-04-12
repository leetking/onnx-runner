// Tensor 类实现。FromProto 是唯一 include onnx.pb.h 的地方。
#include "tensor/tensor.h"

#include <algorithm>
#include <cstring>

#include "spdlog/spdlog.h"

#include "onnx.pb.h"

namespace onnx_runner {

// ---------------------------------------------------------------------------
// DataType 辅助函数
// ---------------------------------------------------------------------------

size_t DataTypeSize(DataType dtype)
{
    switch (dtype) {
        case DataType::kFloat32: return sizeof(float);
        case DataType::kUint8:   return sizeof(uint8_t);
        case DataType::kInt8:    return sizeof(int8_t);
        case DataType::kInt32:   return sizeof(int32_t);
        case DataType::kInt64:   return sizeof(int64_t);
        case DataType::kBool:    return sizeof(bool);
        case DataType::kDouble:  return sizeof(double);
        default:                 return 0;
    }
}

std::string_view DataTypeName(DataType dtype)
{
    switch (dtype) {
        case DataType::kFloat32: return "float32";
        case DataType::kUint8:   return "uint8";
        case DataType::kInt8:    return "int8";
        case DataType::kInt32:   return "int32";
        case DataType::kInt64:   return "int64";
        case DataType::kBool:    return "bool";
        case DataType::kDouble:  return "float64";
        default:                 return "undefined";
    }
}

DataType DataTypeFromName(std::string_view name)
{
    if (name == "float32" || name == "float") return DataType::kFloat32;
    if (name == "float64" || name == "double") return DataType::kDouble;
    if (name == "int64")   return DataType::kInt64;
    if (name == "int32")   return DataType::kInt32;
    if (name == "int8")    return DataType::kInt8;
    if (name == "uint8")   return DataType::kUint8;
    if (name == "bool")    return DataType::kBool;
    return DataType::kUndefined;
}

// ---------------------------------------------------------------------------
// Shape 工具函数
// ---------------------------------------------------------------------------

std::string FormatShape(Shape const& shape)
{
    std::string s = "[";
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i > 0) s.append(", ");
        if (shape[i] < 0) s.append("?");
        else s.append(std::to_string(shape[i]));
    }
    s.append("]");
    return s;
}

std::vector<int64_t> ComputeStrides(Shape const& shape)
{
    auto const rank = static_cast<int>(shape.size());
    std::vector<int64_t> strides(rank);
    if (rank == 0) return strides;
    strides[rank - 1] = 1;
    for (int i = rank - 2; i >= 0; --i) {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    return strides;
}

int64_t ShapeNumElements(Shape const& shape)
{
    int64_t n = 1;
    for (auto d : shape) n *= d;
    return n;
}

// shape 中的数字构成了坐标（大端序）
std::optional<Shape> BroadcastShape(Shape const& a, Shape const& b)
{
    auto const rank = std::max(a.size(), b.size());
    Shape result(rank);
    for (size_t i = 0; i < rank; ++i) {
        int64_t da = (i < rank - a.size()) ? 1 : a[i - (rank - a.size())];
        int64_t db = (i < rank - b.size()) ? 1 : b[i - (rank - b.size())];
        if (da == db) {
            result[i] = da;
        } else if (da == 1) {
            result[i] = db;
        } else if (db == 1) {
            result[i] = da;
        } else {
            return std::nullopt;
        }
    }
    return result;
}

// ---------------------------------------------------------------------------
// Tensor 构造
// ---------------------------------------------------------------------------

Tensor::Tensor(Shape shape, DataType dtype)
    : shape_(std::move(shape)),
      strides_(ComputeStrides(shape_)),
      dtype_(dtype),
      data_(static_cast<size_t>(ShapeNumElements(shape_)) * DataTypeSize(dtype), 0)
{
}

Tensor::Tensor(Shape shape, DataType dtype, std::vector<uint8_t> data)
    : shape_(std::move(shape)),
      strides_(ComputeStrides(shape_)),
      dtype_(dtype),
      data_(std::move(data))
{
    assert(data_.size() == static_cast<size_t>(ShapeNumElements(shape_)) * DataTypeSize(dtype_));
}

// ---------------------------------------------------------------------------
// Tensor 方法
// ---------------------------------------------------------------------------

bool Tensor::Reshape(Shape new_shape)
{
    if (ShapeNumElements(new_shape) != NumElements()) {
        return false;
    }
    shape_ = std::move(new_shape);
    strides_ = ComputeStrides(shape_);
    return true;
}

Tensor Tensor::Clone() const
{
    return Tensor(shape_, dtype_, data_);
}

// ---------------------------------------------------------------------------
// FromProto: 从 ONNX TensorProto 构造张量
// ---------------------------------------------------------------------------

static DataType ProtoDataType(int onnx_type)
{
    switch (onnx_type) {
        case onnx::TensorProto::FLOAT:  return DataType::kFloat32;
        case onnx::TensorProto::UINT8:  return DataType::kUint8;
        case onnx::TensorProto::INT8:   return DataType::kInt8;
        case onnx::TensorProto::INT32:  return DataType::kInt32;
        case onnx::TensorProto::INT64:  return DataType::kInt64;
        case onnx::TensorProto::BOOL:   return DataType::kBool;
        case onnx::TensorProto::DOUBLE: return DataType::kDouble;
        default:                         return DataType::kUndefined;
    }
}

std::optional<Tensor> Tensor::FromProto(onnx::TensorProto const& proto)
{
    DataType dtype = ProtoDataType(proto.data_type());
    if (dtype == DataType::kUndefined) {
        spdlog::error("Tensor::FromProto: unsupported data type {}", proto.data_type());
        return std::nullopt;
    }

    Shape shape(proto.dims().begin(), proto.dims().end());

    int64_t const num_elements = ShapeNumElements(shape);
    size_t const elem_size = DataTypeSize(dtype);
    size_t const total_bytes = static_cast<size_t>(num_elements) * elem_size;

    std::vector<uint8_t> data(total_bytes);

    if (!proto.raw_data().empty()) {
        // raw_data: little-endian 字节流，直接拷贝
        if (proto.raw_data().size() != total_bytes) {
            spdlog::error("Tensor::FromProto: raw_data size mismatch: expected {}, got {}",
                      total_bytes, proto.raw_data().size());
            return std::nullopt;
        }
        std::memcpy(data.data(), proto.raw_data().data(), total_bytes);
        return Tensor(std::move(shape), dtype, std::move(data));
    }

    // 读取 type-specific repeated 字段
    switch (dtype) {
        case DataType::kFloat32: {
            if (proto.float_data_size() != num_elements) {
                spdlog::error("Tensor::FromProto: float_data size mismatch: expected {}, got {}",
                              num_elements, proto.float_data_size());
                return std::nullopt;
            }
            std::memcpy(data.data(), proto.float_data().data(), total_bytes);
            break;
        }
        case DataType::kInt64: {
            if (proto.int64_data_size() != num_elements) {
                spdlog::error("Tensor::FromProto: int64_data size mismatch: expected {}, got {}",
                              num_elements, proto.int64_data_size());
                return std::nullopt;
            }
            std::memcpy(data.data(), proto.int64_data().data(), total_bytes);
            break;
        }
        case DataType::kInt32: {
            if (proto.int32_data_size() != num_elements) {
                spdlog::error("Tensor::FromProto: int32_data size mismatch: expected {}, got {}",
                              num_elements, proto.int32_data_size());
                return std::nullopt;
            }
            std::memcpy(data.data(), proto.int32_data().data(), total_bytes);
            break;
        }
        case DataType::kDouble: {
            if (proto.double_data_size() != num_elements) {
                spdlog::error("Tensor::FromProto: double_data size mismatch: expected {}, got {}",
                              num_elements, proto.double_data_size());
                return std::nullopt;
            }
            std::memcpy(data.data(), proto.double_data().data(), total_bytes);
            break;
        }
        case DataType::kUint8:
        case DataType::kInt8:
        case DataType::kBool: {
            // ONNX 中 uint8/int8/bool 存储在 int32_data 中（窄化转换）
            if (proto.int32_data_size() != num_elements) {
                spdlog::error("Tensor::FromProto: int32_data size mismatch for {}: "
                              "expected {}, got {}",
                              DataTypeName(dtype), num_elements, proto.int32_data_size());
                return std::nullopt;
            }
            for (int64_t i = 0; i < num_elements; ++i) {
                data[i] = static_cast<uint8_t>(proto.int32_data(static_cast<int>(i)));
            }
            break;
        }
        default:
            spdlog::error("Tensor::FromProto: no typed field for dtype {}",
                          DataTypeName(dtype));
            return std::nullopt;
    }

    return Tensor(std::move(shape), dtype, std::move(data));
}

// ---------------------------------------------------------------------------
// ToProto: 将 Tensor 序列化为 ONNX TensorProto
// ---------------------------------------------------------------------------

onnx::TensorProto Tensor::ToProto(Tensor const& tensor, std::string_view name)
{
    onnx::TensorProto proto;

    if (!name.empty()) {
        proto.set_name(std::string(name));
    }

    proto.set_data_type(static_cast<int>(tensor.GetDataType()));

    for (auto dim : tensor.GetShape()) {
        proto.add_dims(dim);
    }

    // 统一使用 raw_data 格式，避免分类型写入 repeated 字段
    proto.set_raw_data(tensor.RawData(), tensor.NumBytes());

    return proto;
}

}  // namespace onnx_runner
