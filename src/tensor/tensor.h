// N 维张量，行优先连续存储。类型擦除为 vector<uint8_t>，dtype 枚举指示解释方式。
// 此头文件不依赖 onnx.pb.h，protobuf 类型隔离在 tensor.cc 中。
#pragma once

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string_view>
#include <vector>

#include "spdlog/fmt/fmt.h"

namespace onnx {
class TensorProto;
}  // namespace onnx

namespace onnx_runner {

// 数据类型枚举，值与 ONNX TensorProto::DataType 对齐。
enum class DataType : int {
    kUndefined = 0,
    kFloat32   = 1,   // ONNX TensorProto::FLOAT
    kUint8     = 2,   // ONNX TensorProto::UINT8
    kInt8      = 3,   // ONNX TensorProto::INT8
    kInt32     = 6,   // ONNX TensorProto::INT32
    kInt64     = 7,   // ONNX TensorProto::INT64
    kBool      = 9,   // ONNX TensorProto::BOOL
    kDouble    = 11,  // ONNX TensorProto::DOUBLE
};

// 返回给定数据类型的单个元素字节数，未知类型返回 0。
size_t DataTypeSize(DataType dtype);

// 返回给定数据类型的可读名称。
std::string_view DataTypeName(DataType dtype);

// 从名称字符串解析数据类型，不识别时返回 kUndefined。
DataType DataTypeFromName(std::string_view name);

// Shape 就是 vector<int64_t>，free function 足够。
using Shape = std::vector<int64_t>;

/**
 * 根据 shape 计算行优先 strides（单位为元素数）。
 * Stride 在某个维度上，移动到同纬度下一个元素需要跳过的实际元素数。
 * e.g. Tensor(T, [2, 3, 4]) -> [12, 4, 1]
 * offset = i * strides[0] + j * strides[1] + k * strides[2]
 * @param shape 张量 shape
 * @return strides
 */
std::vector<int64_t> ComputeStrides(Shape const& shape);

// 返回 shape 中所有维度的乘积（元素总数）。空 shape 返回 1（标量）。
int64_t ShapeNumElements(Shape const& shape);

// 计算两个 shape 的 numpy 风格 broadcast 结果。不兼容时返回 nullopt。
std::optional<Shape> BroadcastShape(Shape const& a, Shape const& b);

// N 维张量，行优先连续存储，move-only。
//
// 数据以类型擦除的 vector<uint8_t> 存储，通过 DataType 枚举指示解释方式。
// 禁止隐式拷贝（张量可能很大），提供显式 Clone() 进行深拷贝。
class Tensor
{
public:
    Tensor() = default;

    // 分配零初始化的张量。
    Tensor(Shape shape, DataType dtype);

    // 接管已有数据构造张量。data 的字节数必须与 shape × DataTypeSize(dtype) 匹配。
    Tensor(Shape shape, DataType dtype, std::vector<uint8_t> data);

    Tensor(Tensor&&) noexcept = default;
    Tensor& operator=(Tensor&&) noexcept = default;
    Tensor(Tensor const&) = delete;
    Tensor& operator=(Tensor const&) = delete;

    // 从 ONNX TensorProto 构造张量。失败返回 nullopt。
    // 这是唯一涉及 protobuf 的入口，实现在 tensor.cc。
    static std::optional<Tensor> FromProto(onnx::TensorProto const& proto);

    // 将张量序列化为 ONNX TensorProto（raw_data 格式）。
    static onnx::TensorProto ToProto(Tensor const& tensor, std::string_view name="");

    Shape const& GetShape() const { return shape_; }
    DataType GetDataType() const { return dtype_; }
    int64_t NumElements() const { return ShapeNumElements(shape_); }
    size_t NumBytes() const { return data_.size(); }
    int Rank() const { return static_cast<int>(shape_.size()); }
    bool Empty() const { return data_.empty() && shape_.empty(); }

    // 类型化数据访问，debug assert 类型匹配。
    template <typename T>
    T* Data() {
        assert(sizeof(T) == DataTypeSize(dtype_));
        return reinterpret_cast<T*>(data_.data());
    }

    template <typename T>
    T const* Data() const {
        assert(sizeof(T) == DataTypeSize(dtype_));
        return reinterpret_cast<T const*>(data_.data());
    }

    template <typename T>
    T& At(int64_t flat_index) {
        assert(flat_index >= 0 && flat_index < NumElements());
        return Data<T>()[flat_index];
    }

    template <typename T>
    T const& At(int64_t flat_index) const {
        assert(flat_index >= 0 && flat_index < NumElements());
        return Data<T>()[flat_index];
    }

    // 原始字节访问，不检查 dtype，用于 memcpy 等类型无关操作。
    uint8_t* RawData() { return data_.data(); }
    uint8_t const* RawData() const { return data_.data(); }

    // 零拷贝 reshape，仅更新 shape/strides。元素总数必须不变，否则返回 false。
    bool Reshape(Shape new_shape);

    // 深拷贝。
    Tensor Clone() const;

private:
    Shape shape_;
    std::vector<int64_t> strides_;
    DataType dtype_ = DataType::kUndefined;
    std::vector<uint8_t> data_;
};

}  // namespace onnx_runner

// fmt::formatter 特化：Tensor(float32, [8, 1, 5, 5])
template <>
struct fmt::formatter<onnx_runner::Tensor> {
    constexpr auto parse(format_parse_context& ctx) { return ctx.begin(); }

    template <typename FormatContext>
    auto format(onnx_runner::Tensor const& t, FormatContext& ctx) const {
        auto out = fmt::format_to(ctx.out(), "Tensor({}, [",
                                  onnx_runner::DataTypeName(t.GetDataType()));
        for (int i = 0; i < t.Rank(); ++i) {
            if (i > 0) out = fmt::format_to(out, ", ");
            out = fmt::format_to(out, "{}", t.GetShape()[i]);
        }
        return fmt::format_to(out, "])");
    }
};
