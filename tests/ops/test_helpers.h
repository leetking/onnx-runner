// 算子测试辅助工具。
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "gtest/gtest.h"

#include "onnx/graph.h"
#include "ops/op_registry.h"
#include "tensor/tensor.h"

namespace onnx_runner {
namespace test {

// 从 initializer_list 构造指定 shape 和数据的张量。
template <typename T>
Tensor MakeTensor(Shape shape, std::initializer_list<T> data)
{
    DataType dtype = DataType::kUndefined;
    if constexpr (std::is_same_v<T, float>) {
        dtype = DataType::kFloat32;
    } else if constexpr (std::is_same_v<T, double>) {
        dtype = DataType::kDouble;
    } else if constexpr (std::is_same_v<T, int32_t>) {
        dtype = DataType::kInt32;
    } else if constexpr (std::is_same_v<T, int64_t>) {
        dtype = DataType::kInt64;
    } else if constexpr (std::is_same_v<T, bool>) {
        dtype = DataType::kBool;
    } else if constexpr (std::is_same_v<T, uint8_t>) {
        dtype = DataType::kUint8;
    } else if constexpr (std::is_same_v<T, int8_t>) {
        dtype = DataType::kInt8;
    } else {
        static_assert(!std::is_same_v<T, T>, "unsupported tensor element type");
    }

    Tensor t(shape, dtype);
    auto num = t.NumElements();
    EXPECT_EQ(static_cast<int64_t>(data.size()), num);
    std::memcpy(t.RawData(), std::data(data), num * sizeof(T));
    return t;
}

// 构造空 Node（无属性）。
inline Node MakeNode(std::string_view op_type)
{
    Node node{};
    node.op_type = std::string(op_type);
    return node;
}

// 设置 int64 属性。
inline void SetIntAttr(Node& node, std::string const& name, int64_t val)
{
    onnx::AttributeProto attr;
    attr.set_name(name);
    attr.set_type(onnx::AttributeProto::INT);
    attr.set_i(val);
    node.attributes[name] = std::move(attr);
}

// 设置 float 属性。
inline void SetFloatAttr(Node& node, std::string const& name, float val)
{
    onnx::AttributeProto attr;
    attr.set_name(name);
    attr.set_type(onnx::AttributeProto::FLOAT);
    attr.set_f(val);
    node.attributes[name] = std::move(attr);
}

// 设置 string 属性。
inline void SetStringAttr(Node& node, std::string const& name, std::string const& val)
{
    onnx::AttributeProto attr;
    attr.set_name(name);
    attr.set_type(onnx::AttributeProto::STRING);
    attr.set_s(val);
    node.attributes[name] = std::move(attr);
}

// 设置 int64 列表属性。
inline void SetIntsAttr(Node& node, std::string const& name, std::vector<int64_t> const& vals)
{
    onnx::AttributeProto attr;
    attr.set_name(name);
    attr.set_type(onnx::AttributeProto::INTS);
    for (auto v : vals) attr.add_ints(v);
    node.attributes[name] = std::move(attr);
}

// 设置 TensorProto 属性（用于 Constant / ConstantOfShape 的 value）。
inline void SetTensorAttr(Node& node, std::string const& name, onnx::TensorProto const& proto)
{
    onnx::AttributeProto attr;
    attr.set_name(name);
    attr.set_type(onnx::AttributeProto::TENSOR);
    *attr.mutable_t() = proto;
    node.attributes[name] = std::move(attr);
}

// 从 OpRegistry 创建算子实例（默认 cpu 后端）。
inline std::unique_ptr<Operator> CreateOp(std::string_view op_type)
{
    auto op = OpRegistry::Instance().Create(op_type);
    EXPECT_NE(op, nullptr) << "failed to create op: " << op_type;
    return op;
}

// 从 OpRegistry 创建指定后端的算子实例。
inline std::unique_ptr<Operator> CreateOp(std::string_view op_type, Backend backend)
{
    auto op = OpRegistry::Instance().Create(op_type, backend);
    EXPECT_NE(op, nullptr) << "failed to create op: " << op_type;
    return op;
}

// 逐元素浮点近似比较。
inline void ExpectClose(Tensor const& tensor, std::initializer_list<float> expected, float atol=1e-5f)
{
    auto n = tensor.NumElements();
    ASSERT_EQ(n, static_cast<int64_t>(expected.size()));
    float const* actual = tensor.Data<float>();
    auto it = expected.begin();
    for (int64_t i = 0; i < n; ++i, ++it) {
        EXPECT_NEAR(actual[i], *it, atol) << "mismatch at index " << i;
    }
}

// 逐元素 double 近似比较。
inline void ExpectCloseDouble(Tensor const& tensor, std::initializer_list<double> expected, double atol=1e-9)
{
    auto n = tensor.NumElements();
    ASSERT_EQ(n, static_cast<int64_t>(expected.size()));
    double const* actual = tensor.Data<double>();
    auto it = expected.begin();
    for (int64_t i = 0; i < n; ++i, ++it) {
        EXPECT_NEAR(actual[i], *it, atol) << "mismatch at index " << i;
    }
}

// 逐元素精确比较。
template <typename T>
void ExpectEqual(Tensor const& tensor, std::initializer_list<T> expected)
{
    auto n = tensor.NumElements();
    ASSERT_EQ(n, static_cast<int64_t>(expected.size()));
    T const* actual = tensor.Data<T>();
    auto it = expected.begin();
    for (int64_t i = 0; i < n; ++i, ++it) {
        EXPECT_EQ(actual[i], *it) << "mismatch at index " << i;
    }
}

// 校验张量 shape。
inline void ExpectShape(Tensor const& tensor, Shape const& expected)
{
    EXPECT_EQ(tensor.GetShape(), expected);
}

}  // namespace test
}  // namespace onnx_runner
