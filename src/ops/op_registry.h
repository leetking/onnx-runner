// 算子注册表。全局单例，按 op_type 注册/查找算子工厂函数。
#pragma once

#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>

#include "ops/operator.h"

namespace onnx_runner {

using OpFactory = std::function<std::unique_ptr<Operator>()>;

// 算子注册表，全局单例。
//
// 使用方式：
//   OpRegistry::Instance().Register("Add", []{ return std::make_unique<AddOp>(); });
//   auto op = OpRegistry::Instance().Create("Add");
//
// 或通过 REGISTER_OP 宏在 .cc 文件中自动注册。
class OpRegistry
{
public:
    static OpRegistry& Instance();

    void Register(std::string_view op_type, OpFactory factory);
    std::unique_ptr<Operator> Create(std::string_view op_type) const;
    bool Contains(std::string_view op_type) const;

private:
    OpRegistry() = default;
    std::unordered_map<std::string, OpFactory> factories_;
};

}  // namespace onnx_runner

// 在 .cc 文件中使用，自动注册算子到全局注册表。
// 用法：REGISTER_OP(onnx_runner::AddOp);
// 要求 OpClass 实现了 OpType() 方法。
#define REGISTER_OP_CONCAT_(a, b) a##b
#define REGISTER_OP_CONCAT(a, b) REGISTER_OP_CONCAT_(a, b)
#define REGISTER_OP(OpClass)                                                    \
    static auto const REGISTER_OP_CONCAT(g_register_, __LINE__) = [] {          \
        ::onnx_runner::OpRegistry::Instance().Register(                         \
            OpClass().OpType(),                                                 \
            [] { return std::make_unique<OpClass>(); });                        \
        return 0;                                                               \
    }()
