// 算子注册表。全局单例，按 op_type + backend 注册/查找算子工厂函数。
#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>

#include "ops/operator.h"

namespace onnx_runner {

using OpFactory = std::function<std::unique_ptr<Operator>()>;

// 支持的计算后端枚举。用作内层数组下标，紧凑存储。
enum class Backend : uint8_t {
    kCpu = 0,
    kVulkan,
    kCount,  // 哨兵，表示后端总数
};

inline constexpr std::size_t kBackendCount = static_cast<std::size_t>(Backend::kCount);

// 后端名称 → 枚举值。
Backend BackendFromName(std::string_view name);

// 算子注册表，全局单例。支持多后端，查找时若指定后端无匹配则 fallback 到 cpu。
//
// 使用方式：
//   OpRegistry::Instance().Register(Backend::kCpu, "Add", []{ return std::make_unique<AddOp>(); });
//   auto op = OpRegistry::Instance().Create("Add");                 // 使用 cpu
//   auto op = OpRegistry::Instance().Create("Add", Backend::kVulkan);  // fallback to cpu
//
// 或通过 REGISTER_OP / REGISTER_OP_BACKEND 宏在 .cc 文件中自动注册。
class OpRegistry
{
public:
    static OpRegistry& Instance();

    void Register(Backend backend, std::string_view op_type, OpFactory factory);
    std::unique_ptr<Operator> Create(std::string_view op_type, Backend backend=Backend::kCpu) const;
    bool Contains(std::string_view op_type, Backend backend=Backend::kCpu) const;

private:
    OpRegistry() = default;

    // op_type → [Backend::kCount] factories
    using BackendFactories = std::array<OpFactory, kBackendCount>;
    std::unordered_map<std::string, BackendFactories> ops_;
};

}  // namespace onnx_runner

// 在 .cc 文件中使用，自动注册算子到全局注册表。
// 用法：
//   REGISTER_OP(onnx_runner::AddOp);                        // 注册到 cpu
//   REGISTER_OP_BACKEND(kVulkan, onnx_runner::VulkanMatMul); // 注册到 vulkan
// 要求 OpClass 实现了 OpType() 方法。
#define REGISTER_OP_CONCAT_(a, b) a##b
#define REGISTER_OP_CONCAT(a, b) REGISTER_OP_CONCAT_(a, b)
#define REGISTER_OP_BACKEND(BackendEnum, OpClass)                               \
    static auto const REGISTER_OP_CONCAT(g_register_, __LINE__) = [] {          \
        ::onnx_runner::OpRegistry::Instance().Register(                         \
            ::onnx_runner::Backend::BackendEnum, OpClass().OpType(),            \
            [] { return std::make_unique<OpClass>(); });                        \
        return 0;                                                               \
    }()

#define REGISTER_OP(OpClass) REGISTER_OP_BACKEND(kCpu, OpClass)
