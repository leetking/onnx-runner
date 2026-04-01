// OpRegistry 实现。
#include "ops/op_registry.h"

#include "spdlog/spdlog.h"

namespace onnx_runner {

Backend BackendFromName(std::string_view name)
{
    if (name == "cpu") return Backend::kCpu;
    if (name == "vulkan") return Backend::kVulkan;
    spdlog::error("OpRegistry: unknown backend '{}'", name);
    return Backend::kCpu;
}

OpRegistry& OpRegistry::Instance()
{
    static OpRegistry instance;
    return instance;
}

void OpRegistry::Register(Backend backend, std::string_view op_type, OpFactory factory)
{
    auto idx = static_cast<std::size_t>(backend);
    auto op_key = std::string(op_type);
    auto& backends = ops_[op_key];
    if (backends[idx]) {
        spdlog::warn("OpRegistry: duplicate registration for '{}' on backend {}", op_type, idx);
        return;
    }
    backends[idx] = std::move(factory);
}

std::unique_ptr<Operator> OpRegistry::Create(std::string_view op_type, Backend backend) const
{
    auto it = ops_.find(std::string(op_type));
    if (it == ops_.end()) {
        return nullptr;
    }

    auto idx = static_cast<std::size_t>(backend);
    auto const& backends = it->second;

    // 先查指定后端
    if (backends[idx]) {
        return backends[idx]();
    }

    // Fallback 到 cpu
    if (backend != Backend::kCpu && backends[static_cast<std::size_t>(Backend::kCpu)]) {
        return backends[static_cast<std::size_t>(Backend::kCpu)]();
    }

    return nullptr;
}

bool OpRegistry::Contains(std::string_view op_type, Backend backend) const
{
    auto it = ops_.find(std::string(op_type));
    if (it == ops_.end()) {
        return false;
    }

    auto idx = static_cast<std::size_t>(backend);
    auto const& backends = it->second;

    if (backends[idx]) return true;

    if (backend != Backend::kCpu && backends[static_cast<std::size_t>(Backend::kCpu)]) {
        return true;
    }

    return false;
}

}  // namespace onnx_runner
