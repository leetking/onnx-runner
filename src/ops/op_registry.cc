// OpRegistry 实现。
#include "ops/op_registry.h"

#include "fmt/core.h"

namespace onnx_runner {

OpRegistry& OpRegistry::Instance()
{
    static OpRegistry instance;
    return instance;
}

void OpRegistry::Register(std::string_view op_type, OpFactory factory)
{
    auto key = std::string(op_type);
    if (factories_.contains(key)) {
        fmt::print(stderr, "OpRegistry: duplicate registration for '{}'\n", op_type);
        return;
    }
    factories_[std::move(key)] = std::move(factory);
}

std::unique_ptr<Operator> OpRegistry::Create(std::string_view op_type) const
{
    auto it = factories_.find(std::string(op_type));
    if (it == factories_.end()) return nullptr;
    return it->second();
}

bool OpRegistry::Contains(std::string_view op_type) const
{
    return factories_.contains(std::string(op_type));
}

}  // namespace onnx_runner
