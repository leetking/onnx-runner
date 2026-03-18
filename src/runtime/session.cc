// Session 实现。
#include "runtime/session.h"

#include <vector>

#include "fmt/core.h"

#include "onnx/graph.h"
#include "ops/op_registry.h"
#include "tensor/tensor.h"

namespace onnx_runner {

bool Session::Build(Graph const& graph, Session& session)
{
    session.graph_ = &graph;

    // 加载 initializer 权重
    for (auto const& [name, proto_ptr] : graph.Initializers()) {
        auto tensor = Tensor::FromProto(*proto_ptr);
        if (!tensor) {
            fmt::print(stderr, "Session::Build: failed to load initializer '{}'\n", name);
            return false;
        }
        session.tensors_[name] = std::move(*tensor);
    }

    fmt::print("Session: loaded {} initializers\n", graph.Initializers().size());
    return true;
}

bool Session::SetInput(std::string const& name, Tensor tensor)
{
    tensors_[name] = std::move(tensor);
    return true;
}

bool Session::Run()
{
    auto const& nodes = graph_->Nodes();
    auto const& registry = OpRegistry::Instance();

    for (int idx : graph_->TopoOrder()) {
        auto const& node = nodes[idx];

        // 创建算子
        auto op = registry.Create(node.op_type);
        if (!op) {
            fmt::print(stderr, "  [SKIP] [{}] {} ({}): unregistered op\n",
                       node.index, node.op_type, node.name);
            continue;
        }

        // 收集输入
        std::vector<Tensor const*> inputs;
        bool inputs_ready = true;
        for (auto const& in_name : node.inputs) {
            if (in_name.empty()) {
                inputs.push_back(nullptr);
                continue;
            }
            auto it = tensors_.find(in_name);
            if (it == tensors_.end() || it->second.Empty()) {
                fmt::print(stderr, "  [SKIP] [{}] {} ({}): missing input '{}'\n",
                           node.index, node.op_type, node.name, in_name);
                inputs_ready = false;
                break;
            }
            inputs.push_back(&it->second);
        }
        if (!inputs_ready) continue;

        // 准备输出：在 tensors_ 中插入空 Tensor，收集指针
        std::vector<Tensor*> outputs;
        for (auto const& out_name : node.outputs) {
            auto& t = tensors_[out_name];
            outputs.push_back(&t);
        }

        // 执行算子
        if (!op->Compute(inputs, outputs, node)) {
            fmt::print(stderr, "  [FAIL] [{}] {} ({}): Compute failed\n",
                       node.index, node.op_type, node.name);
            return false;
        }

        fmt::print("  [OK]   [{}] {} ({})", node.index, node.op_type, node.name);
        for (auto const& out_name : node.outputs) {
            auto it = tensors_.find(out_name);
            if (it != tensors_.end() && !it->second.Empty()) {
                fmt::print(" → {}", it->second);
            }
        }
        fmt::print("\n");
    }

    return true;
}

Tensor const* Session::GetOutput(std::string const& name) const
{
    auto it = tensors_.find(name);
    if (it == tensors_.end()) return nullptr;
    return &it->second;
}

}  // namespace onnx_runner
