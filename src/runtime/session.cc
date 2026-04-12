// Session 实现。
#include "runtime/session.h"

#include <algorithm>
#include <chrono>
#include <vector>

#include "spdlog/spdlog.h"

#include "onnx/graph.h"
#include "ops/op_registry.h"
#include "tensor/tensor.h"

namespace onnx_runner {

namespace {

// 从 tensors 中收集节点的输入张量指针。
// 所有非空输入都必须存在且非空，否则返回 nullopt。
std::optional<std::vector<Tensor const*>> CollectInputs(
    Node const& node,
    std::unordered_map<std::string, Tensor> const& tensors)
{
    std::vector<Tensor const*> inputs;
    for (auto const& name : node.inputs) {
        if (name.empty()) {
            inputs.push_back(nullptr);
            continue;
        }
        auto it = tensors.find(name);
        if (it == tensors.end() || it->second.Empty()) {
            return std::nullopt;
        }
        inputs.push_back(&it->second);
    }
    return inputs;
}

// 为节点的输出在 tensors 中分配占位并返回指针列表。
std::vector<Tensor*> PrepareOutputs(
    Node const& node,
    std::unordered_map<std::string, Tensor>& tensors)
{
    std::vector<Tensor*> outputs;
    for (auto const& name : node.outputs) {
        outputs.push_back(&tensors[name]);
    }
    return outputs;
}

}  // namespace

bool Session::Build(Graph const& graph, Session& session)
{
    session.graph_ = &graph;

    // 加载 initializer 权重
    for (auto const& [name, proto_ptr] : graph.Initializers()) {
        auto tensor = Tensor::FromProto(*proto_ptr);
        if (!tensor) {
            spdlog::error("Session::Build: failed to load initializer '{}'", name);
            return false;
        }
        session.tensors_[name] = std::move(*tensor);
    }

    spdlog::debug("Session: loaded {} initializers", graph.Initializers().size());

    if (!session.FoldConstants()) {
        spdlog::error("Session::Build: constant folding failed");
        return false;
    }

    return true;
}

bool Session::SetInput(std::string const& name, Tensor tensor)
{
    tensors_[name] = std::move(tensor);
    return true;
}

bool Session::Run(std::string_view backend, std::vector<OpTrace>* traces)
{
    using Clock = std::chrono::steady_clock;

    auto const& nodes = graph_->Nodes();
    auto const& registry = OpRegistry::Instance();

    std::vector<OpTrace> local_traces;
    auto& dest = traces ? *traces : local_traces;
    dest.clear();
    dest.reserve(runtime_topo_.size());

    auto backend_type = BackendFromName(backend);
    for (int idx : runtime_topo_) {
        auto const& node = nodes[idx];

        auto op = registry.Create(node.op_type, backend_type);
        if (!op) {
            spdlog::warn("[{}] {} ({}): unregistered op",
                       node.index, node.op_type, node.name);
            continue;
        }

        auto inputs = CollectInputs(node, tensors_);
        if (!inputs) {
            spdlog::warn("[SKIP] [{}] {} ({}): missing input",
                         node.index, node.op_type, node.name);
            continue;
        }

        auto outputs = PrepareOutputs(node, tensors_);

        auto t0 = Clock::now();
        if (!op->Compute(*inputs, outputs, node)) {
            spdlog::error("[FAIL] [{}] {} ({}): Compute failed",
                          node.index, node.op_type, node.name);
            return false;
        }
        auto t1 = Clock::now();
        double elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        OpTrace trace{node.index, node.op_type, node.name, elapsed_ms, {}, {}};
        for (auto const* in : *inputs) {
            if (in) {
                trace.inputs.push_back({in->GetDataType(), in->GetShape()});
            } else {
                trace.inputs.push_back({});
            }
        }
        for (auto const* out : outputs) {
            trace.outputs.push_back({out->GetDataType(), out->GetShape()});
        }
        dest.push_back(std::move(trace));

        spdlog::trace("[{}] {} ({}) {:.3f}ms", node.index, node.op_type, node.name, elapsed_ms);
    }

    return true;
}

Tensor const* Session::GetOutput(std::string const& name) const
{
    auto it = tensors_.find(name);
    if (it == tensors_.end()) return nullptr;
    return &it->second;
}

void Session::Reset()
{
    auto const& inits = graph_->Initializers();
    std::erase_if(tensors_, [&](auto const& pair) {
        return !inits.contains(pair.first) && !folded_names_.contains(pair.first);
    });
}

bool Session::FoldConstants()
{
    auto const& nodes = graph_->Nodes();
    auto const& registry = OpRegistry::Instance();

    // 已知常量张量集合，初始为所有 initializer。
    // 引用的字符串均由 Graph 持有，生命周期覆盖本函数。
    std::unordered_set<std::string_view> const_set;
    for (auto const& [name, _] : graph_->Initializers()) {
        const_set.insert(name);
    }

    auto is_const_input = [&](std::string const& name) {
        return name.empty() || const_set.contains(name);
    };

    int folded_count = 0;
    for (int idx : graph_->TopoOrder()) {
        auto const& node = nodes[idx];

        if (!std::ranges::all_of(node.inputs, is_const_input)) {
            runtime_topo_.push_back(idx);
            continue;
        }

        auto op = registry.Create(node.op_type, Backend::kCpu);
        if (!op) {
            runtime_topo_.push_back(idx);
            continue;
        }

        auto inputs = CollectInputs(node, tensors_);
        auto outputs = PrepareOutputs(node, tensors_);

        if (!op->Compute(*inputs, outputs, node)) {
            spdlog::warn("constant folding failed for [{}] {} ({}), deferring to runtime",
                         node.index, node.op_type, node.name);
            for (auto const& out_name : node.outputs) {
                tensors_.erase(out_name);
            }
            runtime_topo_.push_back(idx);
            continue;
        }

        for (auto const& out_name : node.outputs) {
            const_set.insert(out_name);
            folded_names_.insert(out_name);
        }
        ++folded_count;
        spdlog::debug("  folded: [{}] {} ({})", node.index, node.op_type, node.name);
    }

    spdlog::debug("Session: folded {} / {} nodes, {} remaining",
                  folded_count, graph_->TopoOrder().size(), runtime_topo_.size());
    return true;
}

}  // namespace onnx_runner
