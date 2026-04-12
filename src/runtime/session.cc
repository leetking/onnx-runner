// Session 实现。
#include "runtime/session.h"

#include <algorithm>
#include <chrono>
#include <numeric>
#include <vector>

#include "spdlog/fmt/fmt.h"
#include "spdlog/spdlog.h"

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
            spdlog::error("Session::Build: failed to load initializer '{}'", name);
            return false;
        }
        session.tensors_[name] = std::move(*tensor);
    }

    spdlog::debug("Session: loaded {} initializers", graph.Initializers().size());
    return true;
}

bool Session::SetInput(std::string const& name, Tensor tensor)
{
    tensors_[name] = std::move(tensor);
    return true;
}

bool Session::Run(std::string_view backend, std::vector<OpTiming>* timings)
{
    using Clock = std::chrono::steady_clock;

    auto const& nodes = graph_->Nodes();
    auto const& registry = OpRegistry::Instance();

    // 打印模型输入概要
    for (auto const& name : graph_->InputNames()) {
        auto it = tensors_.find(name);
        if (it != tensors_.end() && !it->second.Empty()) {
            spdlog::debug("  input:  {} {}", name, it->second);
        } else {
            spdlog::debug("  input:  {} (empty)", name);
        }
    }

    std::vector<OpTiming> local_timings;
    auto& dest = timings ? *timings : local_timings;
    dest.clear();
    dest.reserve(graph_->TopoOrder().size());

    auto backend_type = BackendFromName(backend);
    for (int idx : graph_->TopoOrder()) {
        auto const& node = nodes[idx];

        auto op = registry.Create(node.op_type, backend_type);
        if (!op) {
            spdlog::warn("[{}] {} ({}): unregistered op",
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
                spdlog::warn("[SKIP] [{}] {} ({}): missing input '{}'",
                             node.index, node.op_type, node.name, in_name);
                inputs_ready = false;
                break;
            }
            inputs.push_back(&it->second);
        }
        if (!inputs_ready) continue;

        std::vector<Tensor*> outputs;
        for (auto const& out_name : node.outputs) {
            auto& t = tensors_[out_name];
            outputs.push_back(&t);
        }

        // 计时执行
        auto t0 = Clock::now();
        if (!op->Compute(inputs, outputs, node)) {
            spdlog::error("[FAIL] [{}] {} ({}): Compute failed",
                          node.index, node.op_type, node.name);
            return false;
        }
        auto t1 = Clock::now();
        double elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        dest.push_back({node.index, node.op_type, node.name, elapsed_ms});

        std::string msg = fmt::format("  [OK]   [{}] {} ({}) {:.3f}ms",
                                      node.index, node.op_type, node.name, elapsed_ms);
        for (auto const& out_name : node.outputs) {
            auto it = tensors_.find(out_name);
            if (it != tensors_.end() && !it->second.Empty()) {
                msg += fmt::format(" → {}", it->second);
            }
        }
        spdlog::trace("{}", msg);
    }

    // 打印耗时排名
    if (!dest.empty()) {
        double total_ms = std::accumulate(
            dest.begin(), dest.end(), 0.0,
            [](double sum, OpTiming const& t) { return sum + t.elapsed_ms; });

        std::sort(dest.begin(), dest.end(),
                  [](OpTiming const& a, OpTiming const& b) { return a.elapsed_ms > b.elapsed_ms; });

        spdlog::debug("=== Op Timing (top 10, total {:.3f}ms) ===", total_ms);
        int shown = 0;
        for (auto const& t : dest) {
            if (shown >= 10) break;
            double pct = total_ms > 0 ? t.elapsed_ms / total_ms * 100.0 : 0.0;
            spdlog::debug("  [{:2d}] {:>12} {:>8.3f}ms {:5.1f}%  {}",
                         t.index, t.op_type, t.elapsed_ms, pct, t.name);
            ++shown;
        }
    }

    // 打印模型输出概要
    for (auto const& name : graph_->OutputNames()) {
        auto it = tensors_.find(name);
        if (it != tensors_.end() && !it->second.Empty()) {
            spdlog::debug("  output: {} {}", name, it->second);
        }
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
    for (auto it = tensors_.begin(); it != tensors_.end(); ) {
        if (inits.contains(it->first)) {
            ++it;
        } else {
            it = tensors_.erase(it);
        }
    }
}

}  // namespace onnx_runner
