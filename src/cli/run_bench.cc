// Benchmark 模式实现。
#include "cli/run_bench.h"

#include <algorithm>
#include <chrono>
#include <numeric>
#include <string>
#include <unordered_map>
#include <vector>

#include "spdlog/spdlog.h"

#include "cli/input_loader.h"
#include "cli/kv_cache.h"
#include "cli/options.h"
#include "onnx/graph.h"
#include "runtime/session.h"

namespace onnx_runner {

// 为 bench 迭代准备输入：加载文件输入或 dummy 输入，
// 对 KV-Cache 模型自动注入空 past / attention_mask / position_ids。
static bool PrepareInputs(Graph const& graph, Options const& opts,
                          KvCacheMapping const& kv_mapping, Session& session)
{
    int64_t input_seq_len = 0;

    if (!opts.input_path.empty()) {
        if (LoadInputs(opts.input_path, graph, session) < 0) return false;
    } else {
        LoadDummyInputs(graph, session);
    }

    // 从已设置的输入中提取 seq_len
    for (auto const& name : graph.InputNames()) {
        if (name == "input_ids" || name == "input1") {
            auto const* t = session.GetOutput(name);
            if (t) input_seq_len = t->GetShape().back();
            break;
        }
    }
    if (input_seq_len == 0) input_seq_len = 1;

    if (kv_mapping.HasKvCache()) {
        SetEmptyKvCacheInputs(kv_mapping, session, input_seq_len);
    }

    return true;
}

int RunBench(Graph const& graph, Options const& opts)
{
    using Clock = std::chrono::steady_clock;

    auto kv_mapping = DetectKvCache(graph);

    spdlog::info("Benchmark: {} iterations, backend={}", opts.bench, opts.backend);
    if (!opts.input_path.empty()) {
        spdlog::info("Input:     {}", opts.input_path);
    } else {
        spdlog::info("Input:     (zeros)");
    }
    if (kv_mapping.HasKvCache()) {
        spdlog::info("KV-Cache:  {} pairs (empty past for bench)", kv_mapping.present_to_past.size());
    }
    spdlog::info("");

    // warmup
    {
        Session session;
        if (!Session::Build(graph, session)) return 1;
        if (!PrepareInputs(graph, opts, kv_mapping, session)) return 1;
        session.Run(opts.backend);
    }

    std::vector<double> durations;
    durations.reserve(opts.bench);

    struct NodeStats {
        int index;
        std::string op_type;
        std::string name;
        double total_ms = 0.0;
    };
    std::unordered_map<int, NodeStats> node_stats;

    struct TypeStats {
        double total_ms = 0.0;
        int count = 0;
    };
    std::unordered_map<std::string, TypeStats> type_stats;

    for (int iter = 0; iter < opts.bench; ++iter) {
        Session session;
        if (!Session::Build(graph, session)) {
            spdlog::error("session build failed at iteration {}", iter);
            return 1;
        }

        if (!PrepareInputs(graph, opts, kv_mapping, session)) return 1;

        std::vector<OpTiming> timings;

        spdlog::set_level(spdlog::level::warn);
        auto t0 = Clock::now();
        if (!session.Run(opts.backend, &timings)) {
            spdlog::set_level(opts.verbose >= 2 ? spdlog::level::trace
                              : opts.verbose >= 1 ? spdlog::level::debug
                              : spdlog::level::info);
            spdlog::error("iteration {} failed", iter);
            return 1;
        }
        auto t1 = Clock::now();
        spdlog::set_level(opts.verbose >= 2 ? spdlog::level::trace
                          : opts.verbose >= 1 ? spdlog::level::debug
                          : spdlog::level::info);

        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        durations.push_back(ms);
        spdlog::info("  [{:>3d}/{:>3d}] {:.3f} ms", iter + 1, opts.bench, ms);

        for (auto const& t : timings) {
            auto& ns = node_stats[t.index];
            if (ns.op_type.empty()) {
                ns.index = t.index;
                ns.op_type = t.op_type;
                ns.name = t.name;
            }
            ns.total_ms += t.elapsed_ms;
        }
    }

    // 构建类型聚合
    for (auto const& [idx, ns] : node_stats) {
        auto& ts = type_stats[ns.op_type];
        ts.total_ms += ns.total_ms / opts.bench;
        ++ts.count;
    }

    // 总体耗时统计
    std::sort(durations.begin(), durations.end());
    double sum = std::accumulate(durations.begin(), durations.end(), 0.0);
    double mean = sum / static_cast<double>(durations.size());
    double median = durations[durations.size() / 2];
    double p95 = durations[static_cast<size_t>(durations.size() * 0.95)];

    spdlog::info("");
    spdlog::info("Results ({} iterations):", opts.bench);
    spdlog::info("  mean:   {:>10.3f} ms", mean);
    spdlog::info("  median: {:>10.3f} ms", median);
    spdlog::info("  min:    {:>10.3f} ms", durations.front());
    spdlog::info("  max:    {:>10.3f} ms", durations.back());
    spdlog::info("  p95:    {:>10.3f} ms", p95);

    // 按算子类型统计
    std::vector<std::pair<std::string, TypeStats>> type_vec(type_stats.begin(), type_stats.end());
    std::sort(type_vec.begin(), type_vec.end(),
              [](auto const& a, auto const& b) { return a.second.total_ms > b.second.total_ms; });

    double total_op_ms = std::accumulate(
        type_vec.begin(), type_vec.end(), 0.0,
        [](double s, auto const& p) { return s + p.second.total_ms; });

    spdlog::info("");
    spdlog::info("Op type breakdown (avg per iteration, total {:.3f} ms):", total_op_ms);
    for (auto const& [op_type, ts] : type_vec) {
        double pct = total_op_ms > 0 ? ts.total_ms / total_op_ms * 100.0 : 0.0;
        spdlog::info("  {:<20s} {:>3d} nodes  {:>8.3f} ms  {:>5.1f}%",
                     op_type, ts.count, ts.total_ms, pct);
    }

    // 按算子实例 top-10
    std::vector<NodeStats const*> node_vec;
    node_vec.reserve(node_stats.size());
    for (auto const& [idx, ns] : node_stats) {
        node_vec.push_back(&ns);
    }
    std::sort(node_vec.begin(), node_vec.end(),
              [](auto const* a, auto const* b) { return a->total_ms > b->total_ms; });

    spdlog::info("");
    spdlog::info("Top 10 ops (avg per iteration):");
    int shown = 0;
    for (auto const* ns : node_vec) {
        if (shown >= 10) break;
        double avg = ns->total_ms / opts.bench;
        double pct = total_op_ms > 0 ? avg / total_op_ms * 100.0 : 0.0;
        spdlog::info("  [{:>4d}] {:<16s} {:>8.3f} ms  {:>5.1f}%  {}",
                     ns->index, ns->op_type, avg, pct, ns->name);
        ++shown;
    }

    return 0;
}

}  // namespace onnx_runner
