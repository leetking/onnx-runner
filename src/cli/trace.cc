// Op 追踪展示工具实现。
#include "cli/trace.h"

#include <algorithm>
#include <numeric>
#include <ranges>

#include "spdlog/spdlog.h"

#include "runtime/session.h"
#include "tensor/tensor.h"

namespace onnx_runner {

void PrintTraceSummary(std::vector<OpTrace> const& traces, int top_n,
                        spdlog::level::level_enum level)
{
    if (traces.empty()) return;

    double total_ms = std::accumulate(
        traces.begin(), traces.end(), 0.0,
        [](double sum, OpTrace const& t) { return sum + t.elapsed_ms; });

    auto sorted = traces;
    std::ranges::sort(sorted, std::ranges::greater{}, &OpTrace::elapsed_ms);

    spdlog::log(level, "Op timing ({} ops, total {:.3f} ms):", traces.size(), total_ms);
    int shown = 0;
    for (auto const& t : sorted) {
        if (shown >= top_n) break;
        double pct = total_ms > 0 ? t.elapsed_ms / total_ms * 100.0 : 0.0;

        std::string line = fmt::format("  [{:>4d}] {:<16s} {:>8.3f} ms  {:>5.1f}%  {}",
                                       t.index, t.op_type, t.elapsed_ms, pct, t.name);

        if (!t.inputs.empty() || !t.outputs.empty()) {
            line.append("\n         in:");
            for (auto const& meta : t.inputs) {
                if (meta.dtype == DataType::kUndefined) {
                    line.append(" null");
                } else {
                    line.append(fmt::format(" {}{}", DataTypeName(meta.dtype), FormatShape(meta.shape)));
                }
            }
            line.append("  out:");
            for (auto const& meta : t.outputs) {
                line.append(fmt::format(" {}{}", DataTypeName(meta.dtype), FormatShape(meta.shape)));
            }
        }

        spdlog::log(level, "{}", line);
        ++shown;
    }
}

}  // namespace onnx_runner
