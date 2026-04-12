// Op Timing 展示工具实现。
#include "cli/timing.h"

#include <algorithm>
#include <numeric>
#include <ranges>
#include <vector>

#include "spdlog/spdlog.h"

#include "runtime/session.h"

namespace onnx_runner {

void PrintTimingSummary(std::vector<OpTiming> const& timings, int top_n,
                        spdlog::level::level_enum level)
{
    if (timings.empty()) return;

    double total_ms = std::accumulate(
        timings.begin(), timings.end(), 0.0,
        [](double sum, OpTiming const& t) { return sum + t.elapsed_ms; });

    auto sorted = timings;
    std::ranges::sort(sorted, std::ranges::greater{}, &OpTiming::elapsed_ms);

    spdlog::log(level, "Op timing ({} ops, total {:.3f} ms):", timings.size(), total_ms);
    int shown = 0;
    for (auto const& t : sorted) {
        if (shown >= top_n) break;
        double pct = total_ms > 0 ? t.elapsed_ms / total_ms * 100.0 : 0.0;
        spdlog::log(level, "  [{:>4d}] {:<16s} {:>8.3f} ms  {:>5.1f}%  {}",
                    t.index, t.op_type, t.elapsed_ms, pct, t.name);
        ++shown;
    }
}

}  // namespace onnx_runner
