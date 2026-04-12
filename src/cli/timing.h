// Op Timing 展示工具。
#pragma once

#include <vector>

#include "spdlog/spdlog.h"

namespace onnx_runner {

struct OpTiming;

// 打印 Op Timing 摘要：按耗时降序排列的 top N 算子。
void PrintTimingSummary(std::vector<OpTiming> const& timings, int top_n=10,
                        spdlog::level::level_enum level=spdlog::level::debug);

}  // namespace onnx_runner
