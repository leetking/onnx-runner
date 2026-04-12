// Op 追踪展示工具。
#pragma once

#include <vector>

#include "spdlog/spdlog.h"

namespace onnx_runner {

struct OpTrace;

// 打印 Op 追踪摘要：按耗时降序排列的 top N 算子，含输入/输出 dtype+shape。
void PrintTraceSummary(std::vector<OpTrace> const& traces, int top_n=10,
                       spdlog::level::level_enum level=spdlog::level::debug);

}  // namespace onnx_runner
