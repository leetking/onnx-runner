// Benchmark 模式。
#pragma once

namespace onnx_runner {

class Graph;
struct Options;

int RunBench(Graph const& graph, Options const& opts);

}  // namespace onnx_runner
