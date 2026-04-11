// 普通推理模式。
#pragma once

namespace onnx_runner {

class Graph;
struct Options;

int RunInfer(Graph const& graph, Options const& opts);

}  // namespace onnx_runner
