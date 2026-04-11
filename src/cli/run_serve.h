// --serve 模式：常驻进程，循环处理推理请求。
#pragma once

namespace onnx_runner {

class Graph;
struct Options;

int RunServe(Graph const& graph, Options const& opts);

}  // namespace onnx_runner
