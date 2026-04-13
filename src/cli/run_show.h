// --show 模式：打印模型详细信息。
#pragma once

namespace onnx {
class ModelProto;
}

namespace onnx_runner {

class Graph;

int RunShow(Graph const& graph, onnx::ModelProto const& model);

}  // namespace onnx_runner
