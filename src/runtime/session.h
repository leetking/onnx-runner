// 推理会话。加载权重，按拓扑序执行算子。
#pragma once

#include <string>
#include <unordered_map>

#include "tensor/tensor.h"

namespace onnx_runner {

class Graph;

// 推理会话，管理张量生命周期并驱动算子执行。
//
// 使用方式：
//   Session session;
//   Session::Build(graph, session);
//   session.SetInput("Input3", input_tensor);
//   session.Run("cpu");
//   auto* output = session.GetOutput("Plus214_Output_0");
class Session
{
public:
    Session() = default;

    // 从 Graph 构建 Session，加载 initializer 权重到 tensors_。
    static bool Build(Graph const& graph, Session& session);

    // 设置外部输入张量。
    bool SetInput(std::string const& name, Tensor tensor);

    // 按拓扑序执行所有节点。未注册的算子跳过并警告。
    // backend 指定后端名称（"cpu", "vulkan" 等），找不到时 fallback 到 "cpu"。
    bool Run(std::string_view backend="cpu");

    // 获取输出张量，不存在返回 nullptr。
    Tensor const* GetOutput(std::string const& name) const;

private:
    Graph const* graph_ = nullptr;
    std::unordered_map<std::string, Tensor> tensors_;
};

}  // namespace onnx_runner
