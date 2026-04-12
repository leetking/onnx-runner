// 推理会话。加载权重，按拓扑序执行算子。
#pragma once

#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "tensor/tensor.h"

namespace onnx_runner {

class Graph;

// 单个张量的元信息摘要（dtype + shape）。
struct TensorMeta {
    DataType dtype = DataType::kUndefined;
    Shape shape;
};

// 单个算子的执行追踪记录。
struct OpTrace {
    int index;
    std::string op_type;
    std::string name;
    double elapsed_ms;
    std::vector<TensorMeta> inputs;
    std::vector<TensorMeta> outputs;
};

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
    // timings 非空时收集每个算子的执行耗时。
    bool Run(std::string_view backend="cpu", std::vector<OpTrace>* traces=nullptr);

    // 清除非 initializer 的中间张量，保留权重，准备下一次推理。
    void Reset();

    // 获取输出张量，不存在返回 nullptr。
    Tensor const* GetOutput(std::string const& name) const;

private:
    // 传递式常量折叠：沿拓扑序执行所有输入均已知的节点，结果存入 tensors_，
    // 从运行时拓扑序中移除。
    bool FoldConstants();

    Graph const* graph_ = nullptr;
    std::unordered_map<std::string, Tensor> tensors_;
    std::vector<int> runtime_topo_;                          // 折叠后的运行时拓扑序
    std::unordered_set<std::string_view> folded_names_;      // 折叠产生的张量名，Reset 时保留
};

}  // namespace onnx_runner
