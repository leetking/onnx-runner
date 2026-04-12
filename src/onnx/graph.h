// 计算图内部表示。将 onnx::GraphProto 转换为引擎内部的 Node/TensorInfo/Graph 结构，
// 建立节点间连接关系并支持拓扑排序。
#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "onnx.pb.h"

namespace onnx_runner {

enum class DataType : int;

// 计算图中的一个算子节点。
struct Node {
    int index;                                                   // 图中的序号
    std::string name;                                            // 节点名（可为空）
    std::string op_type;                                         // 算子类型："Conv", "Relu" ...
    std::vector<std::string> inputs;                             // 输入张量名
    std::vector<std::string> outputs;                            // 输出张量名
    std::unordered_map<std::string, onnx::AttributeProto> attributes;  // 算子属性
};

// 描述图中每个张量的元信息。
struct TensorInfo {
    std::string name;
    DataType data_type = DataType(0);
    std::vector<int64_t> shape;    // 维度（可含 -1 表示动态）
    int producer = -1;             // 产生此张量的节点 index，-1 表示外部输入/initializer
    std::vector<int> consumers;    // 消费此张量的节点 index 列表
};

// 计算图内部表示，隔离 protobuf 类型。
//
// 通过 Graph::Build(GraphProto) 工厂方法构造，内部执行：
//   1. 提取 initializer / input / output
//   2. 构建 Node 对象并关联 producer/consumer
//   3. Kahn 算法拓扑排序
class Graph {
public:
    Graph() = default;

    // 从 GraphProto 构建内部图表示。失败返回 false。
    static bool Build(onnx::GraphProto const& proto, Graph& graph);

    std::string const& Name() const { return name_; }
    std::vector<Node> const& Nodes() const { return nodes_; }
    std::unordered_map<std::string, TensorInfo> const& TensorMap() const { return tensor_map_; }
    std::vector<std::string> const& InputNames() const { return input_names_; }
    std::vector<std::string> const& OutputNames() const { return output_names_; }
    std::unordered_map<std::string, onnx::TensorProto const*> const& Initializers() const { return initializers_; }
    std::vector<int> const& TopoOrder() const { return topo_order_; }

private:
    // Kahn 算法拓扑排序，结果写入 topo_order_。失败返回 false（存在环）。
    bool TopologicalSort();

    std::string name_;
    std::vector<Node> nodes_;                                            // 按原始顺序
    std::unordered_map<std::string, TensorInfo> tensor_map_;             // 张量名 → 元信息
    std::vector<std::string> input_names_;                               // 图外部输入名
    std::vector<std::string> output_names_;                              // 图外部输出名
    std::unordered_map<std::string, onnx::TensorProto const*> initializers_;  // 权重指针
    std::vector<int> topo_order_;                                        // 拓扑排序后的节点 index
};

}  // namespace onnx_runner
