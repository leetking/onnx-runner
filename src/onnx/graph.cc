// Graph 内部表示构建与拓扑排序实现。
#include "onnx/graph.h"

#include <algorithm>
#include <queue>

#include "spdlog/spdlog.h"

#include "tensor/tensor.h"

namespace onnx_runner {

namespace {

// 从 ValueInfoProto 提取张量元信息（data_type + shape）。
TensorInfo ExtractTensorInfo(onnx::ValueInfoProto const& vi)
{
    TensorInfo info;
    info.name = vi.name();

    auto const& tt = vi.type().tensor_type();
    info.data_type = static_cast<DataType>(tt.elem_type());
    if (info.data_type == DataType(0)) return info;

    for (int i = 0; i < tt.shape().dim_size(); ++i) {
        auto const& d = tt.shape().dim(i);
        info.shape.push_back(d.has_dim_value() ? d.dim_value() : -1);
    }
    return info;
}

}  // namespace

bool Graph::Build(onnx::GraphProto const& proto, Graph& graph)
{
    graph.name_ = proto.name();

    // 1. 提取 initializer → initializers_ map
    for (auto const& init : proto.initializer()) {
        graph.initializers_[init.name()] = &init;
    }

    // 2. 提取 input → input_names_ 和 tensor_map_
    //    ONNX 规范中 input 包含 initializer 对应的 ValueInfo，
    //    只将不在 initializer 中的视为真正的外部输入。
    for (auto const& vi : proto.input()) {
        auto info = ExtractTensorInfo(vi);
        graph.tensor_map_[vi.name()] = std::move(info);
        if (!graph.initializers_.contains(vi.name())) {
            graph.input_names_.push_back(vi.name());
        }
    }

    // 提取 output → output_names_ 和 tensor_map_
    for (auto const& vi : proto.output()) {
        if (!graph.tensor_map_.contains(vi.name())) {
            graph.tensor_map_[vi.name()] = ExtractTensorInfo(vi);
        }
        graph.output_names_.push_back(vi.name());
    }

    // 补充 value_info 中的中间张量元信息
    for (auto const& vi : proto.value_info()) {
        if (!graph.tensor_map_.contains(vi.name())) {
            graph.tensor_map_[vi.name()] = ExtractTensorInfo(vi);
        }
    }

    // 3. 遍历 node → 构建 Node 对象
    graph.nodes_.reserve(proto.node_size());
    for (int idx = 0; idx < proto.node_size(); ++idx) {
        auto& np = proto.node(idx);
        Node node;
        node.index = idx;
        node.name = np.name();
        node.op_type = np.op_type();

        for (auto const& name : np.input()) {
            node.inputs.push_back(name);
        }
        for (auto const& name : np.output()) {
            node.outputs.push_back(name);
        }
        for (auto const& attr : np.attribute()) {
            node.attributes[attr.name()] = attr;
        }

        // 更新 tensor_map_: 每个 output 张量的 producer
        for (auto const& out_name : node.outputs) {
            auto& ti = graph.tensor_map_[out_name];
            if (ti.name.empty()) {
                ti.name = out_name;
            }
            ti.producer = idx;
        }

        // 更新 tensor_map_: 每个 input 张量追加 consumer
        for (auto const& in_name : node.inputs) {
            if (in_name.empty()) continue;  // ONNX 允许空字符串表示可选输入缺失
            auto& ti = graph.tensor_map_[in_name];
            if (ti.name.empty()) {
                ti.name = in_name;
            }
            ti.consumers.push_back(idx);
        }

        graph.nodes_.push_back(std::move(node));
    }

    // 4. 拓扑排序
    if (!graph.TopologicalSort()) {
        spdlog::error("Graph contains a cycle, topological sort failed");
        return false;
    }

    return true;
}

bool Graph::TopologicalSort()
{
    int const n = static_cast<int>(nodes_.size());
    // 计算每个节点的入度：来自其它节点（非外部输入/initializer）的输入数量
    std::vector<int> in_degree(n, 0);
    // node_index → 依赖它的后继节点列表
    std::vector<std::vector<int>> successors(n);

    for (int i = 0; i < n; ++i) {
        for (auto const& in_name : nodes_[i].inputs) {
            if (in_name.empty()) continue;
            auto it = tensor_map_.find(in_name);
            if (it == tensor_map_.end()) continue;
            int producer = it->second.producer;
            if (producer < 0) continue;  // 外部输入或 initializer
            ++in_degree[i];
            successors[producer].push_back(i);
        }
    }

    // Kahn 算法
    std::queue<int> ready;
    for (int i = 0; i < n; ++i) {
        if (in_degree[i] == 0) {
            ready.push(i);
        }
    }

    topo_order_.clear();
    topo_order_.reserve(n);
    while (!ready.empty()) {
        int cur = ready.front();
        ready.pop();
        topo_order_.push_back(cur);

        for (int succ : successors[cur]) {
            if (--in_degree[succ] == 0) {
                ready.push(succ);
            }
        }
    }

    return static_cast<int>(topo_order_.size()) == n;
}

}  // namespace onnx_runner
