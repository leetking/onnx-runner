// --info 模式实现。
#include "cli/run_info.h"

#include <set>
#include <string>

#include "spdlog/spdlog.h"

#include "onnx.pb.h"
#include "onnx/graph.h"
#include "tensor/tensor.h"

namespace onnx_runner {

static std::string FormatShape(std::vector<int64_t> const& shape)
{
    std::string s = "[";
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i > 0) s.append(", ");
        if (shape[i] < 0) s.append("?");
        else s.append(std::to_string(shape[i]));
    }
    s.append("]");
    return s;
}

int RunInfo(Graph const& graph, onnx::ModelProto const& model)
{
    auto opset = model.opset_import_size() > 0 ? model.opset_import(0).version() : 0;

    spdlog::info("Model:   {}", model.graph().name());
    spdlog::info("Format:  ONNX ir_version={}, opset={}, producer={} {}",
                 model.ir_version(), opset,
                 model.producer_name(), model.producer_version());
    spdlog::info("Graph:   {} nodes, {} initializers",
                 graph.TopoOrder().size(), graph.Initializers().size());
    spdlog::info("");

    // Inputs
    spdlog::info("Inputs ({}):", graph.InputNames().size());
    for (auto const& name : graph.InputNames()) {
        auto const& info = graph.TensorMap().at(name);
        spdlog::info("  {:<20s} {:<10s} {}",
                     name, std::string(DataTypeName(static_cast<DataType>(info.data_type))),
                     FormatShape(info.shape));
    }
    spdlog::info("");

    // Outputs
    spdlog::info("Outputs ({}):", graph.OutputNames().size());
    for (auto const& name : graph.OutputNames()) {
        auto const& info = graph.TensorMap().at(name);
        spdlog::info("  {:<20s} {:<10s} {}",
                     name, std::string(DataTypeName(static_cast<DataType>(info.data_type))),
                     FormatShape(info.shape));
    }
    spdlog::info("");

    // Op types
    std::set<std::string> op_types;
    for (auto const& node : graph.Nodes()) {
        op_types.insert(node.op_type);
    }
    std::string ops_line = " ";
    int col = 1;
    for (auto const& op : op_types) {
        if (col + static_cast<int>(op.size()) + 1 > 80) {
            ops_line.append("\n ");
            col = 1;
        }
        ops_line.append(" ").append(op);
        col += static_cast<int>(op.size()) + 1;
    }
    spdlog::info("Op types ({}):", op_types.size());
    spdlog::info("{}", ops_line);
    spdlog::info("");

    // Nodes
    spdlog::info("Nodes ({}):", graph.TopoOrder().size());
    for (int idx : graph.TopoOrder()) {
        auto const& node = graph.Nodes()[idx];
        std::string out_info;
        for (auto const& out_name : node.outputs) {
            if (!out_info.empty()) out_info.append(", ");
            auto it = graph.TensorMap().find(out_name);
            if (it != graph.TensorMap().end()) {
                auto const& ti = it->second;
                auto dtype = static_cast<DataType>(ti.data_type);
                out_info.append(fmt::format("{} {}",
                    DataTypeName(dtype), FormatShape(ti.shape)));
            } else {
                out_info.append("?");
            }
        }
        spdlog::info("  [{:>4d}] {:<20s} {:<30s} → {}",
                     node.index, node.op_type, node.name, out_info);
    }

    return 0;
}

}  // namespace onnx_runner
