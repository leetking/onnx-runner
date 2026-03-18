#include <string>
#include <string_view>

#include "fmt/core.h"

#include "onnx.pb.h"
#include "onnx/graph.h"
#include "onnx/model_loader.h"
#include "onnx/proto_formatter.h"
#include "tensor/tensor.h"

struct Options {
    std::string model_path;
    std::string input_path;
    std::string backend = "cpu";
};

static void PrintUsage(char const* prog) {
    fmt::print(stderr,
            "Usage: {} --model <path> [--input <path>] [--backend cpu|omp|vulkan]\n",
            prog);
}

static bool ParseArgs(int argc, char* argv[], Options& opts) {
    using namespace std::string_view_literals;
    for (int i = 1; i < argc; ++i) {
        auto arg = std::string_view(argv[i]);
        if ((arg == "--model"sv || arg == "-m"sv) && i + 1 < argc) {
            opts.model_path = argv[++i];
        } else if ((arg == "--input"sv || arg == "-i"sv) && i + 1 < argc) {
            opts.input_path = argv[++i];
        } else if (arg == "--backend"sv && i + 1 < argc) {
            opts.backend = argv[++i];
        } else if (arg == "--help"sv || arg == "-h"sv) {
            return false;
        } else {
            fmt::print(stderr, "Unknown option: {}\n", argv[i]);
            return false;
        }
    }
    if (opts.model_path.empty()) {
        fmt::print(stderr, "Error: --model is required\n");
        return false;
    }
    return true;
}

int main(int argc, char* argv[]) {
    Options opts;
    if (!ParseArgs(argc, argv, opts)) {
        PrintUsage(argv[0]);
        return 1;
    }

    GOOGLE_PROTOBUF_VERIFY_VERSION;

    fmt::print("model:   {}\ninput:   {}\nbackend: {}\n",
               opts.model_path,
               opts.input_path.empty() ? "(none)" : opts.input_path,
               opts.backend);

    onnx::ModelProto model;
    if (!onnx_runner::LoadModel(opts.model_path, model)) {
        return 1;
    }

    fmt::print("graph: {}\n", model.graph());

    onnx_runner::Graph graph;
    if (!onnx_runner::Graph::Build(model.graph(), graph)) {
        return 1;
    }

    fmt::print("\n=== Topological Order ({} nodes) ===\n",
               graph.TopoOrder().size());
    for (int idx : graph.TopoOrder()) {
        auto const& node = graph.Nodes()[idx];
        fmt::print("  [{}] {} ({})\n", node.index, node.op_type, node.name);
    }

    fmt::print("\n=== External Inputs ===\n");
    for (auto const& name : graph.InputNames()) {
        fmt::print("  {}\n", name);
    }

    fmt::print("\n=== Outputs ===\n");
    for (auto const& name : graph.OutputNames()) {
        fmt::print("  {}\n", name);
    }

    fmt::print("\n=== Initializers ===\n");
    for (auto const& [name, proto_ptr] : graph.Initializers()) {
        auto tensor = onnx_runner::Tensor::FromProto(*proto_ptr);
        if (tensor) {
            fmt::print("  {:<20} → {}\n", name, *tensor);
        } else {
            fmt::print("  {:<20} → FAILED\n", name);
        }
    }

    // TODO: 执行推理

    google::protobuf::ShutdownProtobufLibrary();
    return 0;
}
