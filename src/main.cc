// onnx-runner 入口。解析命令行参数，加载模型，分派到各模式。
#include <string>
#include <string_view>

#include "spdlog/spdlog.h"
#include "spdlog/fmt/fmt.h"

#include "onnx.pb.h"
#include "cli/log.h"
#include "cli/options.h"
#include "cli/run_bench.h"
#include "cli/run_info.h"
#include "cli/run_infer.h"
#include "cli/run_serve.h"
#include "onnx/graph.h"
#include "onnx/model_loader.h"

static void PrintUsage(char const* prog)
{
    fmt::print(
        "Usage:\n"
        "  {} --model <path> [--input <file>] [--backend cpu|omp|vulkan]\n"
        "  {} --model <path> --bench N [--input <file>] [--backend cpu|omp|vulkan]\n"
        "  {} --model <path> --serve [--log <file>] [--backend cpu|omp|vulkan]\n"
        "  {} --model <path> --info\n",
        prog, prog, prog, prog);
}

static bool ParseArgs(int argc, char* argv[], onnx_runner::Options& opts)
{
    using namespace std::string_view_literals;
    for (int i = 1; i < argc; ++i) {
        auto arg = std::string_view(argv[i]);
        if ((arg == "--model"sv || arg == "-m"sv) && i + 1 < argc) {
            opts.model_path = argv[++i];
        } else if ((arg == "--input"sv || arg == "-i"sv) && i + 1 < argc) {
            opts.input_path = argv[++i];
        } else if (arg == "--backend"sv && i + 1 < argc) {
            opts.backend = argv[++i];
        } else if (arg == "--log"sv && i + 1 < argc) {
            opts.log_file = argv[++i];
        } else if (arg == "--serve"sv) {
            opts.serve = true;
        } else if (arg == "--info"sv) {
            opts.info = true;
        } else if (arg == "--verbose"sv || arg == "-v"sv) {
            ++opts.verbose;
        } else if (arg == "-vv"sv) {
            opts.verbose += 2;
        } else if (arg == "-vvv"sv) {
            opts.verbose += 3;
        } else if (arg == "--bench"sv && i + 1 < argc) {
            opts.bench = std::stoi(argv[++i]);
        } else if (arg == "--help"sv || arg == "-h"sv) {
            return false;
        } else {
            fmt::print(stderr, "Error: unknown option: {}\n", argv[i]);
            return false;
        }
    }
    if (opts.model_path.empty()) {
        fmt::print(stderr, "Error: --model is required\n");
        return false;
    }
    return true;
}

int main(int argc, char* argv[])
{
    onnx_runner::Options opts;
    if (!ParseArgs(argc, argv, opts)) {
        PrintUsage(argv[0]);
        return 1;
    }

    GOOGLE_PROTOBUF_VERIFY_VERSION;

    // 初始化日志
    onnx_runner::log::Init(opts);

    // 加载模型
    onnx::ModelProto model;
    if (!onnx_runner::LoadModel(opts.model_path, model)) {
        spdlog::error("failed to load model: {}", opts.model_path);
        return 1;
    }

    onnx_runner::Graph graph;
    if (!onnx_runner::Graph::Build(model.graph(), graph)) {
        spdlog::error("failed to build graph");
        return 1;
    }

    // 分派到各模式
    int ret = 0;
    if (opts.info) {
        ret = onnx_runner::RunInfo(graph, model);
    } else if (opts.serve) {
        ret = onnx_runner::RunServe(graph, opts);
    } else if (opts.bench > 0) {
        ret = onnx_runner::RunBench(graph, opts);
    } else {
        ret = onnx_runner::RunInfer(graph, opts);
    }

    google::protobuf::ShutdownProtobufLibrary();
    return ret;
}
