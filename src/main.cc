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
        "Usage: {} <command> <model> [options]\n"
        "\n"
        "Commands:\n"
        "  infer   Run inference (default)\n"
        "  bench   Benchmark performance\n"
        "  info    Show model information\n"
        "  serve   Start length-prefixed serve mode\n"
        "\n"
        "Options:\n"
        "  -i, --input FILE       Input file (.pgm, .jsonl)\n"
        "  -b, --backend NAME     Backend (cpu, vulkan) [default: cpu]\n"
        "  -n, --iterations N     Benchmark iterations [default: 10]\n"
        "  --log FILE             Serve log file (default: stderr)\n"
        "  -v N                   Verbosity (0=error, 1=warn, 2=info, 3=debug, 4=trace)\n"
        "  --verbose LEVEL        Verbosity by name (error, warn, info, debug, trace)\n"
        "  -h, --help             Show this help\n"
        "\n"
        "Examples:\n"
        "  {} infer models/mnist-8.onnx -i tests/test_7.pgm\n"
        "  {} bench models/mnist-8.onnx -n 10\n"
        "  {} info models/mnist-8.onnx\n"
        "  {} serve models/mnist-8.onnx\n",
        prog, prog, prog, prog, prog);
}

static bool IsKnownCommand(std::string_view arg)
{
    return arg == "infer" || arg == "bench" || arg == "info" || arg == "serve";
}

static bool ParseArgs(int argc, char* argv[], onnx_runner::Options& opts)
{
    using namespace std::string_view_literals;

    // 收集位置参数（非 - 开头且不是选项值）
    std::vector<std::string_view> positional;

    for (int i = 1; i < argc; ++i) {
        auto arg = std::string_view(argv[i]);

        if ((arg == "--input"sv || arg == "-i"sv) && i + 1 < argc) {
            opts.input_path = argv[++i];
        } else if ((arg == "--backend"sv || arg == "-b"sv) && i + 1 < argc) {
            opts.backend = argv[++i];
        } else if (arg == "--log"sv && i + 1 < argc) {
            opts.log_file = argv[++i];
        } else if (arg == "--verbose"sv && i + 1 < argc) {
            auto val = std::string_view(argv[++i]);
            if (val == "error") opts.verbose = 0;
            else if (val == "warn") opts.verbose = 1;
            else if (val == "info") opts.verbose = 2;
            else if (val == "debug") opts.verbose = 3;
            else if (val == "trace") opts.verbose = 4;
            else {
                fmt::print(stderr, "Error: unknown verbose level: {}\n", val);
                return false;
            }
        } else if (arg == "-v"sv && i + 1 < argc) {
            opts.verbose = std::stoi(argv[++i]);
        } else if ((arg == "--iterations"sv || arg == "-n"sv) && i + 1 < argc) {
            opts.iterations = std::stoi(argv[++i]);
        } else if (arg == "--help"sv || arg == "-h"sv) {
            return false;
        } else if (arg.starts_with("-")) {
            fmt::print(stderr, "Error: unknown option: {}\n", arg);
            return false;
        } else {
            positional.push_back(arg);
        }
    }

    // 解析位置参数：[command] <model>
    if (positional.empty()) {
        fmt::print(stderr, "Error: model path is required\n");
        return false;
    }

    if (positional.size() == 1) {
        // 只有一个位置参数
        if (IsKnownCommand(positional[0])) {
            fmt::print(stderr, "Error: model path is required\n");
            return false;
        }
        // 隐式 infer
        opts.model_path = std::string(positional[0]);
    } else {
        // 两个位置参数：command model
        if (!IsKnownCommand(positional[0])) {
            fmt::print(stderr, "Error: unknown command: {}\n", positional[0]);
            return false;
        }
        opts.command = std::string(positional[0]);
        opts.model_path = std::string(positional[1]);
    }

    // bench 默认 10 次迭代
    if (opts.command == "bench" && opts.iterations <= 0) {
        opts.iterations = 10;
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
    if (opts.command == "info") {
        ret = onnx_runner::RunInfo(graph, model);
    } else if (opts.command == "serve") {
        ret = onnx_runner::RunServe(graph, opts);
    } else if (opts.command == "bench") {
        ret = onnx_runner::RunBench(graph, opts);
    } else {
        ret = onnx_runner::RunInfer(graph, opts);
    }

    google::protobuf::ShutdownProtobufLibrary();
    return ret;
}
