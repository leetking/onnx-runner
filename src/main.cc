#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "spdlog/spdlog.h"
#include "spdlog/sinks/ansicolor_sink.h"
#include "spdlog/fmt/fmt.h"

#include "onnx.pb.h"
#include "serve.pb.h"
#include "onnx/graph.h"
#include "onnx/model_loader.h"
#include "onnx/proto_formatter.h"
#include "runtime/session.h"
#include "tensor/tensor.h"

struct Options {
    std::string model_path;
    std::string input_path;
    std::string backend = "cpu";
    bool serve = false;
};

static void PrintUsage(char const* prog) {
    fmt::print(
            "Usage: {} --model <path> [--input <path.pgm>] [--backend cpu|omp|vulkan]\n"
            "       {} --model <path> --serve\n",
            prog, prog);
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
        } else if (arg == "--serve"sv) {
            opts.serve = true;
        } else if (arg == "--help"sv || arg == "-h"sv) {
            return false;
        } else {
            spdlog::error("Unknown option: {}", argv[i]);
            return false;
        }
    }
    if (opts.model_path.empty()) {
        spdlog::error("Error: --model is required");
        return false;
    }
    return true;
}

// 从 PGM (P5) 文件加载灰度图，归一化为 [0,1] float32 tensor [1,1,H,W]。
static std::optional<onnx_runner::Tensor> LoadPgm(std::string const& path)
{
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        spdlog::error("Failed to open PGM file: {}", path);
        return std::nullopt;
    }

    // 读取 header
    std::string magic;
    ifs >> magic;
    if (magic != "P5") {
        spdlog::error("PGM: unsupported format '{}', expected P5", magic);
        return std::nullopt;
    }

    // 跳过注释行
    auto skip_comments = [&] {
        while (ifs.peek() == '#' || ifs.peek() == '\n' || ifs.peek() == ' ') {
            if (ifs.peek() == '#') {
                std::string line;
                std::getline(ifs, line);
            } else {
                ifs.get();
            }
        }
    };

    skip_comments();
    int width = 0, height = 0, maxval = 0;
    ifs >> width >> height >> maxval;
    ifs.get();  // 消费 header 后的单个空白字符

    if (width <= 0 || height <= 0 || maxval <= 0) {
        spdlog::error("PGM: invalid dimensions {}x{} maxval={}", width, height, maxval);
        return std::nullopt;
    }

    // 读取像素数据
    std::vector<uint8_t> pixels(width * height);
    ifs.read(reinterpret_cast<char*>(pixels.data()), pixels.size());
    if (!ifs) {
        spdlog::error("PGM: failed to read pixel data");
        return std::nullopt;
    }

    // 转为 float32 [1, 1, H, W]，归一化到 [0, 1]
    onnx_runner::Shape shape = {1, 1, height, width};
    onnx_runner::Tensor tensor(shape, onnx_runner::DataType::kFloat32);
    float* data = tensor.Data<float>();
    float const scale = 1.0f / static_cast<float>(maxval);
    for (int i = 0; i < width * height; ++i) {
        data[i] = static_cast<float>(pixels[i]) * scale;
    }

    spdlog::info("Loaded PGM: {}x{} maxval={}", width, height, maxval);
    return tensor;
}

// ---------------------------------------------------------------------------
// --serve 模式：通过 stdin/stdout 传输 ServeRequest/ServeResponse 进行推理。
// 请求和响应各一条 protobuf 消息，内含 repeated TensorProto。
// ---------------------------------------------------------------------------

static int RunServe(onnx_runner::Graph const& graph)
{
    // 日志输出到 stderr，stdout 专用于协议数据
    auto stderr_sink = std::make_shared<spdlog::sinks::ansicolor_stderr_sink_mt>();
    auto logger = std::make_shared<spdlog::logger>("serve", stderr_sink);
    logger->set_pattern("%^%L%$[%m-%d %H:%M:%S.%e] %v");
    spdlog::set_default_logger(logger);

    std::ios_base::sync_with_stdio(false);
    std::cin.tie(nullptr);

    spdlog::info("serve: ready, waiting for input on stdin ...");

    // 读取整个 stdin 并解析 ServeRequest
    std::string request_bytes(std::istreambuf_iterator<char>(std::cin), {});
    onnx_runner::ServeRequest request;
    if (!request.ParseFromString(request_bytes)) {
        spdlog::error("serve: failed to parse ServeRequest");
        return 1;
    }

    onnx_runner::Session session;
    if (!onnx_runner::Session::Build(graph, session)) {
        return 1;
    }

    for (auto const& proto : request.inputs()) {
        std::string name = proto.name();
        auto tensor = onnx_runner::Tensor::FromProto(proto);
        if (!tensor) {
            spdlog::error("serve: failed to convert TensorProto for input '{}'", name);
            return 1;
        }
        spdlog::info("serve: input '{}' → {}", name, *tensor);
        session.SetInput(name, std::move(*tensor));
    }

    if (!session.Run()) {
        spdlog::error("serve: inference failed");
        return 1;
    }

    // 构造 ServeResponse
    onnx_runner::ServeResponse response;
    for (auto const& name : graph.OutputNames()) {
        auto const* tensor = session.GetOutput(name);
        if (!tensor) {
            spdlog::error("serve: output '{}' not found", name);
            return 1;
        }
        *response.add_outputs() = onnx_runner::Tensor::ToProto(*tensor, name);
    }

    if (!response.SerializeToOstream(&std::cout)) {
        spdlog::error("serve: failed to write ServeResponse");
        return 1;
    }
    std::cout.flush();

    spdlog::info("serve: done, {} outputs written", response.outputs_size());
    return 0;
}

int main(int argc, char* argv[]) {
    spdlog::set_pattern("%^%L%$[%m-%d %H:%M:%S.%e] %v");

    Options opts;
    if (!ParseArgs(argc, argv, opts)) {
        PrintUsage(argv[0]);
        return 1;
    }

    GOOGLE_PROTOBUF_VERIFY_VERSION;

    spdlog::info("model:   {}", opts.model_path);
    spdlog::info("input:   {}", opts.input_path.empty() ? "(none)" : opts.input_path);
    spdlog::info("backend: {}", opts.backend);

    onnx::ModelProto model;
    if (!onnx_runner::LoadModel(opts.model_path, model)) {
        return 1;
    }

    spdlog::info("graph: {}", model.graph());

    onnx_runner::Graph graph;
    if (!onnx_runner::Graph::Build(model.graph(), graph)) {
        return 1;
    }

    spdlog::info("=== Topological Order ({} nodes) ===", graph.TopoOrder().size());
    for (int idx : graph.TopoOrder()) {
        auto const& node = graph.Nodes()[idx];
        spdlog::info("  [{}] {} ({})", node.index, node.op_type, node.name);
    }

    // --serve 模式
    if (opts.serve) {
        int ret = RunServe(graph);
        google::protobuf::ShutdownProtobufLibrary();
        return ret;
    }

    // 构建 Session
    spdlog::info("=== Session ===");
    onnx_runner::Session session;
    if (!onnx_runner::Session::Build(graph, session)) {
        return 1;
    }

    // 准备输入
    if (!opts.input_path.empty()) {
        // 从 PGM 文件加载
        auto input = LoadPgm(opts.input_path);
        if (!input) return 1;
        // MNIST 只有一个外部输入
        auto const& input_name = graph.InputNames().at(0);
        spdlog::info("  feed '{}' → {}", input_name, *input);
        session.SetInput(input_name, std::move(*input));
    } else {
        // 无输入文件：构造零值 dummy 输入
        for (auto const& name : graph.InputNames()) {
            auto const& info = graph.TensorMap().at(name);
            onnx_runner::Shape shape(info.shape.begin(), info.shape.end());
            for (auto& d : shape) {
                if (d < 0) d = 1;
            }
            auto dtype = static_cast<onnx_runner::DataType>(info.data_type);
            onnx_runner::Tensor dummy(shape, dtype);
            spdlog::info("  feed '{}' → {} (zeros)", name, dummy);
            session.SetInput(name, std::move(dummy));
        }
    }

    // 执行推理
    spdlog::info("=== Run ===");
    if (!session.Run()) {
        spdlog::error("Inference failed");
        return 1;
    }

    // 打印输出
    spdlog::info("=== Output ===");
    for (auto const& name : graph.OutputNames()) {
        auto const* out = session.GetOutput(name);
        if (!out) {
            spdlog::warn("  {} → not found", name);
            continue;
        }
        spdlog::info("  {} → {}", name, *out);
        if (out->GetDataType() == onnx_runner::DataType::kFloat32) {
            float const* data = out->Data<float>();
            int64_t const n = out->NumElements();

            // 打印 logits
            std::string logits_str = "  logits: [";
            for (int64_t i = 0; i < n && i < 20; ++i) {
                if (i > 0) logits_str.append(", ");
                logits_str.append(fmt::format("{:.4f}", data[i]));
            }
            if (n > 20) logits_str.append(", ...");
            logits_str.append("]");
            spdlog::info(logits_str);

            // 输出预测结果（argmax）
            int predicted = static_cast<int>(
                std::max_element(data, data + n) - data);
            spdlog::info("  predicted digit: {}", predicted);
        }
    }

    google::protobuf::ShutdownProtobufLibrary();
    return 0;
}
