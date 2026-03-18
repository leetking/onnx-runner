#include <algorithm>
#include <cstdint>
#include <fstream>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "fmt/core.h"

#include "onnx.pb.h"
#include "onnx/graph.h"
#include "onnx/model_loader.h"
#include "onnx/proto_formatter.h"
#include "runtime/session.h"
#include "tensor/tensor.h"

struct Options {
    std::string model_path;
    std::string input_path;
    std::string backend = "cpu";
};

static void PrintUsage(char const* prog) {
    fmt::print(stderr,
            "Usage: {} --model <path> [--input <path.pgm>] [--backend cpu|omp|vulkan]\n",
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

// 从 PGM (P5) 文件加载灰度图，归一化为 [0,1] float32 tensor [1,1,H,W]。
static std::optional<onnx_runner::Tensor> LoadPgm(std::string const& path)
{
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        fmt::print(stderr, "Failed to open PGM file: {}\n", path);
        return std::nullopt;
    }

    // 读取 header
    std::string magic;
    ifs >> magic;
    if (magic != "P5") {
        fmt::print(stderr, "PGM: unsupported format '{}', expected P5\n", magic);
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
        fmt::print(stderr, "PGM: invalid dimensions {}x{} maxval={}\n", width, height, maxval);
        return std::nullopt;
    }

    // 读取像素数据
    std::vector<uint8_t> pixels(width * height);
    ifs.read(reinterpret_cast<char*>(pixels.data()), pixels.size());
    if (!ifs) {
        fmt::print(stderr, "PGM: failed to read pixel data\n");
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

    fmt::print("Loaded PGM: {}x{} maxval={}\n", width, height, maxval);
    return tensor;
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

    // 构建 Session
    fmt::print("\n=== Session ===\n");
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
        fmt::print("  feed '{}' → {}\n", input_name, *input);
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
            fmt::print("  feed '{}' → {} (zeros)\n", name, dummy);
            session.SetInput(name, std::move(dummy));
        }
    }

    // 执行推理
    fmt::print("\n=== Run ===\n");
    if (!session.Run()) {
        fmt::print(stderr, "Inference failed\n");
        return 1;
    }

    // 打印输出
    fmt::print("\n=== Output ===\n");
    for (auto const& name : graph.OutputNames()) {
        auto const* out = session.GetOutput(name);
        if (!out) {
            fmt::print("  {} → not found\n", name);
            continue;
        }
        fmt::print("  {} → {}\n", name, *out);
        if (out->GetDataType() == onnx_runner::DataType::kFloat32) {
            float const* data = out->Data<float>();
            int64_t const n = out->NumElements();

            // 打印 logits
            fmt::print("  logits: [");
            for (int64_t i = 0; i < n && i < 20; ++i) {
                if (i > 0) fmt::print(", ");
                fmt::print("{:.4f}", data[i]);
            }
            if (n > 20) fmt::print(", ...");
            fmt::print("]\n");

            // 输出预测结果（argmax）
            int predicted = static_cast<int>(
                std::max_element(data, data + n) - data);
            fmt::print("  predicted digit: {}\n", predicted);
        }
    }

    google::protobuf::ShutdownProtobufLibrary();
    return 0;
}
