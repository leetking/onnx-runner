// 输入数据加载实现。
#include "cli/input_loader.h"

#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

#include "spdlog/spdlog.h"
#include "nlohmann/json.hpp"

#include "onnx/graph.h"
#include "runtime/session.h"
#include "tensor/tensor.h"

namespace onnx_runner {

// ---------------------------------------------------------------------------
// JSONL 加载
// ---------------------------------------------------------------------------

static int LoadJsonlInputs(std::string const& path, Session& session)
{
    std::ifstream ifs(path);
    if (!ifs) {
        spdlog::error("cannot open input file: {}", path);
        return -1;
    }

    std::string line;
    int count = 0;
    while (std::getline(ifs, line)) {
        if (line.empty() || line[0] == '#') continue;

        nlohmann::json j;
        try {
            j = nlohmann::json::parse(line);
        } catch (nlohmann::json::parse_error const& e) {
            spdlog::error("invalid JSON at line {}: {}", count + 1, e.what());
            return -1;
        }

        auto name = j.at("name").get<std::string>();
        auto dtype_str = j.at("dtype").get<std::string>();
        auto shape = j.at("shape").get<std::vector<int64_t>>();
        auto const& values = j.at("value");

        auto dtype = DataTypeFromName(dtype_str);
        if (dtype == DataType::kUndefined) {
            spdlog::error("unknown dtype '{}' for input '{}'", dtype_str, name);
            return -1;
        }

        Tensor tensor(shape, dtype);
        int64_t n = tensor.NumElements();

        if (static_cast<int64_t>(values.size()) != n) {
            spdlog::error("input '{}' expects {} elements, got {}",
                       name, n, values.size());
            return -1;
        }

        switch (dtype) {
        case DataType::kFloat32: {
            auto* data = tensor.Data<float>();
            for (int64_t i = 0; i < n; ++i) data[i] = values[i].get<float>();
            break;
        }
        case DataType::kDouble: {
            auto* data = tensor.Data<double>();
            for (int64_t i = 0; i < n; ++i) data[i] = values[i].get<double>();
            break;
        }
        case DataType::kInt64: {
            auto* data = tensor.Data<int64_t>();
            for (int64_t i = 0; i < n; ++i) data[i] = values[i].get<int64_t>();
            break;
        }
        case DataType::kInt32: {
            auto* data = tensor.Data<int32_t>();
            for (int64_t i = 0; i < n; ++i) data[i] = values[i].get<int32_t>();
            break;
        }
        case DataType::kInt8: {
            auto* data = tensor.Data<int8_t>();
            for (int64_t i = 0; i < n; ++i) data[i] = values[i].get<int8_t>();
            break;
        }
        case DataType::kUint8: {
            auto* data = tensor.Data<uint8_t>();
            for (int64_t i = 0; i < n; ++i) data[i] = values[i].get<uint8_t>();
            break;
        }
        case DataType::kBool: {
            auto* data = tensor.Data<uint8_t>();
            for (int64_t i = 0; i < n; ++i) data[i] = values[i].get<bool>() ? 1 : 0;
            break;
        }
        default:
            spdlog::error("unsupported dtype '{}'", dtype_str);
            return -1;
        }

        session.SetInput(name, std::move(tensor));
        ++count;
    }

    return count;
}

// ---------------------------------------------------------------------------
// PGM 加载
// ---------------------------------------------------------------------------

static int LoadPgmInput(std::string const& path, Graph const& graph, Session& session)
{
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        spdlog::error("cannot open PGM file: {}", path);
        return -1;
    }

    std::string magic;
    ifs >> magic;
    if (magic != "P5") {
        spdlog::error("unsupported PGM format '{}', expected P5", magic);
        return -1;
    }

    // 跳过注释
    auto skip_comments = [&] {
        while (ifs.peek() == '#' || ifs.peek() == '\n' || ifs.peek() == ' ') {
            if (ifs.peek() == '#') {
                std::string tmp;
                std::getline(ifs, tmp);
            } else {
                ifs.get();
            }
        }
    };

    skip_comments();
    int width = 0, height = 0, maxval = 0;
    ifs >> width >> height >> maxval;
    ifs.get();

    if (width <= 0 || height <= 0 || maxval <= 0) {
        spdlog::error("invalid PGM dimensions {}x{} maxval={}", width, height, maxval);
        return -1;
    }

    std::vector<uint8_t> pixels(width * height);
    ifs.read(reinterpret_cast<char*>(pixels.data()), pixels.size());
    if (!ifs) {
        spdlog::error("failed to read PGM pixel data");
        return -1;
    }

    Shape shape = {1, 1, height, width};
    Tensor tensor(shape, DataType::kFloat32);
    float* data = tensor.Data<float>();
    float const scale = 1.0f / static_cast<float>(maxval);
    for (int i = 0; i < width * height; ++i) {
        data[i] = static_cast<float>(pixels[i]) * scale;
    }

    auto const& input_name = graph.InputNames().at(0);
    session.SetInput(input_name, std::move(tensor));
    return 1;
}

// ---------------------------------------------------------------------------
// 公共接口
// ---------------------------------------------------------------------------

int LoadInputs(std::string const& path, Graph const& graph, Session& session)
{
    if (path.ends_with(".jsonl") || path.ends_with(".json")) {
        return LoadJsonlInputs(path, session);
    }
    if (path.ends_with(".pgm")) {
        return LoadPgmInput(path, graph, session);
    }

    // 默认尝试 JSONL
    return LoadJsonlInputs(path, session);
}

int LoadDummyInputs(Graph const& graph, Session& session)
{
    int count = 0;
    for (auto const& name : graph.InputNames()) {
        auto const& info = graph.TensorMap().at(name);
        Shape shape(info.shape.begin(), info.shape.end());
        for (auto& d : shape) {
            if (d < 0) d = 1;
            //if (d < 0) d = 16;          // 默认填充 16，多点运算
        }
        auto dtype = info.data_type;
        Tensor dummy(shape, dtype);
        session.SetInput(name, std::move(dummy));
        ++count;
    }
    return count;
}

}  // namespace onnx_runner
