#include "onnx/model_loader.h"

#include <fstream>
#include <string>

#include "spdlog/spdlog.h"

#include "onnx/proto_formatter.h"

namespace onnx_runner {

bool LoadModel(std::string_view path, onnx::ModelProto& model) {
    std::ifstream ifs(std::string(path), std::ios::binary);
    if (!ifs) {
        spdlog::error("Failed to open model file: {}", path);
        return false;
    }
    if (!model.ParseFromIstream(&ifs)) {
        spdlog::error("Failed to parse model file: {}", path);
        return false;
    }
    spdlog::info("Loaded: {}", model);
    return true;
}

}  // namespace onnx_runner
