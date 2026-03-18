#include "onnx/model_loader.h"

#include <fstream>
#include <string>

#include "fmt/core.h"

#include "onnx/proto_formatter.h"

namespace onnx_runner {

bool LoadModel(std::string_view path, onnx::ModelProto& model) {
    std::ifstream ifs(std::string(path), std::ios::binary);
    if (!ifs) {
        fmt::print(stderr, "Failed to open model file: {}\n", path);
        return false;
    }
    if (!model.ParseFromIstream(&ifs)) {
        fmt::print(stderr, "Failed to parse model file: {}\n", path);
        return false;
    }
    fmt::print("Loaded: {}\n", model);
    return true;
}

}  // namespace onnx_runner
