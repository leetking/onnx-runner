#include "onnx/model_loader.h"

#include <fstream>
#include <string>

namespace onnx_runner {

bool LoadModel(std::string_view path, onnx::ModelProto& model) {
    std::ifstream ifs(std::string(path), std::ios::binary);
    if (!ifs) {
        return false;
    }
    if (!model.ParseFromIstream(&ifs)) {
        return false;
    }
    return true;
}

}  // namespace onnx_runner
