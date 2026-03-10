#pragma once

#include <string_view>

#include "onnx.pb.h"

namespace onnx_runner {

// 从文件路径加载 ONNX 模型，成功返回 true。
bool LoadModel(std::string_view path, onnx::ModelProto& model);

}  // namespace onnx_runner
