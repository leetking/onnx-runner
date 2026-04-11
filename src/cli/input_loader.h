// 输入数据加载：JSONL / PGM / dummy。
#pragma once

#include <string>

namespace onnx_runner {

class Graph;
class Session;

// 根据文件扩展名自动选择加载方式，设置到 session。
// 支持 .jsonl / .json（JSONL 格式）和 .pgm（PGM 图片）。
// 返回加载的输入张量数量，失败返回 -1。
int LoadInputs(std::string const& path, Graph const& graph, Session& session);

// 无输入文件时构造零值 dummy 输入。返回输入数量。
int LoadDummyInputs(Graph const& graph, Session& session);

}  // namespace onnx_runner
