// CLI 选项定义。
#pragma once

#include <string>

namespace onnx_runner {

struct Options {
    std::string model_path;
    std::string input_path;    // .pgm 或 .jsonl
    std::string backend = "cpu";
    std::string log_file;      // serve 模式日志文件路径（空=stderr）
    bool serve = false;
    bool info = false;
    int verbose = 0;        // 0=info, 1=debug, 2+=trace
    int bench = 0;
};

}  // namespace onnx_runner
