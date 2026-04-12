// CLI 选项定义。
#pragma once

#include <string>

namespace onnx_runner {

struct Options {
    std::string command = "infer";  // infer, bench, info, serve
    std::string model_path;
    std::string input_path;         // .pgm 或 .jsonl
    std::string backend = "cpu";
    std::string log_file;           // serve 模式日志文件路径（空=stderr）
    int verbose = 2;                // 0=error, 1=warn, 2=info(默认), 3=debug, 4=trace
    int iterations = 0;             // bench 迭代次数
};

}  // namespace onnx_runner
