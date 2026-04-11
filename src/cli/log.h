// 日志初始化：配置 spdlog sink 和 pattern。
// serve 模式：写 stderr 或文件，带时间戳前缀。
// 其余模式：写 stdout，无前缀。
// verbose：输出 debug 级别日志。
#pragma once

namespace onnx_runner {

struct Options;

namespace log {

void Init(Options const& opts);

}  // namespace log
}  // namespace onnx_runner
