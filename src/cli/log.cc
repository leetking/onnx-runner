// 日志初始化实现。
#include "cli/log.h"

#include <algorithm>
#include <memory>
#include <string>

#include "spdlog/spdlog.h"
#include "spdlog/sinks/ansicolor_sink.h"
#include "spdlog/sinks/basic_file_sink.h"
#include "spdlog/sinks/stdout_color_sinks.h"

#include "cli/options.h"

namespace onnx_runner {
namespace log {

void Init(Options const& opts)
{
    std::shared_ptr<spdlog::logger> logger;

    if (opts.command == "serve") {
        // serve 模式：写文件或 stderr，带时间戳
        if (!opts.log_file.empty()) {
            auto sink = std::make_shared<spdlog::sinks::basic_file_sink_mt>(opts.log_file);
            logger = std::make_shared<spdlog::logger>("onnx-runner", sink);
        } else {
            auto sink = std::make_shared<spdlog::sinks::ansicolor_stderr_sink_mt>();
            logger = std::make_shared<spdlog::logger>("onnx-runner", sink);
        }
        logger->set_pattern("%^%L%$[%m-%d %H:%M:%S.%e] %v");
    } else {
        // 非 serve 模式：写 stdout，无前缀
        auto sink = std::make_shared<spdlog::sinks::ansicolor_stdout_sink_mt>();
        logger = std::make_shared<spdlog::logger>("onnx-runner", sink);
        logger->set_pattern("%v");
    }

    spdlog::set_default_logger(logger);

    // verbose: 0=error, 1=warn, 2=info, 3=debug, 4=trace
    static constexpr spdlog::level::level_enum kLevels[] = {
        spdlog::level::err,
        spdlog::level::warn,
        spdlog::level::info,
        spdlog::level::debug,
        spdlog::level::trace,
    };
    int clamped = std::max(0, std::min(opts.verbose, 4));
    spdlog::set_level(kLevels[clamped]);
}

}  // namespace log
}  // namespace onnx_runner
