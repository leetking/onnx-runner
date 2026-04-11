// --serve 模式实现。
//
// 协议（length-prefixed framing）：
//   请求：客户端写入 "<length>\n<payload>"，length 为 ASCII 十进制数字
//   响应：服务端写出 "<length>\n<payload>"
//   length=0 表示客户端主动结束，EOF 也退出循环。
#include "cli/run_serve.h"

#include <iostream>
#include <string>

#include "spdlog/spdlog.h"

#include "serve.pb.h"
#include "cli/options.h"
#include "onnx/graph.h"
#include "runtime/session.h"
#include "tensor/tensor.h"

namespace onnx_runner {

int RunServe(Graph const& graph, Options const& opts)
{
    // log::Init 已在 main 中配置好 spdlog logger

    std::ios_base::sync_with_stdio(false);
    std::cin.tie(nullptr);

    Session session;
    if (!Session::Build(graph, session)) {
        return 1;
    }

    spdlog::info("ready, waiting for requests ...");

    int request_count = 0;
    std::string length_line;
    while (std::getline(std::cin, length_line)) {
        size_t payload_len = 0;
        try {
            payload_len = std::stoul(length_line);
        } catch (...) {
            spdlog::error("invalid length line: '{}'", length_line);
            return 1;
        }

        if (payload_len == 0) {
            spdlog::info("shutdown signal received");
            break;
        }

        std::string payload(payload_len, '\0');
        if (!std::cin.read(payload.data(), payload_len)) {
            spdlog::error("failed to read {} bytes payload", payload_len);
            return 1;
        }

        ServeRequest request;
        if (!request.ParseFromString(payload)) {
            spdlog::error("failed to parse ServeRequest");
            return 1;
        }

        ++request_count;
        spdlog::info("[{}] request, {} bytes", request_count, payload_len);

        session.Reset();

        for (auto const& proto : request.inputs()) {
            std::string name = proto.name();
            auto tensor = Tensor::FromProto(proto);
            if (!tensor) {
                spdlog::error("failed to convert TensorProto for input '{}'", name);
                return 1;
            }
            session.SetInput(name, std::move(*tensor));
        }

        if (!session.Run(opts.backend)) {
            spdlog::error("inference failed");
            return 1;
        }

        ServeResponse response;
        for (auto const& name : graph.OutputNames()) {
            auto const* tensor = session.GetOutput(name);
            if (!tensor) {
                spdlog::error("output '{}' not found", name);
                return 1;
            }
            *response.add_outputs() = Tensor::ToProto(*tensor, name);
        }

        std::string response_bytes;
        if (!response.SerializeToString(&response_bytes)) {
            spdlog::error("failed to serialize ServeResponse");
            return 1;
        }

        std::cout << response_bytes.size() << '\n';
        std::cout.write(response_bytes.data(), response_bytes.size());
        std::cout.flush();

        spdlog::info("[{}] done, {} bytes", request_count, response_bytes.size());
    }

    spdlog::info("exiting, handled {} requests", request_count);
    return 0;
}

}  // namespace onnx_runner
