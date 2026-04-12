// --serve 模式实现。
//
// 协议（length-prefixed framing）：
//   请求：客户端写入 "<length>\n<payload>"，length 为 ASCII 十进制数字
//   响应：服务端写出 "<length>\n<payload>"
//   length=0 表示客户端主动结束，EOF 也退出循环。
//
// KV-Cache 支持：
//   对于带 past_key_values 输入的模型（如 GPT2 opset 14），
//   服务端自动管理 KV-Cache：
//   - 首次推理：past_key_values 为空张量（seq_len=0）
//   - 后续推理：上一轮 present.*.key/value 输出自动接入 past_key_values 输入
//   - 客户端发送的输入中包含 past_key_values 时使用客户端提供的值
//   - attention_mask 和 position_ids 由服务端自动构造
#include "cli/run_serve.h"

#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>

#include "spdlog/spdlog.h"

#include "serve.pb.h"
#include "cli/kv_cache.h"
#include "cli/options.h"
#include "onnx/graph.h"
#include "runtime/session.h"
#include "tensor/tensor.h"

namespace onnx_runner {

int RunServe(Graph const& graph, Options const& opts)
{
    std::ios_base::sync_with_stdio(false);
    std::cin.tie(nullptr);

    Session session;
    if (!Session::Build(graph, session)) {
        return 1;
    }

    auto kv_mapping = DetectKvCache(graph);

    if (kv_mapping.HasKvCache()) {
        spdlog::info("KV-Cache: {} pairs, heads={}, head_dim={}",
                     kv_mapping.present_to_past.size(),
                     kv_mapping.num_heads, kv_mapping.head_dim);
    }

    spdlog::info("ready, waiting for requests ...");

    // 缓存 present 输出，用于下一轮的 past 输入
    std::unordered_map<std::string, Tensor> kv_cache;
    int64_t cached_seq_len = 0;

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

        //session.Reset();

        // 设置客户端提供的输入
        bool client_provides_past = false;
        int64_t input_seq_len = 0;
        for (auto const& proto : request.inputs()) {
            std::string name = proto.name();
            auto tensor = Tensor::FromProto(proto);
            if (!tensor) {
                spdlog::error("failed to convert TensorProto for input '{}'", name);
                return 1;
            }
            if (name.starts_with("past_key_values.")) {
                client_provides_past = true;
            }
            if (name == "input_ids" || name == "input1") {
                input_seq_len = tensor->GetShape().back();
            }
            spdlog::debug("  input: {} {}", name, *tensor);
            session.SetInput(name, std::move(*tensor));
        }

        // KV-Cache 自动管理
        if (kv_mapping.HasKvCache() && !client_provides_past) {
            // 如果输入 > 1 个 token，说明是新 prompt，清空 cache
            if (input_seq_len > 1) {
                kv_cache.clear();
                cached_seq_len = 0;
            }

            // 注入 past_key_values
            for (auto const& [present_name, past_name] : kv_mapping.present_to_past) {
                auto it = kv_cache.find(present_name);
                if (it != kv_cache.end()) {
                    session.SetInput(past_name, it->second.Clone());
                } else {
                    Shape empty_shape = {1, kv_mapping.num_heads, 0, kv_mapping.head_dim};
                    session.SetInput(past_name, Tensor(empty_shape, DataType::kFloat32));
                }
            }

            // 自动构造 attention_mask 和 position_ids
            int64_t total_seq_len = cached_seq_len + input_seq_len;
            if (kv_mapping.has_attention_mask) {
                session.SetInput("attention_mask", MakeAttentionMask(total_seq_len));
            }
            if (kv_mapping.has_position_ids) {
                session.SetInput("position_ids", MakePositionIds(cached_seq_len, input_seq_len));
            }
        }

        if (!session.Run(opts.backend)) {
            spdlog::error("inference failed");
            return 1;
        }

        // 收集输出并更新 KV-Cache
        ServeResponse response;
        for (auto const& name : graph.OutputNames()) {
            auto const* tensor = session.GetOutput(name);
            if (!tensor) {
                spdlog::error("output '{}' not found", name);
                return 1;
            }

            // 更新 cache
            if (kv_mapping.HasKvCache() && !client_provides_past && name.starts_with("present.")) {
                kv_cache[name] = tensor->Clone();
                if (name == "present.0.key") {
                    cached_seq_len = tensor->GetShape()[2];
                }
                continue;
            }

            spdlog::debug("  output: {} {}", name, *tensor);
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

        spdlog::info("[{}] done, {} bytes, kv_seq={}", request_count, response_bytes.size(), cached_seq_len);
    }

    spdlog::info("exiting, handled {} requests", request_count);
    return 0;
}

}  // namespace onnx_runner
