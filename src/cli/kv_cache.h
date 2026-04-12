// KV-Cache 检测与辅助工具。
//
// 对于带 past_key_values 输入的模型（如 GPT2 opset 14），
// 自动检测 present → past 映射关系，构造空 past、attention_mask、position_ids。
#pragma once

#include <string>
#include <unordered_map>
#include <vector>

#include "onnx/graph.h"
#include "runtime/session.h"
#include "tensor/tensor.h"

namespace onnx_runner {

// present 输出名 → past 输入名 的映射关系。
struct KvCacheMapping {
    std::vector<std::pair<std::string, std::string>> present_to_past;  // (output, input)
    bool has_attention_mask = false;
    bool has_position_ids = false;
    int num_heads = 0;
    int head_dim = 0;

    bool HasKvCache() const { return !present_to_past.empty(); }
};

// 从 Graph 的输入/输出名检测 KV-Cache 映射。
inline KvCacheMapping DetectKvCache(Graph const& graph)
{
    KvCacheMapping mapping;

    std::unordered_map<std::string, TensorInfo const*> input_map;
    for (auto const& name : graph.InputNames()) {
        input_map[name] = &graph.TensorMap().at(name);
    }

    for (auto const& out_name : graph.OutputNames()) {
        if (!out_name.starts_with("present.")) continue;
        auto suffix = out_name.substr(7);
        auto past_name = "past_key_values" + suffix;
        if (input_map.contains(past_name)) {
            mapping.present_to_past.emplace_back(out_name, past_name);
        }
    }

    mapping.has_attention_mask = input_map.contains("attention_mask");
    mapping.has_position_ids = input_map.contains("position_ids");

    if (!mapping.present_to_past.empty()) {
        auto it = input_map.find("past_key_values.0.key");
        if (it != input_map.end() && it->second->shape.size() == 4) {
            mapping.num_heads = static_cast<int>(it->second->shape[1]);
            mapping.head_dim = static_cast<int>(it->second->shape[3]);
        }
    }

    return mapping;
}

// 构造 attention_mask：全 1 张量 [1, total_seq_len]。
inline Tensor MakeAttentionMask(int64_t total_seq_len)
{
    Tensor mask(Shape{1, total_seq_len}, DataType::kInt64);
    auto* data = mask.Data<int64_t>();
    for (int64_t i = 0; i < total_seq_len; ++i) {
        data[i] = 1;
    }
    return mask;
}

// 构造 position_ids：[1, input_len]，值从 past_len 开始递增。
inline Tensor MakePositionIds(int64_t past_len, int64_t input_len)
{
    Tensor pos(Shape{1, input_len}, DataType::kInt64);
    auto* data = pos.Data<int64_t>();
    for (int64_t i = 0; i < input_len; ++i) {
        data[i] = past_len + i;
    }
    return pos;
}

// 为 KV-Cache 模型设置首次推理的空 past 输入。
// 同时设置 attention_mask 和 position_ids。
inline void SetEmptyKvCacheInputs(KvCacheMapping const& mapping, Session& session,
                                  int64_t input_seq_len)
{
    for (auto const& [present_name, past_name] : mapping.present_to_past) {
        Shape empty_shape = {1, mapping.num_heads, 0, mapping.head_dim};
        session.SetInput(past_name, Tensor(empty_shape, DataType::kFloat32));
    }

    if (mapping.has_attention_mask) {
        session.SetInput("attention_mask", MakeAttentionMask(input_seq_len));
    }
    if (mapping.has_position_ids) {
        session.SetInput("position_ids", MakePositionIds(0, input_seq_len));
    }
}

}  // namespace onnx_runner
