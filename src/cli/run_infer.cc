// 普通推理模式实现。
#include "cli/run_infer.h"

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <string>
#include <vector>

#include "spdlog/spdlog.h"

#include "cli/input_loader.h"
#include "cli/kv_cache.h"
#include "cli/options.h"
#include "onnx/graph.h"
#include "runtime/session.h"
#include "tensor/tensor.h"

namespace onnx_runner {

static std::string FormatShape(Shape const& shape)
{
    std::string s = "[";
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i > 0) s.append(", ");
        s.append(std::to_string(shape[i]));
    }
    s.append("]");
    return s;
}

int RunInfer(Graph const& graph, Options const& opts)
{
    Session session;
    if (!Session::Build(graph, session)) {
        spdlog::error("failed to build session");
        return 1;
    }

    // 加载输入
    int input_count = 0;
    if (!opts.input_path.empty()) {
        input_count = LoadInputs(opts.input_path, graph, session);
        if (input_count < 0) return 1;
        spdlog::info("Input:   {} ({} tensor{})", opts.input_path, input_count,
                     input_count > 1 ? "s" : "");
    } else {
        input_count = LoadDummyInputs(graph, session);
        spdlog::info("Input:   (zeros)");
    }

    // KV-Cache 模型：注入空 past / attention_mask / position_ids
    auto kv_mapping = DetectKvCache(graph);
    if (kv_mapping.HasKvCache()) {
        int64_t input_seq_len = 1;
        for (auto const& name : graph.InputNames()) {
            if (name == "input_ids" || name == "input1") {
                auto const* t = session.GetOutput(name);
                if (t) input_seq_len = t->GetShape().back();
                break;
            }
        }
        SetEmptyKvCacheInputs(kv_mapping, session, input_seq_len);
    }
    spdlog::info("Backend: {}", opts.backend);
    spdlog::info("");

    // 推理
    if (!session.Run(opts.backend)) {
        spdlog::error("inference failed");
        return 1;
    }

    // 输出
    spdlog::info("Output:");
    for (auto const& name : graph.OutputNames()) {
        auto const* out = session.GetOutput(name);
        if (!out) {
            spdlog::warn("  {} → not found", name);
            continue;
        }
        spdlog::info("  {:<20s} {:<10s} {}",
                     name, std::string(DataTypeName(out->GetDataType())),
                     FormatShape(out->GetShape()));

        // float32 输出打印 top-5
        if (out->GetDataType() == DataType::kFloat32 && out->NumElements() > 0) {
            float const* data = out->Data<float>();
            int64_t n = out->NumElements();

            std::vector<int64_t> indices(n);
            std::iota(indices.begin(), indices.end(), 0);
            std::partial_sort(indices.begin(), indices.begin() + std::min<int64_t>(5, n),
                              indices.end(),
                              [data](int64_t a, int64_t b) { return data[a] > data[b]; });

            std::string top5;
            for (int64_t i = 0; i < std::min<int64_t>(5, n); ++i) {
                if (!top5.empty()) top5.append("  ");
                top5.append(fmt::format("[{}]={:.4f}", indices[i], data[indices[i]]));
            }
            spdlog::info("    top-5: {}", top5);
        }
    }

    return 0;
}

}  // namespace onnx_runner
