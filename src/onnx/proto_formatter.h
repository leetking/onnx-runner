// protobuf 对象的 fmt::formatter 特化，使 protobuf 对象可直接用于 fmt::print/fmt::format。
//
// 注意：proto 文件使用 LITE_RUNTIME，ShortDebugString() 仅输出地址，
// 因此每个需要格式化的类型都必须显式特化。
//
// 使用方式：
//   #include "onnx/proto_formatter.h"
//   fmt::print("{}", model);  // Model(ir=3, opset=8, producer=CNTK 2.5.1)
//   fmt::print("{}", node);   // Node(Conv, conv1, [X, W, B] -> [Y])
#pragma once

#include "spdlog/fmt/fmt.h"

#include "onnx.pb.h"

// ModelProto: "Model(ir=3, opset=8, producer=CNTK 2.5.1)"
template <>
struct fmt::formatter<onnx::ModelProto> {
    constexpr auto parse(format_parse_context& ctx) { return ctx.begin(); }

    template <typename FormatContext>
    auto format(onnx::ModelProto const& m, FormatContext& ctx) const {
        auto opset = m.opset_import_size() > 0 ? m.opset_import(0).version() : 0;
        return fmt::format_to(ctx.out(), "Model(ir={}, opset={}, producer={} {})",
                              m.ir_version(), opset,
                              m.producer_name(), m.producer_version());
    }
};

// GraphProto: "Graph(name, nodes=8, inputs=1, outputs=1, initializers=8)"
template <>
struct fmt::formatter<onnx::GraphProto> {
    constexpr auto parse(format_parse_context& ctx) { return ctx.begin(); }

    template <typename FormatContext>
    auto format(onnx::GraphProto const& g, FormatContext& ctx) const {
        return fmt::format_to(ctx.out(),
                              "Graph({}, nodes={}, inputs={}, outputs={}, initializers={})",
                              g.name(), g.node_size(), g.input_size(),
                              g.output_size(), g.initializer_size());
    }
};

// NodeProto: "Node(Conv, conv1, [X, W, B] -> [Y])"
template <>
struct fmt::formatter<onnx::NodeProto> {
    constexpr auto parse(format_parse_context& ctx) { return ctx.begin(); }

    template <typename FormatContext>
    auto format(onnx::NodeProto const& n, FormatContext& ctx) const {
        auto out = fmt::format_to(ctx.out(), "Node({}", n.op_type());
        if (!n.name().empty()) {
            out = fmt::format_to(out, ", {}", n.name());
        }
        out = fmt::format_to(out, ", [");
        for (int i = 0; i < n.input_size(); ++i) {
            if (i > 0) out = fmt::format_to(out, ", ");
            out = fmt::format_to(out, "{}", n.input(i));
        }
        out = fmt::format_to(out, "] -> [");
        for (int i = 0; i < n.output_size(); ++i) {
            if (i > 0) out = fmt::format_to(out, ", ");
            out = fmt::format_to(out, "{}", n.output(i));
        }
        return fmt::format_to(out, "])");
    }
};

// TensorProto: "Tensor(weight, FLOAT, [3, 64, 7, 7])"
template <>
struct fmt::formatter<onnx::TensorProto> {
    constexpr auto parse(format_parse_context& ctx) { return ctx.begin(); }

    template <typename FormatContext>
    auto format(onnx::TensorProto const& t, FormatContext& ctx) const {
        auto out = fmt::format_to(ctx.out(), "Tensor({}, {}, [",
                                  t.name(), DataTypeName(t.data_type()));
        for (int i = 0; i < t.dims_size(); ++i) {
            if (i > 0) out = fmt::format_to(out, ", ");
            out = fmt::format_to(out, "{}", t.dims(i));
        }
        return fmt::format_to(out, "])");
    }

private:
    static auto DataTypeName(int dt) -> char const* {
        switch (dt) {
            case onnx::TensorProto::FLOAT:      return "FLOAT";
            case onnx::TensorProto::UINT8:       return "UINT8";
            case onnx::TensorProto::INT8:        return "INT8";
            case onnx::TensorProto::UINT16:      return "UINT16";
            case onnx::TensorProto::INT16:       return "INT16";
            case onnx::TensorProto::INT32:       return "INT32";
            case onnx::TensorProto::INT64:       return "INT64";
            case onnx::TensorProto::STRING:      return "STRING";
            case onnx::TensorProto::BOOL:        return "BOOL";
            case onnx::TensorProto::FLOAT16:     return "FLOAT16";
            case onnx::TensorProto::DOUBLE:      return "DOUBLE";
            case onnx::TensorProto::UINT32:      return "UINT32";
            case onnx::TensorProto::UINT64:      return "UINT64";
            case onnx::TensorProto::COMPLEX64:   return "COMPLEX64";
            case onnx::TensorProto::COMPLEX128:  return "COMPLEX128";
            case onnx::TensorProto::BFLOAT16:    return "BFLOAT16";
            default:                             return "UNKNOWN";
        }
    }
};
