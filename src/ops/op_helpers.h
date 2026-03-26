// 算子属性读取辅助函数。
#pragma once

#include <cstdint>
#include <string>
#include <type_traits>
#include <vector>

#include "onnx/graph.h"
#include "tensor/tensor.h"

namespace onnx_runner {

// 从 Node attributes 读取指定类型的属性，不存在则返回 default_val。
// 支持类型：int64_t (.i()), float (.f()), std::string (.s()), std::vector<int64_t> (.ints())。
template <typename T>
inline T GetAttr(Node const& node, std::string const& name, T default_val)
{
    if (!node.attributes.contains(name)) return default_val;
    auto const& attr = node.attributes.at(name);
    if constexpr (std::is_same_v<T, int64_t>) {
        return attr.i();
    } else if constexpr (std::is_same_v<T, float>) {
        return attr.f();
    } else if constexpr (std::is_same_v<T, std::string>) {
        return attr.s();
    } else if constexpr (std::is_same_v<T, std::vector<int64_t>>) {
        return {attr.ints().begin(), attr.ints().end()};
    } else {
        static_assert(!std::is_same_v<T, T>, "unsupported attribute type");
    }
}

// 从可选输入张量或属性读取 axes，规范化负值。
// reduce_all=true 时缺省返回 [0..rank)。
inline std::vector<int64_t> ReadAxes(std::vector<Tensor const*> const& inputs,
                                     int axes_input_index,
                                     Node const& node,
                                     std::string_view attr_name,
                                     int rank,
                                     bool reduce_all=false)
{
    std::vector<int64_t> axes;
    std::string const attr_key(attr_name);

    if (static_cast<int>(inputs.size()) > axes_input_index
        && inputs[axes_input_index] != nullptr
        && !inputs[axes_input_index]->Empty()) {
        auto const* t = inputs[axes_input_index];
        int64_t const n = t->NumElements();
        for (int64_t i = 0; i < n; ++i) {
            int64_t a = t->Data<int64_t>()[i];
            if (a < 0) a += rank;
            axes.push_back(a);
        }
    } else if (node.attributes.contains(attr_key)) {
        auto const& attr = node.attributes.at(attr_key).ints();
        for (auto a : attr) {
            if (a < 0) a += rank;
            axes.push_back(a);
        }
    } else if (reduce_all) {
        for (int i = 0; i < rank; ++i) axes.push_back(i);
    }

    return axes;
}

}  // namespace onnx_runner
