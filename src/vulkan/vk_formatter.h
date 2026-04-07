// Vulkan 类型的 fmt::formatter 特化，使 vk::Result 等类型可直接用于 spdlog/fmt。
//
// 使用方式：
//   #include "vulkan/vk_formatter.h"
//   spdlog::error("failed: {}", result);  // 无需手写 vk::to_string()
#pragma once

#include "spdlog/fmt/fmt.h"

#include "vulkan/vulkan.hpp"

template <>
struct fmt::formatter<vk::Result> {
    constexpr auto parse(format_parse_context& ctx) { return ctx.begin(); }

    template <typename FormatContext>
    auto format(vk::Result const& r, FormatContext& ctx) const {
        return fmt::format_to(ctx.out(), "{}", vk::to_string(r));
    }
};

template <>
struct fmt::formatter<vk::QueueFlags> {
    constexpr auto parse(format_parse_context& ctx) { return ctx.begin(); }

    template <typename FormatContext>
    auto format(vk::QueueFlags const& flags, FormatContext& ctx) const {
        return fmt::format_to(ctx.out(), "{}", vk::to_string(flags));
    }
};
