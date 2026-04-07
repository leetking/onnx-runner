// 轻量级 scope guard，析构时执行回调。用于资源自动清理。
//
// 使用方式：
//   auto guard = ScopeGuard([&] { device.destroyFence(fence); });
#pragma once

#include <utility>

namespace onnx_runner {

template <typename F>
class ScopeGuard
{
public:
    explicit ScopeGuard(F&& fn) : fn_(std::move(fn)), active_(true) {}
    ~ScopeGuard() { if (active_) fn_(); }

    ScopeGuard(ScopeGuard&& other) noexcept
        : fn_(std::move(other.fn_)), active_(std::exchange(other.active_, false)) {}

    ScopeGuard(ScopeGuard const&) = delete;
    ScopeGuard& operator=(ScopeGuard const&) = delete;
    ScopeGuard& operator=(ScopeGuard&&) = delete;

    // 取消执行（资源所有权已转移时调用）
    void Dismiss() { active_ = false; }

private:
    F fn_;
    bool active_;
};

}  // namespace onnx_runner
