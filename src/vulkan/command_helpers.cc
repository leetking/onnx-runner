// 一次性 command buffer 提交 helper 实现。
#include "vulkan/command_helpers.h"

#include "spdlog/spdlog.h"

#include "scope_guard.h"
#include "vulkan/vk_formatter.h"

namespace onnx_runner {

bool SubmitOneTimeCommands(vk::Device device, vk::CommandPool pool, vk::Queue queue,
                           std::function<void(vk::CommandBuffer)> const& recorder)
{
    vk::CommandBufferAllocateInfo alloc_info{pool, vk::CommandBufferLevel::ePrimary, 1};

    auto [alloc_result, cmd_buffers] = device.allocateCommandBuffers(alloc_info);
    if (alloc_result != vk::Result::eSuccess) {
        spdlog::error("SubmitOneTimeCommands: failed to allocate command buffer: {}", alloc_result);
        return false;
    }
    vk::CommandBuffer cmd = cmd_buffers[0];
    auto cleanup_cmd = ScopeGuard([&device, &pool, cmd] { device.freeCommandBuffers(pool, cmd); });

    vk::CommandBufferBeginInfo begin_info{vk::CommandBufferUsageFlagBits::eOneTimeSubmit};
    auto begin_result = cmd.begin(begin_info);
    if (begin_result != vk::Result::eSuccess) {
        spdlog::error("SubmitOneTimeCommands: failed to begin command buffer: {}", begin_result);
        return false;
    }

    recorder(cmd);

    auto end_result = cmd.end();
    if (end_result != vk::Result::eSuccess) {
        spdlog::error("SubmitOneTimeCommands: failed to end command buffer: {}", end_result);
        return false;
    }

    auto [fence_result, fence_handle] = device.createFence({});
    if (fence_result != vk::Result::eSuccess) {
        spdlog::error("SubmitOneTimeCommands: failed to create fence: {}", fence_result);
        return false;
    }
    vk::Fence fence = fence_handle;
    auto cleanup_fence = ScopeGuard([&device, fence] { device.destroyFence(fence); });

    vk::SubmitInfo submit_info{{}, {}, cmd};
    auto submit_result = queue.submit(submit_info, fence);
    if (submit_result != vk::Result::eSuccess) {
        spdlog::error("SubmitOneTimeCommands: failed to submit: {}", submit_result);
        return false;
    }

    auto wait_result = device.waitForFences(fence, VK_TRUE, UINT64_MAX);
    if (wait_result != vk::Result::eSuccess) {
        spdlog::error("SubmitOneTimeCommands: waitForFences failed: {}", wait_result);
        return false;
    }

    return true;
}

}  // namespace onnx_runner
