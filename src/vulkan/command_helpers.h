// 一次性 command buffer 提交 helper。
#pragma once

#include <functional>

#include "vulkan/vulkan.hpp"

namespace onnx_runner {

// 分配一次性 command buffer，执行 recorder 中的命令，同步等待完成后释放。
// recorder 接收已 begin 的 command buffer，录制完毕后由 helper 自动 end、submit、fence wait。
bool SubmitOneTimeCommands(vk::Device device, vk::CommandPool pool, vk::Queue queue,
                           std::function<void(vk::CommandBuffer)> const& recorder);

}  // namespace onnx_runner
