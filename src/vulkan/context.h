// 全局 Vulkan compute 上下文（单例）。
// 管理 VkInstance、VkPhysicalDevice、VkDevice、compute queue、command pool。
#pragma once

#include <cstdint>

#include "vulkan/vulkan.hpp"

namespace onnx_runner {

// Vulkan compute 上下文，RAII 管理生命周期。
// 通过 VulkanContext::Instance() 获取全局单例，首次调用时自动初始化。
class VulkanContext
{
public:
    static VulkanContext& Instance();

    bool IsValid() const { return static_cast<bool>(device_); }

    vk::Device Device() const { return device_; }
    vk::PhysicalDevice PhysicalDevice() const { return physical_device_; }
    vk::Queue ComputeQueue() const { return compute_queue_; }
    uint32_t ComputeQueueFamily() const { return queue_family_index_; }
    vk::CommandPool CommandPool() const { return command_pool_; }

    uint32_t MaxWorkgroupSizeX() const { return max_workgroup_size_x_; }
    uint32_t MaxWorkgroupSizeY() const { return max_workgroup_size_y_; }
    uint32_t MaxSharedMemory() const { return max_shared_memory_; }

    VulkanContext(VulkanContext const&) = delete;
    VulkanContext& operator=(VulkanContext const&) = delete;
    ~VulkanContext();

private:
    VulkanContext();
    bool Init();

    vk::Instance instance_;
    vk::PhysicalDevice physical_device_;
    vk::Device device_;
    vk::Queue compute_queue_;
    vk::CommandPool command_pool_;
    uint32_t queue_family_index_ = 0;

    uint32_t max_workgroup_size_x_ = 0;
    uint32_t max_workgroup_size_y_ = 0;
    uint32_t max_shared_memory_ = 0;
};

}  // namespace onnx_runner
