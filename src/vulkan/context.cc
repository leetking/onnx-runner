// VulkanContext 实现。
#include "vulkan/context.h"

#include <cstring>
#include <vector>

#include "spdlog/spdlog.h"

namespace onnx_runner {

VulkanContext& VulkanContext::Instance()
{
    static VulkanContext ctx;
    return ctx;
}

VulkanContext::VulkanContext()
{
    if (!Init()) {
        spdlog::error("VulkanContext: initialization failed");
    }
}

VulkanContext::~VulkanContext()
{
    if (command_pool_ != VK_NULL_HANDLE) {
        vkDestroyCommandPool(device_, command_pool_, nullptr);
    }
    if (device_ != VK_NULL_HANDLE) {
        vkDestroyDevice(device_, nullptr);
    }
    if (instance_ != VK_NULL_HANDLE) {
        vkDestroyInstance(instance_, nullptr);
    }
}

bool VulkanContext::Init()
{
    // Create instance
    VkApplicationInfo app_info{};
    app_info.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app_info.pApplicationName = "onnx-runner";
    app_info.applicationVersion = VK_MAKE_VERSION(0, 1, 0);     // TODO(alpha0x00) 构建时指定 (2026-04-02)
    app_info.pEngineName = "onnx-runner";
    app_info.engineVersion = VK_MAKE_VERSION(0, 1, 0);          // TODO(alpha0x00) 构建时调整 (2026-04-02)
    app_info.apiVersion = VK_API_VERSION_1_0;                   // TODO(alpha0x00) 构建时根据 vulkan 版本指定 (2026-04-02)

    VkInstanceCreateInfo instance_ci{};
    instance_ci.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    instance_ci.pApplicationInfo = &app_info;

    if (vkCreateInstance(&instance_ci, nullptr, &instance_) != VK_SUCCESS) {
        spdlog::error("VulkanContext: failed to create VkInstance");
        return false;
    }

    // Enumerate physical devices, pick first one
    uint32_t device_count = 0;
    vkEnumeratePhysicalDevices(instance_, &device_count, nullptr);
    if (device_count == 0) {
        spdlog::error("VulkanContext: no Vulkan-capable GPU found");
        return false;
    }

    // TODO(alpha0x00) 根据惯例的环境变量指定使用哪个物理设备（或者全部都使用？） (2026-04-02)
    std::vector<VkPhysicalDevice> devices(device_count);
    vkEnumeratePhysicalDevices(instance_, &device_count, devices.data());
    physical_device_ = devices[0];

    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(physical_device_, &props);
    spdlog::info("VulkanContext: using GPU '{}'", props.deviceName);

    max_workgroup_size_x_ = props.limits.maxComputeWorkGroupSize[0];
    max_workgroup_size_y_ = props.limits.maxComputeWorkGroupSize[1];
    max_shared_memory_ = props.limits.maxComputeSharedMemorySize;

    spdlog::info("VulkanContext: maxWorkgroupSize=[{}, {}], sharedMem={}",
                 max_workgroup_size_x_, max_workgroup_size_y_, max_shared_memory_);

    // Find compute queue family
    uint32_t queue_family_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(physical_device_, &queue_family_count, nullptr);
    std::vector<VkQueueFamilyProperties> queue_families(queue_family_count);
    vkGetPhysicalDeviceQueueFamilyProperties(physical_device_, &queue_family_count, queue_families.data());

    bool found = false;
    for (uint32_t i = 0; i < queue_family_count; ++i) {
        if (queue_families[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            queue_family_index_ = i;
            found = true;
            break;
        }
    }
    if (!found) {
        spdlog::error("VulkanContext: no compute queue family found");
        return false;
    }

    // Create logical device with compute queue
    float queue_priority = 1.0f;
    VkDeviceQueueCreateInfo queue_ci{};
    queue_ci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    queue_ci.queueFamilyIndex = queue_family_index_;
    queue_ci.queueCount = 1;
    queue_ci.pQueuePriorities = &queue_priority;

    VkDeviceCreateInfo device_ci{};
    device_ci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    device_ci.queueCreateInfoCount = 1;
    device_ci.pQueueCreateInfos = &queue_ci;

    if (vkCreateDevice(physical_device_, &device_ci, nullptr, &device_) != VK_SUCCESS) {
        spdlog::error("VulkanContext: failed to create VkDevice");
        return false;
    }

    vkGetDeviceQueue(device_, queue_family_index_, 0, &compute_queue_);

    // Create command pool
    VkCommandPoolCreateInfo pool_ci{};
    pool_ci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pool_ci.queueFamilyIndex = queue_family_index_;
    pool_ci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;

    if (vkCreateCommandPool(device_, &pool_ci, nullptr, &command_pool_) != VK_SUCCESS) {
        spdlog::error("VulkanContext: failed to create command pool");
        return false;
    }

    spdlog::info("VulkanContext: initialized successfully");
    return true;
}

}  // namespace onnx_runner
