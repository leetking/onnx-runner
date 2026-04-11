// VulkanContext 实现。
#include "vulkan/context.h"

#include <cstring>
#include <vector>

#include "spdlog/spdlog.h"

#include "vulkan/vk_formatter.h"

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
    if (command_pool_) {
        device_.destroyCommandPool(command_pool_);
    }
    if (device_) {
        device_.destroy();
    }
    if (instance_) {
        instance_.destroy();
    }
}

bool VulkanContext::Init()
{
    // Create instance
    vk::ApplicationInfo app_info{
        "onnx-runner", VK_MAKE_VERSION(0, 1, 0),    // TODO(alpha0x00) 构建时指定 (2026-04-02)
        "onnx-runner", VK_MAKE_VERSION(0, 1, 0),    // TODO(alpha0x00) 构建时调整 (2026-04-02)
        VK_API_VERSION_1_0,                          // 声明这个应用使用的 vk api 版本，loader 会参考（并不是强制）api版本和驱动支持的版本
    };

    // macOS MoltenVK requires portability enumeration extension
    std::vector<char const*> instance_extensions;

    auto [ext_result, available_exts] = vk::enumerateInstanceExtensionProperties();
    if (ext_result != vk::Result::eSuccess) {
        spdlog::error("VulkanContext: enumerateInstanceExtensionProperties failed: {}",
                      ext_result);
        return false;
    }

    vk::InstanceCreateFlags instance_flags;
    for (auto const& ext : available_exts) {
        if (ext.extensionName == std::string_view(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME)) {
            instance_extensions.push_back(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME);
            instance_flags |= vk::InstanceCreateFlagBits::eEnumeratePortabilityKHR;
            break;
        }
    }

    vk::InstanceCreateInfo instance_ci{
        instance_flags,
        &app_info,
        0, nullptr,
        static_cast<uint32_t>(instance_extensions.size()), instance_extensions.data(),
    };

    auto [inst_result, instance] = vk::createInstance(instance_ci);
    if (inst_result != vk::Result::eSuccess) {
        spdlog::error("VulkanContext: vkCreateInstance failed with VkResult = {}",
                      inst_result);
        return false;
    }
    instance_ = instance;

    // Enumerate physical devices, pick first one
    auto [dev_enum_result, devices] = instance_.enumeratePhysicalDevices();
    if (dev_enum_result != vk::Result::eSuccess || devices.empty()) {
        spdlog::error("VulkanContext: no Vulkan-capable GPU found");
        return false;
    }
    // TODO(alpha0x00) 根据惯例的环境变量指定使用哪个物理设备（或者全部都使用？） (2026-04-02)
    physical_device_ = devices[0];
    spdlog::info("VulkanContext: found {} Vulkan-capable GPU(s)", devices.size());

    // 获取物理设备属性
    auto props = physical_device_.getProperties();
    spdlog::info("VulkanContext: using GPU '{}'", static_cast<char const*>(props.deviceName));
    max_workgroup_size_x_ = props.limits.maxComputeWorkGroupSize[0];
    max_workgroup_size_y_ = props.limits.maxComputeWorkGroupSize[1];
    auto max_workgroup_size_z = props.limits.maxComputeWorkGroupSize[2];
    // shared memory 是 GPU 的每个 Compute Unit （或 SM, Streaming Multiprocessor）上的高速缓存大小
    // 1. 同一个 workgroup 中的所有 thread 都可以访问 shared memory，容量大概为 16~48KiB
    // 2. 对应 GLSL 中的 shared float arr[128]，分配到 shared memory 上
    // 3. 类比对应 CPU 中的 L1 cache
    max_shared_memory_ = props.limits.maxComputeSharedMemorySize;
    spdlog::info("VulkanContext: maxWorkgroupSize=[{}, {}, {}], sharedMem={:.2}kiB",
                 max_workgroup_size_x_, max_workgroup_size_y_, max_workgroup_size_z,
                 max_shared_memory_ / 1024.0);

    // 打印显存信息
    // memoryHeaps 描述物理内存区域，DEVICE_LOCAL 标志的 heap 即为显存（VRAM）
    auto mem_props = physical_device_.getMemoryProperties();
    for (uint32_t i = 0; i < mem_props.memoryHeapCount; ++i) {
        auto const& heap = mem_props.memoryHeaps[i];
        bool is_device_local = static_cast<bool>(heap.flags & vk::MemoryHeapFlagBits::eDeviceLocal);
        spdlog::info("VulkanContext: heap {}: {:.2f} GiB {}",
                     i, heap.size / 1024.0 / 1024.0 / 1024.0,
                     is_device_local ? "(device-local / VRAM)" : "(host / system RAM)");
    }

    // Find compute queue family index
    // queue family 是 GPU 上的一类功能相同的队列的集合（Vulkan 的抽象概念，实现任务提交/排序/异步等待任务），可以有多个具体的 queue 实例
    // 比如：
    // 图形引擎 Graphics Engine (VK_QUEUE_GRAPHICS_BIT)：执行 graphics shader，光栅化管线；
    // 计算引擎 Compute Engine (VK_QUEUE_COMPUTE_BIT)：执行 compute shader，计算管线，物理上和 Graphics Engine 共用 SM；
    // 传输引擎 Transfer Engine (VK_QUEUE_TRANSFER_BIT)：执行显存和主存之间的数据传输。比如一块显卡有2个独立的DMA，那么就会有2个queue；
    //     和图形引擎和计算引擎完全独立，由DMA控制，做到真正的并行。
    // 通常 GPU 上同类的 queue family 只有一个，然后一个 queue family 可以有多个 queue；
    // queue family 硬件上对应者任务调度器（Nvidia 称为 GigaTread Engine，AMD 为 ACE - Async Compute Engine），一次计算任务（Dispatch）足够大时，调度器可以把这些任务拆分到多个 SM 上并行执行
    // 比如 RTX 3080 有 68 个 SM，但是只有一个 Compute Queue Family（和 Graphics Queue Family 共用），并且只有 16 个 queue（16是一个典型值）
    auto queue_families = physical_device_.getQueueFamilyProperties();
    bool found = false;
    for (uint32_t i = 0; i < queue_families.size(); ++i) {
        spdlog::debug("VulkanContext: queue family {} has {} queue(s) with flags {}",
                i, queue_families[i].queueCount, queue_families[i].queueFlags);
        if (queue_families[i].queueFlags & vk::QueueFlagBits::eCompute) {
            queue_family_index_ = i;
            found = true;
            spdlog::debug("VulkanContext: found compute queue family {}", i);
            break;
        }
    }
    if (!found) {
        spdlog::error("VulkanContext: no compute queue family found");
        return false;
    }

    // Create logical device with compute queue
    float queue_priority = 1.0f;
    vk::DeviceQueueCreateInfo queue_ci{
        {},
        queue_family_index_,    // 选择哪个 queue family
        1,                      // 使用其中的多少个 queue
        &queue_priority,
    };

    vk::DeviceCreateInfo device_ci{{}, 1, &queue_ci};

    auto [dev_result, device] = physical_device_.createDevice(device_ci);
    if (dev_result != vk::Result::eSuccess) {
        spdlog::error("VulkanContext: failed to create VkDevice: {}", dev_result);
        return false;
    }
    device_ = device;

    // Get compute queue
    compute_queue_ = device_.getQueue(queue_family_index_, 0);

    // Create command pool（池化管理 command buffer 的内存）
    // 指定是哪个 queue family，以便后续记录 command 时，
    // 1. 可以针对 queue 类型优化内存结构，不同 family 的硬件内存区域不同
    // 2. 对 command 做合法性校验（Transfer pool 记录 dispatch 就是非法的，需要在 Compute pool 中记录）
    //
    // flags:
    // RESET_COMMAND_BUFFER 可以单独重制某一个 command buffer，而不是销毁整个 pool 再添加 command buffer
    // CREATE_TRANSIENT 提示这个 pool 中的 command buffer 生命期很短，驱动可以做激进的内存分配策略
    // PROTECTED 为 DRM （数字版权管理）设计，比如解码后的帧数据放在 protected memory 中，方式被其他 command buffer 读取
    vk::CommandPoolCreateInfo pool_ci{vk::CommandPoolCreateFlagBits::eResetCommandBuffer, queue_family_index_};

    auto [pool_result, pool] = device_.createCommandPool(pool_ci);
    if (pool_result != vk::Result::eSuccess) {
        spdlog::error("VulkanContext: failed to create command pool: {}", pool_result);
        return false;
    }
    command_pool_ = pool;

    spdlog::info("VulkanContext: initialized successfully");
    return true;
}

}  // namespace onnx_runner
