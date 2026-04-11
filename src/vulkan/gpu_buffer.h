// GPU buffer 封装。支持 device-local storage 和 host-visible staging buffer。
#pragma once

#include <cstdint>

#include "vulkan/vulkan.hpp"

namespace onnx_runner {

// RAII 封装的 VkBuffer + VkDeviceMemory。
// 析构自动释放资源。Move-only。
class GpuBuffer
{
public:
    GpuBuffer() = default;

    // 创建 device-local storage buffer（用于 compute shader 读写）。
    static GpuBuffer CreateStorage(vk::Device device, vk::PhysicalDevice physical_device,
                                   vk::DeviceSize size);

    // 创建 host-visible staging buffer（用于 CPU↔GPU 数据传输）。
    static GpuBuffer CreateStaging(vk::Device device, vk::PhysicalDevice physical_device,
                                   vk::DeviceSize size);

    // 从 CPU 上传数据到 device-local buffer，通过 staging buffer 中转。
    // staging 必须是 host-visible buffer，大小 >= this buffer。
    bool Upload(void const* data, vk::DeviceSize size,
                GpuBuffer& staging, vk::CommandPool pool, vk::Queue queue);

    // 从 device-local buffer 下载数据到 CPU，通过 staging buffer 中转。
    bool Download(void* data, vk::DeviceSize size,
                  GpuBuffer& staging, vk::CommandPool pool, vk::Queue queue);

    vk::Buffer Handle() const { return buffer_; }
    vk::DeviceSize Size() const { return size_; }
    bool IsValid() const { return static_cast<bool>(buffer_); }

    GpuBuffer(GpuBuffer const&) = delete;
    GpuBuffer& operator=(GpuBuffer const&) = delete;
    GpuBuffer(GpuBuffer&& other) noexcept;
    GpuBuffer& operator=(GpuBuffer&& other) noexcept;
    ~GpuBuffer();

private:
    GpuBuffer(vk::Device device, vk::Buffer buffer, vk::DeviceMemory memory, vk::DeviceSize size);

    // 创建 buffer + 分配/绑定 memory 的公共流程。
    static GpuBuffer CreateBuffer(vk::Device device, vk::PhysicalDevice physical_device,
                                  vk::DeviceSize size, vk::BufferUsageFlags usage,
                                  vk::MemoryPropertyFlags mem_props);

    static uint32_t FindMemoryType(vk::PhysicalDevice physical_device,
                                   uint32_t type_filter, vk::MemoryPropertyFlags properties);

    void Release();

    // 在 staging buffer 上执行 map → memcpy → unmap。
    bool WriteStaging(void const* data, vk::DeviceSize size);
    bool ReadStaging(void* data, vk::DeviceSize size);

    vk::Device device_;
    vk::Buffer buffer_;         // 逻辑设备的“内存“概念，buffer
    vk::DeviceMemory memory_;   // 物理设备的VRAM，memory
    vk::DeviceSize size_ = 0;
};

}  // namespace onnx_runner
