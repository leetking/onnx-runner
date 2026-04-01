// GPU buffer 封装。支持 device-local storage 和 host-visible staging buffer。
#pragma once

#include <cstddef>
#include <cstdint>

#include "vulkan/vulkan.h"

namespace onnx_runner {

// RAII 封装的 VkBuffer + VkDeviceMemory。
// 析构自动释放资源。Move-only。
class GpuBuffer
{
public:
    GpuBuffer() = default;

    // 创建 device-local storage buffer（用于 compute shader 读写）。
    static GpuBuffer CreateStorage(VkDevice device, VkPhysicalDevice physical_device,
                                   VkDeviceSize size);

    // 创建 host-visible staging buffer（用于 CPU↔GPU 数据传输）。
    static GpuBuffer CreateStaging(VkDevice device, VkPhysicalDevice physical_device,
                                   VkDeviceSize size);

    // 从 CPU 上传数据到 device-local buffer，通过 staging buffer 中转。
    // staging 必须是 host-visible buffer，大小 >= this buffer。
    bool Upload(void const* data, VkDeviceSize size,
                GpuBuffer& staging, VkCommandPool pool, VkQueue queue);

    // 从 device-local buffer 下载数据到 CPU，通过 staging buffer 中转。
    bool Download(void* data, VkDeviceSize size,
                  GpuBuffer& staging, VkCommandPool pool, VkQueue queue);

    VkBuffer Handle() const { return buffer_; }
    VkDeviceSize Size() const { return size_; }
    bool IsValid() const { return buffer_ != VK_NULL_HANDLE; }

    GpuBuffer(GpuBuffer const&) = delete;
    GpuBuffer& operator=(GpuBuffer const&) = delete;
    GpuBuffer(GpuBuffer&& other) noexcept;
    GpuBuffer& operator=(GpuBuffer&& other) noexcept;
    ~GpuBuffer();

private:
    GpuBuffer(VkDevice device, VkBuffer buffer, VkDeviceMemory memory, VkDeviceSize size);

    static uint32_t FindMemoryType(VkPhysicalDevice physical_device,
                                   uint32_t type_filter, VkMemoryPropertyFlags properties);

    // 在 staging buffer 上执行 map → memcpy → unmap。
    bool WriteStaging(void const* data, VkDeviceSize size);
    bool ReadStaging(void* data, VkDeviceSize size);

    // 录制并提交单次 copy command。
    static bool CopyBuffer(VkDevice device, VkCommandPool pool, VkQueue queue,
                           VkBuffer src, VkBuffer dst, VkDeviceSize size);

    VkDevice device_ = VK_NULL_HANDLE;
    VkBuffer buffer_ = VK_NULL_HANDLE;
    VkDeviceMemory memory_ = VK_NULL_HANDLE;
    VkDeviceSize size_ = 0;
};

}  // namespace onnx_runner
