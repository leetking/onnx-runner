// GpuBuffer 实现。
#include "vulkan/gpu_buffer.h"

#include <cstring>

#include "spdlog/spdlog.h"

namespace onnx_runner {

GpuBuffer::GpuBuffer(VkDevice device, VkBuffer buffer, VkDeviceMemory memory, VkDeviceSize size)
    : device_(device), buffer_(buffer), memory_(memory), size_(size)
{
}

GpuBuffer::GpuBuffer(GpuBuffer&& other) noexcept
    : device_(other.device_), buffer_(other.buffer_), memory_(other.memory_), size_(other.size_)
{
    other.device_ = VK_NULL_HANDLE;
    other.buffer_ = VK_NULL_HANDLE;
    other.memory_ = VK_NULL_HANDLE;
    other.size_ = 0;
}

GpuBuffer& GpuBuffer::operator=(GpuBuffer&& other) noexcept
{
    if (this != &other) {
        // 释放自身资源
        if (buffer_ != VK_NULL_HANDLE) {
            vkDestroyBuffer(device_, buffer_, nullptr);
        }
        if (memory_ != VK_NULL_HANDLE) {
            vkFreeMemory(device_, memory_, nullptr);
        }
        device_ = other.device_;
        buffer_ = other.buffer_;
        memory_ = other.memory_;
        size_ = other.size_;
        other.device_ = VK_NULL_HANDLE;
        other.buffer_ = VK_NULL_HANDLE;
        other.memory_ = VK_NULL_HANDLE;
        other.size_ = 0;
    }
    return *this;
}

GpuBuffer::~GpuBuffer()
{
    if (buffer_ != VK_NULL_HANDLE) {
        vkDestroyBuffer(device_, buffer_, nullptr);
    }
    if (memory_ != VK_NULL_HANDLE) {
        vkFreeMemory(device_, memory_, nullptr);
    }
}

uint32_t GpuBuffer::FindMemoryType(VkPhysicalDevice physical_device,
                                    uint32_t type_filter, VkMemoryPropertyFlags properties)
{
    VkPhysicalDeviceMemoryProperties mem_props{};
    vkGetPhysicalDeviceMemoryProperties(physical_device, &mem_props);

    for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
        if ((type_filter & (1u << i)) &&
            (mem_props.memoryTypes[i].propertyFlags & properties) == properties) {
            return i;
        }
    }
    return UINT32_MAX;
}

GpuBuffer GpuBuffer::CreateStorage(VkDevice device, VkPhysicalDevice physical_device,
                                    VkDeviceSize size)
{
    VkBufferCreateInfo buf_ci{};
    buf_ci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    buf_ci.size = size;
    buf_ci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                   VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                   VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    buf_ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VkBuffer buffer = VK_NULL_HANDLE;
    if (vkCreateBuffer(device, &buf_ci, nullptr, &buffer) != VK_SUCCESS) {
        spdlog::error("GpuBuffer: failed to create storage buffer");
        return {};
    }

    VkMemoryRequirements mem_reqs{};
    vkGetBufferMemoryRequirements(device, buffer, &mem_reqs);

    uint32_t mem_type = FindMemoryType(
        physical_device, mem_reqs.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mem_type == UINT32_MAX) {
        spdlog::error("GpuBuffer: no device-local memory type found");
        vkDestroyBuffer(device, buffer, nullptr);
        return {};
    }

    VkMemoryAllocateInfo alloc_info{};
    alloc_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    alloc_info.allocationSize = mem_reqs.size;
    alloc_info.memoryTypeIndex = mem_type;

    VkDeviceMemory memory = VK_NULL_HANDLE;
    if (vkAllocateMemory(device, &alloc_info, nullptr, &memory) != VK_SUCCESS) {
        spdlog::error("GpuBuffer: failed to allocate device memory");
        vkDestroyBuffer(device, buffer, nullptr);
        return {};
    }

    vkBindBufferMemory(device, buffer, memory, 0);
    return GpuBuffer(device, buffer, memory, size);
}

GpuBuffer GpuBuffer::CreateStaging(VkDevice device, VkPhysicalDevice physical_device,
                                    VkDeviceSize size)
{
    VkBufferCreateInfo buf_ci{};
    buf_ci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    buf_ci.size = size;
    buf_ci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    buf_ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VkBuffer buffer = VK_NULL_HANDLE;
    if (vkCreateBuffer(device, &buf_ci, nullptr, &buffer) != VK_SUCCESS) {
        spdlog::error("GpuBuffer: failed to create staging buffer");
        return {};
    }

    VkMemoryRequirements mem_reqs{};
    vkGetBufferMemoryRequirements(device, buffer, &mem_reqs);

    uint32_t mem_type = FindMemoryType(
        physical_device, mem_reqs.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (mem_type == UINT32_MAX) {
        spdlog::error("GpuBuffer: no host-visible memory type found");
        vkDestroyBuffer(device, buffer, nullptr);
        return {};
    }

    VkMemoryAllocateInfo alloc_info{};
    alloc_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    alloc_info.allocationSize = mem_reqs.size;
    alloc_info.memoryTypeIndex = mem_type;

    VkDeviceMemory memory = VK_NULL_HANDLE;
    if (vkAllocateMemory(device, &alloc_info, nullptr, &memory) != VK_SUCCESS) {
        spdlog::error("GpuBuffer: failed to allocate staging memory");
        vkDestroyBuffer(device, buffer, nullptr);
        return {};
    }

    vkBindBufferMemory(device, buffer, memory, 0);
    return GpuBuffer(device, buffer, memory, size);
}

bool GpuBuffer::WriteStaging(void const* data, VkDeviceSize size)
{
    void* mapped = nullptr;
    if (vkMapMemory(device_, memory_, 0, size, 0, &mapped) != VK_SUCCESS) {
        spdlog::error("GpuBuffer: failed to map staging memory for write");
        return false;
    }
    std::memcpy(mapped, data, size);
    vkUnmapMemory(device_, memory_);
    return true;
}

bool GpuBuffer::ReadStaging(void* data, VkDeviceSize size)
{
    void* mapped = nullptr;
    if (vkMapMemory(device_, memory_, 0, size, 0, &mapped) != VK_SUCCESS) {
        spdlog::error("GpuBuffer: failed to map staging memory for read");
        return false;
    }
    std::memcpy(data, mapped, size);
    vkUnmapMemory(device_, memory_);
    return true;
}

bool GpuBuffer::CopyBuffer(VkDevice device, VkCommandPool pool, VkQueue queue,
                            VkBuffer src, VkBuffer dst, VkDeviceSize size)
{
    VkCommandBufferAllocateInfo alloc_info{};
    alloc_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    alloc_info.commandPool = pool;
    alloc_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    alloc_info.commandBufferCount = 1;

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    if (vkAllocateCommandBuffers(device, &alloc_info, &cmd) != VK_SUCCESS) {
        return false;
    }

    VkCommandBufferBeginInfo begin_info{};
    begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &begin_info);

    VkBufferCopy region{};
    region.size = size;
    vkCmdCopyBuffer(cmd, src, dst, 1, &region);

    vkEndCommandBuffer(cmd);

    VkSubmitInfo submit_info{};
    submit_info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit_info.commandBufferCount = 1;
    submit_info.pCommandBuffers = &cmd;

    VkFence fence = VK_NULL_HANDLE;
    VkFenceCreateInfo fence_ci{};
    fence_ci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    vkCreateFence(device, &fence_ci, nullptr, &fence);

    vkQueueSubmit(queue, 1, &submit_info, fence);
    vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX);

    vkDestroyFence(device, fence, nullptr);
    vkFreeCommandBuffers(device, pool, 1, &cmd);
    return true;
}

bool GpuBuffer::Upload(void const* data, VkDeviceSize size,
                        GpuBuffer& staging, VkCommandPool pool, VkQueue queue)
{
    if (!staging.WriteStaging(data, size)) return false;
    return CopyBuffer(device_, pool, queue, staging.buffer_, buffer_, size);
}

bool GpuBuffer::Download(void* data, VkDeviceSize size,
                          GpuBuffer& staging, VkCommandPool pool, VkQueue queue)
{
    if (!CopyBuffer(device_, pool, queue, buffer_, staging.buffer_, size)) return false;
    return staging.ReadStaging(data, size);
}

}  // namespace onnx_runner
