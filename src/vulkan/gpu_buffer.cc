// GpuBuffer 实现。
#include "vulkan/gpu_buffer.h"

#include <cstring>
#include <utility>

#include "spdlog/spdlog.h"

#include "vulkan/command_helpers.h"
#include "vulkan/vk_formatter.h"

namespace onnx_runner {

GpuBuffer::GpuBuffer(vk::Device device, vk::Buffer buffer, vk::DeviceMemory memory, vk::DeviceSize size)
    : device_(device), buffer_(buffer), memory_(memory), size_(size)
{
}

GpuBuffer::GpuBuffer(GpuBuffer&& other) noexcept
    : device_(std::exchange(other.device_, nullptr))
    , buffer_(std::exchange(other.buffer_, nullptr))
    , memory_(std::exchange(other.memory_, nullptr))
    , size_(std::exchange(other.size_, 0))
{
}

GpuBuffer& GpuBuffer::operator=(GpuBuffer&& other) noexcept
{
    if (this != &other) {
        Release();
        device_ = std::exchange(other.device_, nullptr);
        buffer_ = std::exchange(other.buffer_, nullptr);
        memory_ = std::exchange(other.memory_, nullptr);
        size_ = std::exchange(other.size_, 0);
    }
    return *this;
}

GpuBuffer::~GpuBuffer()
{
    Release();
}

void GpuBuffer::Release()
{
    if (buffer_) {
        device_.destroyBuffer(buffer_);
        buffer_ = nullptr;
    }
    if (memory_) {
        device_.freeMemory(memory_);
        memory_ = nullptr;
    }
}

uint32_t GpuBuffer::FindMemoryType(vk::PhysicalDevice physical_device,
                                    uint32_t type_filter, vk::MemoryPropertyFlags properties)
{
    auto mem_props = physical_device.getMemoryProperties();

    for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
        if ((type_filter & (1u << i)) &&
            (mem_props.memoryTypes[i].propertyFlags & properties) == properties) {
            return i;
        }
    }
    return UINT32_MAX;
}

GpuBuffer GpuBuffer::CreateBuffer(vk::Device device, vk::PhysicalDevice physical_device,
                                   vk::DeviceSize size, vk::BufferUsageFlags usage,
                                   vk::MemoryPropertyFlags mem_props)
{
    auto [buf_result, buffer] = device.createBuffer({{}, size, usage});
    if (buf_result != vk::Result::eSuccess) {
        spdlog::error("GpuBuffer: failed to create buffer: {}", buf_result);
        return {};
    }

    auto mem_reqs = device.getBufferMemoryRequirements(buffer);

    uint32_t mem_type = FindMemoryType(physical_device, mem_reqs.memoryTypeBits, mem_props);
    if (mem_type == UINT32_MAX) {
        spdlog::error("GpuBuffer: no suitable memory type found");
        device.destroyBuffer(buffer);
        return {};
    }

    auto [mem_result, memory] = device.allocateMemory({mem_reqs.size, mem_type});
    if (mem_result != vk::Result::eSuccess) {
        spdlog::error("GpuBuffer: failed to allocate memory: {}", mem_result);
        device.destroyBuffer(buffer);
        return {};
    }

    auto bind_result = device.bindBufferMemory(buffer, memory, 0);
    if (bind_result != vk::Result::eSuccess) {
        spdlog::error("GpuBuffer: failed to bind memory: {}", bind_result);
        device.freeMemory(memory);
        device.destroyBuffer(buffer);
        return {};
    }

    return GpuBuffer(device, buffer, memory, size);
}

GpuBuffer GpuBuffer::CreateStorage(vk::Device device, vk::PhysicalDevice physical_device,
                                    vk::DeviceSize size)
{
    return CreateBuffer(device, physical_device, size,
                        vk::BufferUsageFlagBits::eStorageBuffer |
                            vk::BufferUsageFlagBits::eTransferSrc |
                            vk::BufferUsageFlagBits::eTransferDst,
                        vk::MemoryPropertyFlagBits::eDeviceLocal);
}

GpuBuffer GpuBuffer::CreateStaging(vk::Device device, vk::PhysicalDevice physical_device,
                                    vk::DeviceSize size)
{
    return CreateBuffer(device, physical_device, size,
                        vk::BufferUsageFlagBits::eTransferSrc |
                            vk::BufferUsageFlagBits::eTransferDst,
                        vk::MemoryPropertyFlagBits::eHostVisible |
                            vk::MemoryPropertyFlagBits::eHostCoherent);
}

bool GpuBuffer::WriteStaging(void const* data, vk::DeviceSize size)
{
    auto [result, mapped] = device_.mapMemory(memory_, 0, size);
    if (result != vk::Result::eSuccess) {
        spdlog::error("GpuBuffer: failed to map staging memory for write: {}", result);
        return false;
    }
    std::memcpy(mapped, data, size);
    device_.unmapMemory(memory_);
    return true;
}

bool GpuBuffer::ReadStaging(void* data, vk::DeviceSize size)
{
    auto [result, mapped] = device_.mapMemory(memory_, 0, size);
    if (result != vk::Result::eSuccess) {
        spdlog::error("GpuBuffer: failed to map staging memory for read: {}", result);
        return false;
    }
    std::memcpy(data, mapped, size);
    device_.unmapMemory(memory_);
    return true;
}

bool GpuBuffer::Upload(void const* data, vk::DeviceSize size,
                        GpuBuffer& staging, vk::CommandPool pool, vk::Queue queue)
{
    if (!staging.WriteStaging(data, size)) return false;
    return SubmitOneTimeCommands(device_, pool, queue, [&](vk::CommandBuffer cmd) {
        cmd.copyBuffer(staging.buffer_, buffer_, vk::BufferCopy{0, 0, size});
    });
}

bool GpuBuffer::Download(void* data, vk::DeviceSize size,
                          GpuBuffer& staging, vk::CommandPool pool, vk::Queue queue)
{
    bool ok = SubmitOneTimeCommands(device_, pool, queue, [&](vk::CommandBuffer cmd) {
        cmd.copyBuffer(buffer_, staging.buffer_, vk::BufferCopy{0, 0, size});
    });
    if (!ok) return false;
    return staging.ReadStaging(data, size);
}

}  // namespace onnx_runner
