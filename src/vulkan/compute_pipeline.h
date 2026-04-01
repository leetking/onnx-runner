// Vulkan compute pipeline 封装。RAII 管理 shader module、descriptor layout、pipeline。
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include "vulkan/vulkan.h"

namespace onnx_runner {

// RAII 封装的 Vulkan compute pipeline。
// 管理 shader module、descriptor set layout、pipeline layout、VkPipeline 的完整生命周期。
// Move-only，析构自动释放所有资源。
class ComputePipeline
{
public:
    // 从嵌入的 SPIR-V 数据创建 compute pipeline。
    // spirv: SPIR-V 字节码（长度必须是 4 的倍数）
    // num_buffers: descriptor set 中 storage buffer 数量（binding 0, 1, 2…）
    // push_constant_size: push constant 范围大小（字节），0 表示不使用
    static std::optional<ComputePipeline> Create(std::span<uint8_t const> spirv,
                                                 uint32_t num_buffers, uint32_t push_constant_size);

    // 录制并提交 compute dispatch，同步等待完成。
    // buffers: 对应 binding 0..N-1 的 VkBuffer handles
    // push_data: push constant 数据指针，nullptr 表示不使用
    // push_size: push constant 数据大小（字节）
    // group_x/y/z: dispatch workgroup 数量
    bool Dispatch(std::vector<VkBuffer> const& buffers,
                  void const* push_data, uint32_t push_size,
                  uint32_t group_x, uint32_t group_y, uint32_t group_z);

    ComputePipeline(ComputePipeline const&) = delete;
    ComputePipeline& operator=(ComputePipeline const&) = delete;
    ComputePipeline(ComputePipeline&& other) noexcept;
    ComputePipeline& operator=(ComputePipeline&& other) noexcept;
    ~ComputePipeline();

private:
    ComputePipeline() = default;
    void Destroy();

    VkDevice device_ = VK_NULL_HANDLE;
    VkShaderModule shader_module_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout descriptor_set_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout pipeline_layout_ = VK_NULL_HANDLE;
    VkPipeline pipeline_ = VK_NULL_HANDLE;
    uint32_t num_buffers_ = 0;
};

}  // namespace onnx_runner
