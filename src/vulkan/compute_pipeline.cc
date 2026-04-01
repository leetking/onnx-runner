// ComputePipeline 实现。
#include "vulkan/compute_pipeline.h"

#include <span>
#include <vector>

#include "spdlog/spdlog.h"

#include "vulkan/context.h"

namespace onnx_runner {

std::optional<ComputePipeline> ComputePipeline::Create(std::span<uint8_t const> spirv,
                                                       uint32_t num_buffers, uint32_t push_constant_size)
{
    if (spirv.size() % 4 != 0) {
        spdlog::error("ComputePipeline: SPIR-V size ({}) is not a multiple of 4", spirv.size());
        return std::nullopt;
    }

    auto& ctx = VulkanContext::Instance();
    if (!ctx.IsValid()) {
        spdlog::error("ComputePipeline: Vulkan context not valid");
        return std::nullopt;
    }

    VkDevice device = ctx.Device();
    ComputePipeline pipe;
    pipe.device_ = device;
    pipe.num_buffers_ = num_buffers;

    // Shader module
    VkShaderModuleCreateInfo shader_ci{};
    shader_ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    shader_ci.codeSize = spirv.size();
    shader_ci.pCode = reinterpret_cast<uint32_t const*>(spirv.data());

    if (vkCreateShaderModule(device, &shader_ci, nullptr, &pipe.shader_module_) != VK_SUCCESS) {
        spdlog::error("ComputePipeline: failed to create shader module");
        return std::nullopt;
    }

    // Descriptor set layout: num_buffers 个 STORAGE_BUFFER binding
    std::vector<VkDescriptorSetLayoutBinding> bindings(num_buffers);
    for (uint32_t i = 0; i < num_buffers; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        bindings[i].pImmutableSamplers = nullptr;
    }

    VkDescriptorSetLayoutCreateInfo ds_layout_ci{};
    ds_layout_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    ds_layout_ci.bindingCount = num_buffers;
    ds_layout_ci.pBindings = bindings.data();

    if (vkCreateDescriptorSetLayout(device, &ds_layout_ci, nullptr,
                                    &pipe.descriptor_set_layout_) != VK_SUCCESS) {
        spdlog::error("ComputePipeline: failed to create descriptor set layout");
        return std::nullopt;
    }

    // Pipeline layout
    VkPipelineLayoutCreateInfo layout_ci{};
    layout_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layout_ci.setLayoutCount = 1;
    layout_ci.pSetLayouts = &pipe.descriptor_set_layout_;

    VkPushConstantRange push_range{};
    if (push_constant_size > 0) {
        push_range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        push_range.offset = 0;
        push_range.size = push_constant_size;
        layout_ci.pushConstantRangeCount = 1;
        layout_ci.pPushConstantRanges = &push_range;
    }

    if (vkCreatePipelineLayout(device, &layout_ci, nullptr,
                               &pipe.pipeline_layout_) != VK_SUCCESS) {
        spdlog::error("ComputePipeline: failed to create pipeline layout");
        return std::nullopt;
    }

    // Compute pipeline
    VkComputePipelineCreateInfo pipeline_ci{};
    pipeline_ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pipeline_ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    pipeline_ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    pipeline_ci.stage.module = pipe.shader_module_;
    pipeline_ci.stage.pName = "main";
    pipeline_ci.layout = pipe.pipeline_layout_;

    if (vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pipeline_ci,
                                 nullptr, &pipe.pipeline_) != VK_SUCCESS) {
        spdlog::error("ComputePipeline: failed to create compute pipeline");
        return std::nullopt;
    }

    return pipe;
}

bool ComputePipeline::Dispatch(std::vector<VkBuffer> const& buffers,
                               void const* push_data, uint32_t push_size,
                               uint32_t group_x, uint32_t group_y, uint32_t group_z)
{
    auto& ctx = VulkanContext::Instance();
    VkDevice device = ctx.Device();

    // 一次性 descriptor pool
    VkDescriptorPoolSize pool_size{};
    pool_size.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    pool_size.descriptorCount = num_buffers_;

    VkDescriptorPoolCreateInfo pool_ci{};
    pool_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pool_ci.maxSets = 1;
    pool_ci.poolSizeCount = 1;
    pool_ci.pPoolSizes = &pool_size;

    VkDescriptorPool desc_pool = VK_NULL_HANDLE;
    if (vkCreateDescriptorPool(device, &pool_ci, nullptr, &desc_pool) != VK_SUCCESS) {
        spdlog::error("ComputePipeline::Dispatch: failed to create descriptor pool");
        return false;
    }

    // 分配 descriptor set
    VkDescriptorSetAllocateInfo ds_alloc{};
    ds_alloc.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ds_alloc.descriptorPool = desc_pool;
    ds_alloc.descriptorSetCount = 1;
    ds_alloc.pSetLayouts = &descriptor_set_layout_;

    VkDescriptorSet desc_set = VK_NULL_HANDLE;
    if (vkAllocateDescriptorSets(device, &ds_alloc, &desc_set) != VK_SUCCESS) {
        spdlog::error("ComputePipeline::Dispatch: failed to allocate descriptor set");
        vkDestroyDescriptorPool(device, desc_pool, nullptr);
        return false;
    }

    // 更新 descriptor writes
    std::vector<VkDescriptorBufferInfo> buf_infos(num_buffers_);
    std::vector<VkWriteDescriptorSet> writes(num_buffers_);
    for (uint32_t i = 0; i < num_buffers_; ++i) {
        buf_infos[i].buffer = buffers[i];
        buf_infos[i].offset = 0;
        buf_infos[i].range = VK_WHOLE_SIZE;

        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].pNext = nullptr;
        writes[i].dstSet = desc_set;
        writes[i].dstBinding = i;
        writes[i].dstArrayElement = 0;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &buf_infos[i];
        writes[i].pImageInfo = nullptr;
        writes[i].pTexelBufferView = nullptr;
    }
    vkUpdateDescriptorSets(device, num_buffers_, writes.data(), 0, nullptr);

    // Command buffer
    VkCommandPool cmd_pool = ctx.CommandPool();

    VkCommandBufferAllocateInfo cmd_alloc{};
    cmd_alloc.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cmd_alloc.commandPool = cmd_pool;
    cmd_alloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cmd_alloc.commandBufferCount = 1;

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    if (vkAllocateCommandBuffers(device, &cmd_alloc, &cmd) != VK_SUCCESS) {
        spdlog::error("ComputePipeline::Dispatch: failed to allocate command buffer");
        vkDestroyDescriptorPool(device, desc_pool, nullptr);
        return false;
    }

    VkCommandBufferBeginInfo begin_info{};
    begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &begin_info);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout_,
                            0, 1, &desc_set, 0, nullptr);

    if (push_data && push_size > 0) {
        vkCmdPushConstants(cmd, pipeline_layout_, VK_SHADER_STAGE_COMPUTE_BIT,
                           0, push_size, push_data);
    }

    vkCmdDispatch(cmd, group_x, group_y, group_z);

    vkEndCommandBuffer(cmd);

    // Submit + fence wait
    VkFenceCreateInfo fence_ci{};
    fence_ci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    VkFence fence = VK_NULL_HANDLE;
    vkCreateFence(device, &fence_ci, nullptr, &fence);

    VkSubmitInfo submit_info{};
    submit_info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit_info.commandBufferCount = 1;
    submit_info.pCommandBuffers = &cmd;

    vkQueueSubmit(ctx.ComputeQueue(), 1, &submit_info, fence);
    vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX);

    // 清理临时资源
    vkDestroyFence(device, fence, nullptr);
    vkFreeCommandBuffers(device, cmd_pool, 1, &cmd);
    vkDestroyDescriptorPool(device, desc_pool, nullptr);

    return true;
}

ComputePipeline::ComputePipeline(ComputePipeline&& other) noexcept
    : device_(other.device_)
    , shader_module_(other.shader_module_)
    , descriptor_set_layout_(other.descriptor_set_layout_)
    , pipeline_layout_(other.pipeline_layout_)
    , pipeline_(other.pipeline_)
    , num_buffers_(other.num_buffers_)
{
    other.device_ = VK_NULL_HANDLE;
    other.shader_module_ = VK_NULL_HANDLE;
    other.descriptor_set_layout_ = VK_NULL_HANDLE;
    other.pipeline_layout_ = VK_NULL_HANDLE;
    other.pipeline_ = VK_NULL_HANDLE;
    other.num_buffers_ = 0;
}

ComputePipeline& ComputePipeline::operator=(ComputePipeline&& other) noexcept
{
    if (this != &other) {
        Destroy();
        device_ = other.device_;
        shader_module_ = other.shader_module_;
        descriptor_set_layout_ = other.descriptor_set_layout_;
        pipeline_layout_ = other.pipeline_layout_;
        pipeline_ = other.pipeline_;
        num_buffers_ = other.num_buffers_;
        other.device_ = VK_NULL_HANDLE;
        other.shader_module_ = VK_NULL_HANDLE;
        other.descriptor_set_layout_ = VK_NULL_HANDLE;
        other.pipeline_layout_ = VK_NULL_HANDLE;
        other.pipeline_ = VK_NULL_HANDLE;
        other.num_buffers_ = 0;
    }
    return *this;
}

ComputePipeline::~ComputePipeline()
{
    Destroy();
}

void ComputePipeline::Destroy()
{
    if (device_ == VK_NULL_HANDLE) return;

    if (pipeline_ != VK_NULL_HANDLE) {
        vkDestroyPipeline(device_, pipeline_, nullptr);
    }
    if (pipeline_layout_ != VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(device_, pipeline_layout_, nullptr);
    }
    if (descriptor_set_layout_ != VK_NULL_HANDLE) {
        vkDestroyDescriptorSetLayout(device_, descriptor_set_layout_, nullptr);
    }
    if (shader_module_ != VK_NULL_HANDLE) {
        vkDestroyShaderModule(device_, shader_module_, nullptr);
    }
}

}  // namespace onnx_runner
