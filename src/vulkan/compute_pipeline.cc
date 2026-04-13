// ComputePipeline 实现。
#include "vulkan/compute_pipeline.h"

#include <span>
#include <utility>
#include <vector>

#include "spdlog/spdlog.h"

#include "vulkan/command_helpers.h"
#include "vulkan/context.h"
#include "scope_guard.h"
#include "vulkan/vk_formatter.h"

namespace onnx_runner {

// 创建计算管线
// 1. 绑定 shader 代码 (shader module)
// 2. 创建内存资源 descriptor set layout
// 3. 创建 pipeline layout（push constant)
// 4. 创建 compute pipeline（指定 shader 执行的阶段）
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

    auto device = ctx.Device();
    ComputePipeline pipe;
    pipe.device_ = device;
    pipe.num_buffers_ = num_buffers;

    // Shader module（shader 代码）
    vk::ShaderModuleCreateInfo shader_ci{
        {}, spirv.size(), reinterpret_cast<uint32_t const*>(spirv.data()),
    };

    auto [shader_result, shader_module] = device.createShaderModule(shader_ci);
    if (shader_result != vk::Result::eSuccess) {
        spdlog::error("ComputePipeline: failed to create shader module: {}", shader_result);
        return std::nullopt;
    }
    pipe.shader_module_ = shader_module;

    // Descriptor set layout: num_buffers 个 STORAGE_BUFFER binding
    // Shader 本身不持有资源，而是通过 descriptor set 间接引用这些资源（类比 file descriptor)
    // 1. 可以有多个 set，每个 set 可以有多个 binding，所以对应到 GLSL 中的 layout(set=i, binding=j)
    // 2. layout 编译器确定，驱动可以优化内存布局
    // 3. set 可以复用，绑定到多个 dispatch，而不需要每次重建
    // 4. descriptor type
    //    - eStorageBuffer: SSBO (Shader Storage Buffer Object) 容量大，访问速度较慢
    //    - eUniformBuffer: UBO 容量小，访问速度较快
    //    - eStorageImage: image 可读写的图像（或者用作一般用途的 buffer)
    //    - eSampledImage: texture  只读采样的图像
    //    - ...
    std::vector<vk::DescriptorSetLayoutBinding> bindings(num_buffers);
    for (uint32_t i = 0; i < num_buffers; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorType = vk::DescriptorType::eStorageBuffer;        // SSBO, GLSL: buffer { float data[]; }
        bindings[i].descriptorCount = 1;                                        // > 1 为数组，GLSL: buffer { ... } bufs[n];
        bindings[i].stageFlags = vk::ShaderStageFlagBits::eCompute;             // 管线的哪些阶段可以访问
        bindings[i].pImmutableSamplers = nullptr;
    }
    vk::DescriptorSetLayoutCreateInfo ds_layout_ci{{}, bindings};
    auto [ds_result, ds_layout] = device.createDescriptorSetLayout(ds_layout_ci);
    if (ds_result != vk::Result::eSuccess) {
        spdlog::error("ComputePipeline: failed to create descriptor set layout: {}", ds_result);
        return std::nullopt;
    }
    pipe.descriptor_set_layout_ = ds_layout;

    // Pipeline layout：类似 shader 的函数签名
    // push constant 直接嵌入 command buffer 中的常量，类比指令中的立即数 immediate operand，
    // 容量小（>= 128B，通常 256B），速度极快，无需分配显存
    vk::PipelineLayoutCreateInfo layout_ci{{}, pipe.descriptor_set_layout_};
    vk::PushConstantRange push_range{vk::ShaderStageFlagBits::eCompute, 0, push_constant_size}; // stage, offset, size
    if (push_constant_size > 0) {
        layout_ci.pushConstantRangeCount = 1;
        layout_ci.pPushConstantRanges = &push_range;
    }
    auto [layout_result, pipeline_layout] = device.createPipelineLayout(layout_ci);
    if (layout_result != vk::Result::eSuccess) {
        spdlog::error("ComputePipeline: failed to create pipeline layout: {}", layout_result);
        return std::nullopt;
    }
    pipe.pipeline_layout_ = pipeline_layout;

    // 创建：Compute pipeline（指定 shader 执行的阶段，计算管线就一个阶段）
    vk::PipelineShaderStageCreateInfo stage_ci{
        {},
        vk::ShaderStageFlagBits::eCompute,      // 执行阶段
        pipe.shader_module_,                    // shader module（“执行的代码”）
        "main",                                 // 入口函数
    };
    // pipeline layout 是 pipeline 接口的一部分，所以创建 pipeline 需要引用它
    vk::ComputePipelineCreateInfo pipeline_ci{{}, stage_ci, pipe.pipeline_layout_};     
    // createComputePipelines 支持批量创建管线，pipeline_ci 位置接受 ArrayProxy，所以返回 Array
    auto [pipe_result, pipelines] = device.createComputePipelines(nullptr, pipeline_ci);
    if (pipe_result != vk::Result::eSuccess || pipelines.size() == 0) {
        spdlog::error("ComputePipeline: failed to create compute pipeline: {}, pipelines.size {}", pipe_result, pipelines.size());
        return std::nullopt;
    }
    pipe.pipeline_ = pipelines[0];

    return pipe;
}

bool ComputePipeline::Dispatch(std::vector<vk::Buffer> const& buffers,
                               void const* push_data, uint32_t push_size,
                               uint32_t group_x, uint32_t group_y, uint32_t group_z)
{
    auto& ctx = VulkanContext::Instance();
    auto device = ctx.Device();

    // 一次性 descriptor pool
    vk::DescriptorPoolSize pool_size{vk::DescriptorType::eStorageBuffer, num_buffers_};
    vk::DescriptorPoolCreateInfo pool_ci{{}, 1, pool_size};
    auto [pool_result, pool_handle] = device.createDescriptorPool(pool_ci);
    if (pool_result != vk::Result::eSuccess) {
        spdlog::error("ComputePipeline::Dispatch: failed to create descriptor pool: {}",
                      pool_result);
        return false;
    }
    vk::DescriptorPool desc_pool = pool_handle;
    // descriptor pool 销毁时自动释放其中所有 descriptor set，无需单独 free
    auto cleanup_pool = ScopeGuard([&device, desc_pool] { device.destroyDescriptorPool(desc_pool); });

    // 分配 descriptor set
    vk::DescriptorSetAllocateInfo ds_alloc{desc_pool, descriptor_set_layout_};
    auto [ds_result, desc_sets] = device.allocateDescriptorSets(ds_alloc);
    if (ds_result != vk::Result::eSuccess) {
        spdlog::error("ComputePipeline::Dispatch: failed to allocate descriptor set: {}",
                      ds_result);
        return false;
    }
    auto desc_set = desc_sets[0];

    // 更新 descriptor writes
    std::vector<vk::DescriptorBufferInfo> buf_infos(num_buffers_);
    std::vector<vk::WriteDescriptorSet> writes(num_buffers_);
    for (uint32_t i = 0; i < num_buffers_; ++i) {
        // 使用这个 buffer 的那部分内存 [0, VK_WHOLE_SIZE) 表示整个 buffer
        // [0, 1024) 表示前 1024 字节
        buf_infos[i] = vk::DescriptorBufferInfo{buffers[i], 0, VK_WHOLE_SIZE};

        writes[i].dstSet = desc_set;
        writes[i].dstBinding = i;
        writes[i].dstArrayElement = 0;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = vk::DescriptorType::eStorageBuffer;
        writes[i].pBufferInfo = &buf_infos[i];
    }
    device.updateDescriptorSets(writes, {});

    // 录制并提交 compute dispatch
    auto cmd_pool = ctx.CommandPool();
    return SubmitOneTimeCommands(device, cmd_pool, ctx.ComputeQueue(),
        [&](vk::CommandBuffer cmd) {
            cmd.bindPipeline(vk::PipelineBindPoint::eCompute, pipeline_);
            cmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute, pipeline_layout_, 0, desc_set, {});
            if (push_data && push_size > 0) {
                cmd.pushConstants(pipeline_layout_, vk::ShaderStageFlagBits::eCompute,
                                  0, push_size, push_data);
            }

            cmd.dispatch(group_x, group_y, group_z);
        });
}

ComputePipeline::ComputePipeline(ComputePipeline&& other) noexcept
    : device_(std::exchange(other.device_, nullptr))
    , shader_module_(std::exchange(other.shader_module_, nullptr))
    , descriptor_set_layout_(std::exchange(other.descriptor_set_layout_, nullptr))
    , pipeline_layout_(std::exchange(other.pipeline_layout_, nullptr))
    , pipeline_(std::exchange(other.pipeline_, nullptr))
    , num_buffers_(std::exchange(other.num_buffers_, 0))
{
}

ComputePipeline& ComputePipeline::operator=(ComputePipeline&& other) noexcept
{
    if (this != &other) {
        Destroy();
        device_ = std::exchange(other.device_, nullptr);
        shader_module_ = std::exchange(other.shader_module_, nullptr);
        descriptor_set_layout_ = std::exchange(other.descriptor_set_layout_, nullptr);
        pipeline_layout_ = std::exchange(other.pipeline_layout_, nullptr);
        pipeline_ = std::exchange(other.pipeline_, nullptr);
        num_buffers_ = std::exchange(other.num_buffers_, 0);
    }
    return *this;
}

ComputePipeline::~ComputePipeline()
{
    Destroy();
}

void ComputePipeline::Destroy()
{
    if (!device_) return;

    if (pipeline_) device_.destroyPipeline(pipeline_);
    if (pipeline_layout_) device_.destroyPipelineLayout(pipeline_layout_);
    if (descriptor_set_layout_) device_.destroyDescriptorSetLayout(descriptor_set_layout_);
    if (shader_module_) device_.destroyShaderModule(shader_module_);

    device_ = nullptr;
}

}  // namespace onnx_runner
