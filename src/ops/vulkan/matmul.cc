// Vulkan MatMul 算子实现。
// 使用 tiled shared-memory compute shader 加速矩阵乘法。
// 维度处理逻辑与 CPU MatMul 一致：1D 提升、batch broadcast、squeeze 还原。
#include "ops/vulkan/matmul.h"

#include <span>

#include "spdlog/spdlog.h"

#include "onnx/graph.h"
#include "ops/op_registry.h"
#include "tensor/tensor.h"
#include "vulkan/compute_pipeline.h"
#include "vulkan/context.h"
#include "vulkan/gpu_buffer.h"

namespace {

// bin2c 生成的 SPIR-V 字节数据
uint8_t const kMatmulSpv[] = {
#include "matmul.comp.spv.h"
};
std::span<uint8_t const> const kMatmulSpirv{kMatmulSpv, sizeof(kMatmulSpv)};

}  // namespace

namespace onnx_runner {

bool VulkanMatMul::Compute(std::vector<Tensor const*> const& inputs,
                           std::vector<Tensor*> const& outputs,
                           Node const& /*node*/)
{
    if (inputs.size() != 2 || outputs.size() != 1) {
        spdlog::error("VulkanMatMul: expected 2 inputs and 1 output");
        return false;
    }

    auto const* a = inputs[0];
    auto const* b = inputs[1];

    if (a->GetDataType() != DataType::kFloat32 || b->GetDataType() != DataType::kFloat32) {
        spdlog::error("VulkanMatMul: only float32 supported");
        return false;
    }

    auto a_shape = a->GetShape();
    auto b_shape = b->GetShape();

    bool squeeze_front = false;
    bool squeeze_back = false;

    if (static_cast<int>(a_shape.size()) == 1) {
        squeeze_front = true;
        a_shape.insert(a_shape.begin(), 1);
    }
    if (static_cast<int>(b_shape.size()) == 1) {
        squeeze_back = true;
        b_shape.push_back(1);
    }

    int const a_nd = static_cast<int>(a_shape.size());
    int const b_nd = static_cast<int>(b_shape.size());

    int64_t const m = a_shape[a_nd - 2];
    int64_t const k = a_shape[a_nd - 1];
    int64_t const n = b_shape[b_nd - 1];

    if (k != b_shape[b_nd - 2]) {
        spdlog::error("VulkanMatMul: inner dimensions mismatch: {} vs {}", k, b_shape[b_nd - 2]);
        return false;
    }

    Shape a_batch(a_shape.begin(), a_shape.end() - 2);
    Shape b_batch(b_shape.begin(), b_shape.end() - 2);

    auto bc = BroadcastShape(a_batch, b_batch);
    if (!bc) {
        spdlog::error("VulkanMatMul: batch dimensions not broadcastable");
        return false;
    }
    Shape out_batch = *bc;

    Shape out_shape = out_batch;
    out_shape.push_back(m);
    out_shape.push_back(n);

    Tensor result(out_shape, DataType::kFloat32);
    float const* a_data = a->Data<float>();
    float const* b_data = b->Data<float>();
    float* out_data = result.Data<float>();

    int64_t const mat_a_size = m * k;
    int64_t const mat_b_size = k * n;
    int64_t const mat_c_size = m * n;

    int64_t const batch_count = ShapeNumElements(out_batch);
    int const batch_rank = static_cast<int>(out_batch.size());

    auto a_batch_strides = ComputeStrides(a_batch);
    auto b_batch_strides = ComputeStrides(b_batch);
    auto out_batch_strides = ComputeStrides(out_batch);

    // 获取 Vulkan context
    auto& ctx = VulkanContext::Instance();
    if (!ctx.IsValid()) {
        spdlog::error("VulkanMatMul: Vulkan context not valid");
        return false;
    }

    VkDevice device = ctx.Device();
    VkPhysicalDevice physical_device = ctx.PhysicalDevice();
    VkCommandPool cmd_pool = ctx.CommandPool();
    VkQueue queue = ctx.ComputeQueue();

    // 创建 compute pipeline（3 buffers: A, B, C; push constant: 3 × uint32）
    auto pipeline = ComputePipeline::Create(kMatmulSpirv, 3, 3 * sizeof(uint32_t));
    if (!pipeline) {
        spdlog::error("VulkanMatMul: failed to create compute pipeline");
        return false;
    }

    VkDeviceSize const a_bytes = static_cast<VkDeviceSize>(mat_a_size) * sizeof(float);
    VkDeviceSize const b_bytes = static_cast<VkDeviceSize>(mat_b_size) * sizeof(float);
    VkDeviceSize const c_bytes = static_cast<VkDeviceSize>(mat_c_size) * sizeof(float);
    VkDeviceSize const staging_size = std::max({a_bytes, b_bytes, c_bytes});

    // 创建 staging buffer（复用于所有 batch 的 upload/download）
    auto staging = GpuBuffer::CreateStaging(device, physical_device, staging_size);
    if (!staging.IsValid()) {
        spdlog::error("VulkanMatMul: failed to create staging buffer");
        return false;
    }

    uint32_t const group_x = (static_cast<uint32_t>(n) + 15) / 16;
    uint32_t const group_y = (static_cast<uint32_t>(m) + 15) / 16;

    for (int64_t batch = 0; batch < batch_count; ++batch) {
        // 计算 A、B 的 batch offset（broadcast 逻辑）
        int64_t a_offset = 0;
        int64_t b_offset = 0;
        int64_t rem = batch;

        int const a_batch_rank = static_cast<int>(a_batch.size());
        int const b_batch_rank = static_cast<int>(b_batch.size());
        int const a_boff = batch_rank - a_batch_rank;
        int const b_boff = batch_rank - b_batch_rank;

        for (int d = 0; d < batch_rank; ++d) {
            int64_t coord = rem / out_batch_strides[d];
            rem -= coord * out_batch_strides[d];

            int const ad = d - a_boff;
            if (ad >= 0) {
                int64_t ac = (a_batch[ad] == 1) ? 0 : coord;
                a_offset += ac * a_batch_strides[ad];
            }
            int const bd = d - b_boff;
            if (bd >= 0) {
                int64_t bc_coord = (b_batch[bd] == 1) ? 0 : coord;
                b_offset += bc_coord * b_batch_strides[bd];
            }
        }

        float const* a_ptr = a_data + a_offset * mat_a_size;
        float const* b_ptr = b_data + b_offset * mat_b_size;
        float* c_ptr = out_data + batch * mat_c_size;

        // 创建 GPU storage buffers
        auto buf_a = GpuBuffer::CreateStorage(device, physical_device, a_bytes);
        auto buf_b = GpuBuffer::CreateStorage(device, physical_device, b_bytes);
        auto buf_c = GpuBuffer::CreateStorage(device, physical_device, c_bytes);

        if (!buf_a.IsValid() || !buf_b.IsValid() || !buf_c.IsValid()) {
            spdlog::error("VulkanMatMul: failed to create GPU storage buffers");
            return false;
        }

        // Upload A and B
        if (!buf_a.Upload(a_ptr, a_bytes, staging, cmd_pool, queue)) {
            spdlog::error("VulkanMatMul: failed to upload A");
            return false;
        }
        if (!buf_b.Upload(b_ptr, b_bytes, staging, cmd_pool, queue)) {
            spdlog::error("VulkanMatMul: failed to upload B");
            return false;
        }

        // Push constants: {M, K, N}
        uint32_t push_data[3] = {
            static_cast<uint32_t>(m),
            static_cast<uint32_t>(k),
            static_cast<uint32_t>(n),
        };

        std::vector<VkBuffer> buffers = {buf_a.Handle(), buf_b.Handle(), buf_c.Handle()};
        if (!pipeline->Dispatch(buffers, push_data, sizeof(push_data),
                                group_x, group_y, 1)) {
            spdlog::error("VulkanMatMul: dispatch failed");
            return false;
        }

        // Download C
        if (!buf_c.Download(c_ptr, c_bytes, staging, cmd_pool, queue)) {
            spdlog::error("VulkanMatMul: failed to download C");
            return false;
        }
    }

    // 1D squeeze 还原
    if (squeeze_front || squeeze_back) {
        Shape final_shape = out_batch;
        if (!squeeze_front) final_shape.push_back(m);
        if (!squeeze_back) final_shape.push_back(n);
        if (final_shape.empty()) final_shape.push_back(1);
        result.Reshape(std::move(final_shape));
    }

    *outputs[0] = std::move(result);
    return true;
}

}  // namespace onnx_runner

REGISTER_OP_BACKEND(kVulkan, onnx_runner::VulkanMatMul);
