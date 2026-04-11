// CPU 算子计算辅助常量和函数（L2 大小、tile 计算、OMP 线程数计算）。
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

#ifdef __linux__
#include <unistd.h>
#endif

#ifdef __APPLE__
#include <sys/sysctl.h>
#endif

#include "omp.h"

namespace onnx_runner {

// 获取单核 L2 cache 大小（字节），只查询一次，后续直接返回缓存值。
// Linux: sysconf(_SC_LEVEL2_CACHE_SIZE)
// macOS: sysctl hw.l2cachesize（Apple M 系列和 Intel Mac 均支持）
// 失败或不支持的平台返回 256 KiB 默认值。
inline int64_t GetL2CacheSize()
{
    static int64_t const cached = [] {
        constexpr int64_t kDefault = 256 * 1024;

#ifdef __linux__
        long size = sysconf(_SC_LEVEL2_CACHE_SIZE);
        if (size > 0) return static_cast<int64_t>(size);
#endif

#ifdef __APPLE__
        int64_t size = 0;
        size_t len = sizeof(size);
        if (sysctlbyname("hw.l2cachesize", &size, &len, nullptr, 0) == 0 && size > 0) {
            return size;
        }
#endif

        return kDefault;
    }();
    return cached;
}

// 每个 OMP 线程至少分到的 FLOP 数，低于此值不值得开线程（覆盖线程创建/同步开销）。
constexpr int64_t kMinFlopsPerThread = 100'000;

// 计算矩阵乘的 tile 大小，使工作集适应 L2 cache。
// 根据内层循环实际访问的数据量估算，不同并行策略工作集不同：
//
// batch 并行（matmul）：内层遍历整个 m，工作集 = A tile + B tile + C tile = 3 * T² * elem_size
// 行并行（gemm）：    内层每次处理 1 行，工作集 ≈ B tile = 1 * T² * elem_size
//
// 留一半 L2 给其他数据（栈帧、指令缓存等），向下对齐到 8（SIMD 友好）。
//
// num_working_tiles: 同时需要驻留 L2 的 T×T 子块数量
//   - 方阵 tiling (3 tiles): A tile + B tile + C tile
//   - 行并行 tiling (~1 tile): B tile 为主，A 行和 C 行很小可忽略
// elem_size: 单个元素的字节数（float=4, int8=1, float16=2 等）
inline int64_t ComputeTileSize(int num_working_tiles=3, int64_t elem_size=sizeof(float))
{
    int64_t budget = GetL2CacheSize() / 2;
    int64_t t = static_cast<int64_t>(std::sqrt(
        static_cast<double>(budget) / (num_working_tiles * elem_size)));
    t = (t / 8) * 8;  // 向下对齐到 8
    return std::clamp(t, int64_t{16}, int64_t{1024});
}

// 根据总计算量动态计算 OMP 线程数。
inline int ComputeNumThreads(int64_t total_flops)
{
    return static_cast<int>(
        std::clamp(total_flops / kMinFlopsPerThread,
                   int64_t{1},
                   static_cast<int64_t>(omp_get_max_threads())));
}

}  // namespace onnx_runner
