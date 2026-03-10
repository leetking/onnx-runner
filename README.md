# onnx-runner

从零实现的轻量级 ONNX 模型推理引擎。**不依赖 onnx-runtime**，仅使用 protobuf 解析 `.onnx` 文件，手写全部算子实现，深入理解推理引擎内部原理与高性能计算优化。

## 项目目标

1. **解析 ONNX 模型**：直接使用 protobuf 解析 `onnx.proto`，构建内部计算图表示（Graph / Node / Tensor）
2. **手写核心算子**：实现 Conv、MatMul、Gemm、Relu、BatchNorm、Pool、Softmax、Reshape、Add、Flatten、Concat 等常见算子
3. **构建推理引擎**：计算图拓扑排序、shape 推断、按序执行、内存规划
4. **OpenMP 并行优化**：对计算密集型算子（Conv、MatMul）进行多线程并行加速
5. **Vulkan Compute 后端**：使用 Vulkan Compute Shader 实现 GPU 侧推理加速

## 技术栈

| 组件 | 技术选型 |
|------|---------|
| 语言 | C++20（可选用 C++23 特性） |
| 构建 | CMake 3.20+ / xmake |
| 模型解析 | protobuf（直接编译 onnx.proto3） |
| CPU 并行 | OpenMP |
| GPU 计算 | Vulkan 1.2+ Compute Shader |
| 测试 | GoogleTest |
| 依赖管理 | CMake FetchContent / xmake packages |

### 不依赖的东西

- ~~onnx-runtime~~：本项目的核心目的就是自己实现推理逻辑
- ~~onnx 官方 C++ 库~~：仅使用其 `onnx.proto3` 定义文件，通过 protobuf 直接生成 C++ 代码
- ~~cuDNN / MKL-DNN~~：算子全部手写，学习为主

## 项目结构

```
onnx-runner/
├── CMakeLists.txt                # CMake 顶层构建
├── xmake.lua                     # xmake 构建配置
├── README.md
├── PLAN.md                       # 学习计划与里程碑
├── proto/
│   └── onnx.proto3               # ONNX protobuf 定义（从 onnx 仓库获取）
├── src/
│   ├── main.cc                   # 入口：加载模型 → 构建图 → 推理 → 输出结果
│   ├── onnx/
│   │   ├── model_loader.h        # 解析 .onnx 文件，构建内部 Graph
│   │   ├── model_loader.cc
│   │   ├── graph.h               # 计算图：节点、边、拓扑排序
│   │   └── graph.cc
│   ├── tensor/
│   │   ├── tensor.h              # N 维张量：存储、shape、数据类型、视图
│   │   ├── tensor.cc
│   │   ├── shape.h               # Shape 工具与推断
│   │   └── shape.cc
│   ├── ops/
│   │   ├── operator.h            # 算子基类接口
│   │   ├── op_registry.h         # 算子注册表（字符串 → 工厂函数）
│   │   ├── op_registry.cc
│   │   ├── cpu/                  # CPU 算子实现（含 OpenMP 并行）
│   │   │   ├── conv.{h,cc}       # Conv2d：im2col + GEMM / 直接卷积
│   │   │   ├── matmul.{h,cc}     # MatMul / Gemm
│   │   │   ├── relu.{h,cc}       # Relu / LeakyRelu
│   │   │   ├── batchnorm.{h,cc}  # BatchNormalization
│   │   │   ├── pool.{h,cc}       # MaxPool / AveragePool / GlobalAveragePool
│   │   │   ├── softmax.{h,cc}    # Softmax
│   │   │   ├── reshape.{h,cc}    # Reshape / Flatten / Squeeze / Unsqueeze
│   │   │   ├── add.{h,cc}        # Add / Sub / Mul / Div（element-wise + broadcast）
│   │   │   └── concat.{h,cc}     # Concat
│   │   └── vulkan/               # Vulkan Compute 后端
│   │       ├── vk_context.{h,cc}       # Vulkan 实例、设备、队列、命令池
│   │       ├── vk_buffer.{h,cc}        # GPU Buffer 管理
│   │       ├── vk_pipeline.{h,cc}      # Compute Pipeline 封装
│   │       ├── shaders/                # GLSL Compute Shader 源码
│   │       │   ├── matmul.comp
│   │       │   ├── conv.comp
│   │       │   ├── relu.comp
│   │       │   └── pool.comp
│   │       └── ops/                    # Vulkan 算子实现
│   │           ├── vk_matmul.{h,cc} 
│   │           ├── vk_conv.{h,cc} 
│   │           └── vk_relu.{h,cc} 
│   └── runtime/
│       ├── session.h             # 推理会话：加载 → shape推断 → 执行 → 取结果
│       ├── session.cc
│       ├── allocator.h           # 内存池 / Arena 分配器
│       └── allocator.cc
├── tests/
│   ├── test_tensor.cc
│   ├── test_ops.cc               # 单个算子正确性测试（对比 numpy/onnxruntime 结果）
│   ├── test_loader.cc
│   ├── test_graph.cc
│   └── test_session.cc           # 端到端推理测试
├── tools/
│   ├── gen_test_data.py          # 用 numpy/onnxruntime 生成算子测试数据
│   └── export_model.py           # 用 PyTorch 导出测试用 ONNX 模型
├── models/                       # 测试用 ONNX 模型（MNIST、MobileNet 等）
│   └── .gitkeep
└── third_party/
    └── .gitkeep
```

## 构建

### CMake

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)

# 启用 Vulkan
cmake -B build -DCMAKE_BUILD_TYPE=Release -DENABLE_VULKAN=ON
cmake --build build -j$(nproc)
```

### xmake

```bash
xmake f -m release
xmake -j$(nproc)

# 启用 Vulkan
xmake f -m release --vulkan=y
xmake -j$(nproc)
```

## 运行

```bash
# 基本推理
./build/onnx_runner --model models/mnist.onnx --input test_input.bin

# 指定后端
./build/onnx_runner --model models/mnist.onnx --input test_input.bin --backend vulkan

# 性能基准测试
./build/onnx_runner --model models/mnist.onnx --input test_input.bin --benchmark --iterations 100
```

## 参考资料

- onnx 模型在线可视化查看 https://netron.app/
- [ONNX IR 规范](https://onnx.ai/onnx/repo-docs/IR.html)
- [ONNX 算子定义](https://onnx.ai/onnx/operators/)
- [onnx.proto3 源文件](https://github.com/onnx/onnx/blob/main/onnx/onnx.proto3)
- [OpenMP 5.x 规范](https://www.openmp.org/specifications/)
- [Vulkan Compute 入门](https://vkguide.dev/)
- [Vulkan Specification](https://registry.khronos.org/vulkan/specs/1.3/html/)
- [MNIST ONNX 模型](https://github.com/onnx/models/tree/main/validated/vision/classification/mnist)
