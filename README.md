# onnx-runner

从零实现的轻量级 ONNX 推理引擎。不依赖 onnx-runtime、cuDNN、MKL-DNN。模型解析使用 protobuf 编译 `onnx.proto`，42 个算子手写实现，支持 CPU 和 Vulkan Compute 两个后端。

## 支持的模型

| 模型 | 类型 | 说明 |
|------|------|------|
| MNIST-8 | CNN | 手写数字识别 |
| ResNet50-v1-12 | CNN | 图像分类 |
| GPT-2 Small (117M) | Transformer | 文本生成，FP32 / INT8 量化 |
| GPT-2 Medium (345M) | Transformer | 文本生成，FP32 / INT8 量化 |

## 构建

```bash
xmake f -m release
xmake -j$(nproc)
```

依赖通过 xrepo 自动安装：protobuf-cpp、spdlog、fmt、nlohmann_json、openmp、vulkan-headers、vulkan-loader、gtest。

## 使用

```bash
# 查看模型信息
xmake run onnx-runner show models/mnist-8.onnx

# 推理（dummy 零值输入）
xmake run onnx-runner infer models/mnist-8.onnx

# PGM 图片输入
xmake run onnx-runner infer models/mnist-8.onnx -i tests/test_7.pgm

# JSONL 格式输入
xmake run onnx-runner infer models/gpt2/gpt2.onnx -i input.jsonl

# Benchmark
xmake run onnx-runner bench models/mnist-8.onnx -n 10

# Vulkan 后端
xmake run onnx-runner bench models/mnist-8.onnx -b vulkan

# Serve 常驻模式（stdin/stdout length-prefixed protobuf 协议）
xmake run onnx-runner serve models/gpt2/gpt2.onnx
```

JSONL 输入格式（每行一个张量）：

```jsonl
{"name": "input_ids", "dtype": "int64", "shape": [1, 6], "value": [15496, 11, 703, 389, 345, 30]}
```

### GPT-2 文本生成

通过 serve 模式驱动 GPT-2 自回归生成，服务端自动管理 KV-Cache：

```bash
# 文本生成
xmake run gpt2 generate -t "Once upon a time" -l 50

# 交互模式
xmake run gpt2 generate

# GPT-2 Medium INT8
xmake run gpt2 generate -t "Hello" --size medium --quant int8

# Vulkan 后端
xmake run gpt2 generate -t "Hello" -b vulkan

# 数值验证（vs onnx reference）
xmake run gpt2 verify -t "Hello, how are you?"

# Benchmark
xmake run gpt2 bench -t "Hello" -n 5
```

Python 依赖：`pip install numpy tiktoken onnx protobuf`

### CLI 选项

| 选项 | 说明 |
|------|------|
| `-i`, `--input FILE` | 输入文件（.pgm / .jsonl） |
| `-b`, `--backend NAME` | 后端：cpu, vulkan（默认 cpu） |
| `-n`, `--iterations N` | Benchmark 迭代次数（默认 10） |
| `--log FILE` | Serve 模式日志写入文件 |
| `-v N` | 日志级别（0=error, 1=warn, 2=info, 3=debug, 4=trace） |

## 测试

```bash
xmake test op-tests/*        # 算子单元测试
xmake test cli-tests/*       # CLI 单元测试
xmake test script-tests/*    # Python 功能测试
```

## 项目结构

```
proto/
  onnx.proto                    ONNX protobuf 定义
  serve.proto                   serve 模式通信协议
src/
  main.cc                       入口，命令行解析，子命令分派
  cli/
    options.h                   命令行选项结构
    log.{h,cc}                  日志初始化（spdlog）
    input_loader.{h,cc}         输入加载（JSONL / PGM / dummy）
    kv_cache.h                  KV-Cache 检测与自动管理
    run_show.{h,cc}             show 子命令
    run_infer.{h,cc}            infer 子命令
    run_bench.{h,cc}            bench 子命令
    run_serve.{h,cc}            serve 子命令
  onnx/
    model_loader.{h,cc}         从文件加载 ModelProto
    graph.{h,cc}                计算图表示，Kahn 拓扑排序，常量折叠
    proto_formatter.h           protobuf 对象的 fmt::formatter 特化
  tensor/
    tensor.{h,cc}               N 维张量，行优先布局，broadcast
  ops/
    operator.h                  算子基类
    op_registry.{h,cc}          算子注册表（REGISTER_OP 宏，运行时按后端分发）
    cpu/                        CPU 算子（37 个），含量化算子
    vulkan/                     Vulkan 算子
  vulkan/
    context.{h,cc}              Vulkan 实例、设备、队列
    gpu_buffer.{h,cc}           GPU Buffer（staging + device-local）
    compute_pipeline.{h,cc}     Compute Pipeline 封装
    command_helpers.{h,cc}      一次性 command buffer 提交
    shaders/*.comp              GLSL Compute Shader
  runtime/
    session.{h,cc}              推理会话：加载权重 → 常量折叠 → 按拓扑序执行
scripts/
  gpt2_server.py                GPT-2 生成脚本（驱动 serve 模式）
tests/
  ops/test_*.cc                 算子单元测试（13 个文件）
  cli/test_input_loader.cc      CLI 单元测试
  scripts/test_cli.py           Python 功能测试
```

## 执行流水线

```
模型加载 → 构建计算图 → 拓扑排序 → 常量折叠 → 构建 Session（加载权重）
→ 设置输入 → 按拓扑序执行算子 → 读取输出
```

## 参考资料

- [ONNX 模型可视化 - Netron](https://netron.app/)
- [ONNX IR 规范](https://onnx.ai/onnx/repo-docs/IR.html)
- [ONNX 算子定义](https://onnx.ai/onnx/operators/)
- [Vulkan Specification](https://registry.khronos.org/vulkan/specs/1.3/html/)
