# onnx-runner

从零实现的轻量级 ONNX 模型推理引擎。不依赖 onnx-runtime、onnx 官方 C++ 库、cuDNN、MKL-DNN。模型解析使用 protobuf 编译 `onnx.proto`，算子手写实现。

## 构建

```bash
xmake f -m debug    # 或 -m release
xmake -j$(nproc)
```

依赖通过 xrepo 自动安装：protobuf-cpp、spdlog、nlohmann_json、openmp、vulkan-headers、vulkan-loader、gtest。

## 使用

### 查看模型信息

```bash
xmake run onnx-runner --model models/gpt2/gpt2-lm-head-10.onnx --info
```

输出模型元数据、输入/输出 shape、算子类型列表、节点信息。

### 推理

```bash
# dummy 零值输入
xmake run onnx-runner --model models/mnist-8.onnx

# JSONL 格式输入
xmake run onnx-runner --model models/gpt2/gpt2-lm-head-10.onnx --input input.jsonl

# PGM 图片输入
xmake run onnx-runner --model models/mnist-8.onnx --input tests/test_7.pgm

# 指定后端
xmake run onnx-runner --model models/mnist-8.onnx --backend cpu
```

JSONL 输入格式（每行一个张量）：

```jsonl
{"name": "input1", "dtype": "int64", "shape": [1, 1, 6], "value": [15496, 11, 703, 389, 345, 30]}
```

### Benchmark

```bash
xmake run onnx-runner --model models/mnist-8.onnx --bench 10
```

输出每轮耗时及 mean/median/min/max/p95 统计。

### Serve 模式

常驻进程，通过 stdin/stdout length-prefixed protobuf 协议接收推理请求：

```bash
xmake run onnx-runner --model models/gpt2/gpt2-lm-head-10.onnx --serve
xmake run onnx-runner --model models/gpt2/gpt2-lm-head-10.onnx --serve --log /tmp/serve.log
```

### LLM 文本生成（Python 脚本）

通过 serve 模式驱动 GPT2 进行自回归文本生成：

```bash
# 文本生成
xmake run gpt2 generate -t "Once upon a time" -l 50

# 交互模式
xmake run gpt2 generate

# 数值对比验证（onnx-runner vs onnx reference）
xmake run gpt2 verify -t "Hello, how are you?"

# 性能对比
xmake run gpt2 bench -t "Hello" -n 5

# 显示 onnx-runner 日志
xmake run gpt2 generate -t "Hello" -v

# 日志写入文件
xmake run gpt2 generate -t "Hello" --log /tmp/serve.log

# Top-k 采样（默认策略，k=10）
xmake run gpt2 generate -t "The meaning of life is" -k 20 --temperature 0.8

# Greedy 解码
xmake run gpt2 generate -t "Hello" -s greedy
```

Python 依赖：`pip install numpy tiktoken onnx protobuf`

### 公共选项

| 选项 | 说明 |
|------|------|
| `--model`, `-m` | ONNX 模型路径（必需） |
| `--input`, `-i` | 输入文件（.jsonl / .pgm） |
| `--backend` | 后端：cpu / omp / vulkan |
| `--verbose`, `-v` | 日志级别（-v=debug, -vv=trace） |
| `--info` | 打印模型信息 |
| `--serve` | 进入 serve 常驻模式 |
| `--bench N` | 运行 N 轮 benchmark |
| `--log <file>` | serve 模式日志写入文件 |

## 测试

```bash
# 算子单元测试
xmake test op-tests/*

# CLI 单元测试（JSONL 解析、DataType 转换等）
xmake test cli-tests/*

# Python CLI 功能性测试
xmake test script-tests/*

# 运行单个测试
xmake test op-tests/test_matmul
```

## 项目结构

```
proto/
  onnx.proto                    ONNX protobuf 定义
  serve.proto                   serve 模式通信协议
src/
  main.cc                       入口，命令行解析，模式分派
  cli/
    options.h                   命令行选项结构
    log.{h,cc}                  统一日志初始化（spdlog）
    input_loader.{h,cc}         输入加载（JSONL / PGM / dummy）
    run_info.{h,cc}             --info 模式
    run_infer.{h,cc}            普通推理模式
    run_bench.{h,cc}            benchmark 模式
    run_serve.{h,cc}            serve 常驻模式
  onnx/
    model_loader.{h,cc}         从文件加载 ModelProto
    graph.{h,cc}                计算图内部表示，拓扑排序
    proto_formatter.h           protobuf 对象的 fmt::formatter 特化
  tensor/
    tensor.{h,cc}               N 维张量，行优先布局，broadcast，FromProto
  ops/
    operator.h                  算子抽象基类
    op_registry.{h,cc}          算子注册表（单例 + REGISTER_OP 宏）
    cpu/                        CPU 算子实现（30+ 算子）
    vulkan/                     Vulkan Compute 后端
  vulkan/
    context.{h,cc}              Vulkan 实例、设备、队列
    gpu_buffer.{h,cc}           GPU Buffer 管理
    compute_pipeline.{h,cc}     Compute Pipeline 封装
    shaders/                    GLSL Compute Shader
  runtime/
    session.{h,cc}              推理会话：加载权重 → 按拓扑序执行 → 输出
scripts/
  gpt2_server.py                GPT-2 文本生成脚本（通过 serve 模式）
  serve.proto                   Python 端 protobuf 定义
  serve_pb2.py                  生成的 Python protobuf 绑定
tests/
  ops/test_*.cc                 算子单元测试（12 个文件）
  cli/test_input_loader.cc      CLI 单元测试
  scripts/test_cli.py           Python CLI 功能性测试
```

## 执行流水线

模型加载 → 构建计算图 → 拓扑排序 → 构建 Session（加载权重） → 设置输入 → 按拓扑序执行算子 → 读取输出

## 参考资料

- [ONNX 模型可视化 - Netron](https://netron.app/)
- [ONNX IR 规范](https://onnx.ai/onnx/repo-docs/IR.html)
- [ONNX 算子定义](https://onnx.ai/onnx/operators/)
- [onnx.proto3 源文件](https://github.com/onnx/onnx/blob/main/onnx/onnx.proto3)
- [OpenMP 规范](https://www.openmp.org/specifications/)
- [Vulkan Specification](https://registry.khronos.org/vulkan/specs/1.3/html/)
