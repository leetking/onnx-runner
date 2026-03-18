# onnx-runner

从零实现的轻量级 ONNX 推理引擎。不依赖 onnx-runtime、onnx 官方 C++ 库、cuDNN、MKL-DNN。模型解析使用 protobuf 编译 `onnx.proto`，算子手写实现。

## 构建

```bash
xmake f -m debug    # 或 -m release
xmake -j$(nproc)
xmake run onnx-runner --model models/mnist-8.onnx
```

依赖通过 xrepo 管理：`protobuf-cpp 3.*`、`fmt`、`openmp`。

## 目录结构

```
proto/onnx.proto        — ONNX protobuf 定义，构建时自动生成 C++ 绑定
src/
  main.cc               — 入口，命令行解析
  onnx/                 — 模型加载，protobuf 类型隔离在此层
  tensor/               — (规划) N 维张量，行优先布局，broadcast
  ops/                  — (规划) 算子实现，统一 Operator::Compute 接口
    cpu/                —   CPU 内核，OpenMP 并行
    vulkan/             —   Vulkan Compute 后端
  runtime/              — (规划) Session 编排：加载→分配→执行→输出
```

## 执行流水线（规划）

模型加载 → 构建计算图 → 拓扑排序 → 算子分发 → 执行

## 设计决策

- 算子接口与后端无关：CPU / Vulkan 共享 `Operator::Compute(inputs, outputs)` 签名
- 后端通过 `--backend cpu|omp|vulkan` 运行时选择
- protobuf 类型隔离在 `src/onnx/` 层，其余模块使用内部数据结构

## 代码风格

- **C++20**，构建系统 xmake
- **east const**：`std::string const&`、`int const*`
- 4 空格缩进，120 字符行宽
- 头文件 `#pragma once`
- 命名：类型 `CamelCase`，函数 `CamelCase`，变量 `snake_case`，常量 `kCamelCase`，命名空间 `lower_case`，私有成员 `member_`
- 默认参数无空格：`void Foo(int x, int y=0)`
- 优先 `std::string_view` 而非 `std::string const&`
- 第三方库头文件用 `""` 引入，不用 `<>`
- 大括号风格：
  - 函数定义、class、struct 的 `{` **换行**
  - class 内的方法、if、while、for 的 `{` **不换行**

## 踩坑记录

- **GCC 版本**：系统默认 GCC 不支持 C++20，需 `scl enable devtoolset-11` 环境，此时就可以使用 C++20
- **proto 文件重命名**：`proto/onnx.proto` 源自 onnx 仓库的 `onnx/onnx.proto3`（非 ML 版本），xmake `protobuf.cpp` 规则不识别 `.proto3` 后缀
- **OpenMP 大括号**：`#pragma omp parallel` 后 `{` 必须换行，pragma 会吞掉同行内容
- **LITE_RUNTIME**：`onnx.proto` 指定了 `option optimize_for = LITE_RUNTIME`，生成的类继承 `MessageLite` 而非 `Message`，`ShortDebugString()` 只输出内存地址。需要格式化 proto 对象时必须逐类型显式特化 `fmt::formatter`，不能依赖通用 `ShortDebugString()`

## 编码惯例

- **proto3 字段访问**：直接访问内容判断有效性，不用 `has_xxx()`；仅在零值有歧义时例外（如 `has_dim_value()` 区分固定维度与符号维度）
- **map 查找**：使用 C++20 `contains()` 判断 key 是否存在，不用 `find() == end()`
- **循环风格**：优先 range-for，仅在需要索引等特殊场景才用传统 for
- 不要添加 `Copyright` 相关注释
- **commit 格式**：消息体用 `- ` 逐条列出变更，不添加 Co-Authored-By 信息
