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
proto/onnx.proto            — ONNX protobuf 定义，构建时自动生成 C++ 绑定
src/
  main.cc                   — 入口，命令行解析，PGM 图片加载
  onnx/                     — 模型加载，protobuf 类型隔离在此层
    model_loader.{h,cc}     —   从文件加载 ModelProto
    graph.{h,cc}            —   计算图内部表示，拓扑排序
    proto_formatter.h       —   protobuf 对象的 fmt::formatter 特化
  tensor/
    tensor.{h,cc}           —   N 维张量，行优先布局，broadcast，FromProto
  ops/
    operator.h              —   算子抽象基类
    op_registry.{h,cc}      —   算子注册表（单例 + REGISTER_OP 宏）
    cpu/                    —   CPU 算子实现
      arith.{h,cc}          —     Add, Sub, Mul, Div（broadcast 二元运算）
      cast.{h,cc}           —     Cast（数据类型转换）
      conv.{h,cc}           —     Conv 2D（支持 auto_pad, group, dilations）
      relu.{h,cc}           —     Relu
      maxpool.{h,cc}        —     MaxPool 2D
      matmul.{h,cc}         —     MatMul（2D 矩阵乘）
      reshape.{h,cc}        —     Reshape（支持 0 和 -1 维度）
      softmax.{h,cc}        —     Softmax
    omp/                    - （规划）omp 后端
    vulkan/                 - （规划）vulkan 后端
  runtime/
    session.{h,cc}          —   推理会话：加载权重→按拓扑序执行→输出
tests/
  test_7.pgm                — 手写数字 7 的 PGM 测试图片
```

## 执行流水线

模型加载 → 构建计算图 → 拓扑排序 → 构建 Session（加载权重） → 设置输入 → 按拓扑序执行算子 → 读取输出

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
- **ranges 库**：优先使用 `std::ranges::` / `std::views::` 算法替代传统 STL 算法，如 `std::ranges::all_of`、`std::ranges::sort`、`std::erase_if` 等，保持代码简洁
- 不要添加 `Copyright` 相关注释
- **commit 格式**：消息体用 `- ` 逐条列出变更，不添加 Co-Authored-By 信息
- **字符串拼接**：使用 `s.append("...")` 而非 `s += "..."`
- **格式化**：优先使用 `fmt::format` / `fmt::format_to`，不用 `std::to_string` + 拼接
- **`fmt::join`**：列表格式化使用 `fmt::join(container, ", ")`，需 `#include "spdlog/fmt/ranges.h"`
- **spdlog + fmt**：spdlog 配置了 `fmt_external=true`，使用外部 fmt 库（非 bundled），`fmt::join` 等完整功能可用

## OpenMP 使用指引
参考文件 `notes/omp.md`

## 添加新算子步骤

以添加 `Sigmoid` 为例：

### 1. 创建头文件 `src/ops/cpu/sigmoid.h`

```cpp
// CPU Sigmoid 算子。
#pragma once

#include "ops/operator.h"

namespace onnx_runner {

class Sigmoid : public Operator
{
public:
    std::string_view OpType() const override { return "Sigmoid"; }
    bool Compute(std::vector<Tensor const*> const& inputs,
                 std::vector<Tensor*> const& outputs,
                 Node const& node) override;
};

}  // namespace onnx_runner
```

- 继承 `Operator`，实现 `OpType()`（返回 ONNX 规范中的算子名，大小写敏感）和 `Compute()`

### 2. 创建实现文件 `src/ops/cpu/sigmoid.cc`

```cpp
// CPU Sigmoid 算子实现。
#include "ops/cpu/sigmoid.h"

#include <cmath>

#include "spdlog/spdlog.h"

#include "onnx/graph.h"
#include "ops/op_registry.h"
#include "tensor/tensor.h"

namespace onnx_runner {

bool Sigmoid::Compute(std::vector<Tensor const*> const& inputs,
                      std::vector<Tensor*> const& outputs,
                      Node const& /*node*/)
{
    if (inputs.size() != 1 || outputs.size() != 1) {
        spdlog::error("Sigmoid: expected 1 input and 1 output");
        return false;
    }

    auto const* x = inputs[0];
    Tensor result(x->GetShape(), DataType::kFloat32);
    float const* in = x->Data<float>();
    float* out = result.Data<float>();
    int64_t const n = x->NumElements();

    for (int64_t i = 0; i < n; ++i) {
        out[i] = 1.0f / (1.0f + std::exp(-in[i]));
    }

    *outputs[0] = std::move(result);
    return true;
}

}  // namespace onnx_runner

REGISTER_OP(onnx_runner::Sigmoid);
```

### 关键要点

- **include 顺序**：对应头文件 → C/C++ 标准库 → 第三方库 → 项目头文件
- **必须 include**：`ops/op_registry.h`（REGISTER_OP 宏）、`tensor/tensor.h`、`onnx/graph.h`（Node 定义）
- **实现模式**：校验输入输出数量 → 校验数据类型 → 提取 node 属性（如有）→ 计算 → `*outputs[0] = std::move(result)`
- **注册**：文件末尾、命名空间外放置 `REGISTER_OP(onnx_runner::YourOp);`，静态初始化时自动注册
- **构建**：无需修改 `xmake.lua`，`src/**.cc` glob 自动发现新文件，直接 `xmake -j$(nproc)` 即可
