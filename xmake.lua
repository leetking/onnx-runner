set_project("onnx-runner")
set_version("0.1.0")

set_xmakever("2.8.0")
set_languages("c++20")
set_warnings("all")

add_rules("mode.debug", "mode.release")

-- 依赖
add_requires("protobuf-cpp 3.*", {alias = "protobuf"})
add_requires("spdlog")
add_requires("openmp")
-- main: true 表示使用 gtest 的 main 函数
add_requires("gtest", {configs = {main = true}})

-- 核心 object 库（除 main.cc 外的所有 src 代码 + proto）
-- 使用 object 而非 static，避免链接器丢弃 REGISTER_OP 静态初始化符号
target("onnx-runner-core")
    set_kind("object")
    add_files("src/**.cc|main.cc")
    add_includedirs("src", {public = true})
    add_files("proto/onnx.proto", "proto/serve.proto", {proto_public = true})
    add_rules("protobuf.cpp")
    add_packages("protobuf", "spdlog", "openmp", {public = true})
target_end()

-- 主程序
target("onnx-runner")
    set_kind("binary")
    add_files("src/main.cc")
    add_deps("onnx-runner-core")
target_end()

-- 算子单元测试：每个 test_*.cc 编译为独立的测试可执行程序
target("op-tests")
    set_kind("binary")
    set_default(false)
    add_deps("onnx-runner-core")
    add_includedirs("tests/ops")
    add_packages("gtest")
    for _, testfile in ipairs(os.files("tests/ops/test_*.cc")) do
        add_tests(path.basename(testfile), {
            files = testfile,
            packages = "gtest",
        })
    end
target_end()
