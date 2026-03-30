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

-- 主程序
target("onnx-runner")
    set_kind("binary")
    add_files("src/**.cc")
    add_includedirs("src")
    add_files("proto/onnx.proto", "proto/serve.proto")  -- 内建的 protobuf.cpp 只识别 .proto 后缀，不识别 .proto3
    add_rules("protobuf.cpp")                   -- 使用 xmake 内建的 protobuf 代码生成规则
    add_packages("protobuf", "spdlog", "openmp")
target_end()
