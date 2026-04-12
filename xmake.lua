set_project("onnx-runner")
set_version("0.1.0")

set_xmakever("2.8.0")
set_languages("c++20")
set_warnings("all")

add_rules("mode.debug", "mode.release")

-- 禁止跨 target 并行编译，确保 proto 头文件在所有依赖者编译前已生成
--set_policy("build.across_targets_in_parallel", false)
set_policy("build.fence", false)

-- 依赖
add_requires("protobuf-cpp 3.*", {alias = "protobuf"})
add_requires("spdlog", {configs = {fmt_external = true}})
add_requires("openmp")
add_requires("nlohmann_json")
-- main: true 表示使用 gtest 的 main 函数
add_requires("gtest", {configs = {main = true}})
-- Vulkan（本地包覆盖，WSI 默认关闭，仅保留 compute；需要 WSI 时开启对应配置）
add_repositories("local-repo repo")
add_requires("vulkan-headers")
add_requires("vulkan-loader", {configs = {wayland = false, xcb = false, xlib = false}})
-- Vulkan 工具库，用于提供 string_xxx 等工具函数，在 vulkan-hpp 时可以不用了
--add_requires("vulkan-utility-libraries")
-- vulkan-hpp 不需要单独安装，vulkan-headers 已包含 vulkan.hpp
-- TODO: 预期是可以的，但是 git cloen 失败了，后续看看
--add_requires("glslang", {configs = {binaryonly = true}})

-- 核心 object 库（除 main.cc 外的所有 src 代码 + proto）
-- 使用 object 而非 static，避免链接器丢弃 REGISTER_OP 静态初始化符号
target("onnx-runner-core")
    set_kind("object")
    add_files("src/**.cc|main.cc")
    add_includedirs("src", {public = true})
    add_files("proto/onnx.proto", "proto/serve.proto", {proto_public = true})
    add_rules("protobuf.cpp")
    add_packages("protobuf", "spdlog", "openmp", "nlohmann_json", {public = true})
    -- Vulkan
    add_packages("vulkan-headers", "vulkan-loader", {public = true})
    add_defines("VULKAN_HPP_NO_EXCEPTIONS")
    -- enhanced-mode 返回值模式下，resultCheck 默认调 assert，禁用以改为手动检查返回值
    add_defines("VULKAN_HPP_ASSERT_ON_RESULT(x)=")
    -- Shader 编译：GLSL → SPIR-V → C++ header（内置规则，需系统安装 glslangValidator）
    add_rules("utils.glsl2spv", {bin2c = true})
    add_files("src/vulkan/shaders/*.comp")

    -- -- release 模式下，开启最高优化等级
    -- if is_mode("release") then
    --     set_optimize("fastest")
    -- end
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

-- CLI 单元测试
target("cli-tests")
    set_kind("binary")
    set_default(false)
    add_deps("onnx-runner-core")
    add_packages("gtest")
    for _, testfile in ipairs(os.files("tests/cli/test_*.cc")) do
        add_tests(path.basename(testfile), {
            files = testfile,
            packages = "gtest",
        })
    end
target_end()

-- GPT2 脚本快捷入口：xmake run gpt2 generate -t "Hello"
target("gpt2")
    set_kind("phony")
    set_default(false)
    add_deps("onnx-runner")
    on_run(function (target)
        import("core.base.option")
        local runner_target = target:dep("onnx-runner")
        local envs = os.getenvs()
        local pkgenvs = runner_target:pkgenvs()
        if pkgenvs then
            for k, v in pairs(pkgenvs) do
                local existing = envs[k] or ""
                envs[k] = existing ~= "" and (v .. ":" .. existing) or v
            end
        end
        envs["ONNX_RUNNER_BIN"] = runner_target:targetfile()
        local args = table.wrap(option.get("arguments"))
        os.execv("python3", table.join({"scripts/gpt2_server.py"}, args), {envs = envs})
    end)
target_end()

-- Python CLI 功能性测试
target("script-tests")
    set_kind("phony")
    set_default(false)
    add_deps("onnx-runner")
    add_tests("test_cli", {run_timeout = 300000})
    on_test(function (target, opt)
        local runner_target = target:dep("onnx-runner")
        local envs = os.getenvs()
        local pkgenvs = runner_target:pkgenvs()
        if pkgenvs then
            for k, v in pairs(pkgenvs) do
                local existing = envs[k] or ""
                envs[k] = existing ~= "" and (v .. ":" .. existing) or v
            end
        end
        envs["ONNX_RUNNER_BIN"] = runner_target:targetfile()
        envs["ONNX_RUNNER_MODEL"] = path.join(os.projectdir(), "models/gpt2/gpt2-lm-head-10.onnx")
        os.execv("python3", {"tests/scripts/test_cli.py"}, {envs = envs})
        return true
    end)
target_end()
