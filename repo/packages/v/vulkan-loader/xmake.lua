-- 本地 vulkan-loader 包覆盖：基于 xrepo 官方定义，增加 WSI 配置开关。
-- 与官方定义的差异：wayland/xcb/xlib 从无条件依赖改为可配置，默认关闭。
package("vulkan-loader")
    set_homepage("https://github.com/KhronosGroup/Vulkan-Loader")
    set_description("This project provides the Khronos official Vulkan ICD desktop loader for Windows, Linux, and MacOS.")
    set_license("Apache-2.0")

    add_urls("https://github.com/KhronosGroup/Vulkan-Loader/archive/$(version).tar.gz", {version = function (version)
        local prefix = "sdk-"
        if version:gt("1.3.261+1") then
            prefix = "vulkan-sdk-"
        end
        return prefix .. version:gsub("%+", ".")
    end})

    add_versions("1.4.335+0", "e1d7f598d42fa87b38fd7e984968c660e406168db64df8e8e23c5be3a66e9bd8")

    add_configs("shared", {description = "Build shared library.", default = true, type = "boolean", readonly = true})
    add_configs("wayland", {description = "Enable Wayland WSI support.", default = false, type = "boolean"})
    add_configs("xcb", {description = "Enable XCB WSI support.", default = false, type = "boolean"})
    add_configs("xlib", {description = "Enable Xlib WSI support.", default = false, type = "boolean"})

    if is_plat("mingw") and is_subhost("msys") then
        add_extsources("pacman::vulkan-loader")
    elseif is_plat("linux") then
        add_extsources("apt::libvulkan-dev", "pacman::vulkan-icd-loader")
    elseif is_plat("macosx") then
        add_extsources("brew::vulkan-loader")
    end

    -- xmake doesn't pass environment variables to make (such as LD_LIBRARY_PATH) but passes them to Ninja
    if is_plat("linux") then
        set_policy("package.cmake_generator.ninja", true)
    end

    on_load("windows", "linux", "macosx", function (package)
        local sdkver = package:version():split("%+")[1]
        package:add("deps", "vulkan-headers " .. sdkver)
        if not package.is_built or package:is_built() then
            package:add("deps", "cmake", "ninja")
            if package:is_plat("linux") then
                package:add("deps", "ninja")
            end
        end
        if package:is_plat("macosx") then
            package:add("links", "vulkan")
        end
        if package:is_plat("linux") then
            if package:config("wayland") then
                package:add("deps", "wayland", "libxkbcommon")
            end
            if package:config("xcb") then
                package:add("deps", "libxcb")
            end
            if package:config("xlib") then
                package:add("deps", "libxrandr", "libxrender")
            end
        end
    end)

    on_fetch("macosx", function (package, opt)
        if opt.system then
            import("lib.detect.find_path")
            local libdir = find_path("libvulkan.dylib", "~/VulkanSDK/*/macOS/lib")
            local includedir = find_path("vulkan/vulkan.h", "~/VulkanSDK/*/macOS/include")
            if libdir and includedir then
                return {linkdirs = libdir, links = "vulkan", includedirs = includedir}
            end
        end
    end)

    on_install("windows|x86", "windows|x64", "linux", "macosx", function (package)
        import("package.tools.cmake")
        local envs = cmake.buildenvs(package)
        local opt = {envs = envs}
        if package:is_plat("linux") then
            -- 收集启用的 WSI 依赖
            local packagedeps = {}
            local linkdirs = {}
            if package:config("wayland") then
                table.insert(packagedeps, "wayland")
                table.insert(packagedeps, "libxkbcommon")
            end
            if package:config("xcb") then
                table.insert(packagedeps, "libxcb")
            end
            if package:config("xlib") then
                table.insert(packagedeps, "libxrandr")
                table.insert(packagedeps, "libxrender")
            end
            if #packagedeps > 0 then
                opt.packagedeps = packagedeps
                for _, lib in ipairs(packagedeps) do
                    local fetchinfo = package:dep(lib):fetch()
                    if fetchinfo then
                        for _, dir in ipairs(fetchinfo.linkdirs or {}) do
                            table.insert(linkdirs, dir)
                        end
                    end
                end
                envs.LD_LIBRARY_PATH = (envs.LD_LIBRARY_PATH or "") .. path.envsep() .. path.joinenv(table.unique(linkdirs))
            end
            if package:version():lt("1.3.211") then
                opt.cxflags = "-D_GNU_SOURCE"
            end
        end
        local configs = {"-DBUILD_TESTS=OFF"}
        if package:is_plat("linux") then
            table.insert(configs, "-DBUILD_WSI_WAYLAND_SUPPORT=" .. (package:config("wayland") and "ON" or "OFF"))
            table.insert(configs, "-DBUILD_WSI_XCB_SUPPORT=" .. (package:config("xcb") and "ON" or "OFF"))
            table.insert(configs, "-DBUILD_WSI_XLIB_SUPPORT=" .. (package:config("xlib") and "ON" or "OFF"))
        end
        -- macOS: 将 Homebrew 的 etc 加入 ICD 搜索路径，使 loader 能发现 MoltenVK
        if package:is_plat("macosx") then
            local brew_prefix = try { function() return os.iorunv("brew", {"--prefix"}):trim() end }
            if brew_prefix then
                table.insert(configs, "-DFALLBACK_CONFIG_DIRS=" .. path.join(brew_prefix, "etc") .. ":/etc/xdg")
            end
        end
        local vulkan_headers = package:dep("vulkan-headers")
        table.insert(configs, "-DVULKAN_HEADERS_INSTALL_DIR=" .. vulkan_headers:installdir())
        cmake.install(package, configs, opt)
    end)

    on_test(function (package)
        assert(package:has_cfuncs("vkGetDeviceProcAddr", {includes = "vulkan/vulkan_core.h"}))
    end)
