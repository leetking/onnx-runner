// Vulkan MatMul 算子测试。
// 测试用例与 CPU MatMul 对应，验证 GPU 计算结果一致。
// 无可用 Vulkan 设备时自动跳过。
#include "test_helpers.h"

#include "vulkan/context.h"

namespace onnx_runner {
namespace test {

class VulkanMatMulTest : public ::testing::Test
{
protected:
    void SetUp() override {
        if (!VulkanContext::Instance().IsValid()) {
            GTEST_SKIP() << "no Vulkan device available";
        }
    }

    // 创建 Vulkan MatMul 算子（fallback 到 cpu 由 OpRegistry 处理，这里显式指定 vulkan）
    std::unique_ptr<Operator> CreateVulkanMatMul() {
        return CreateOp("MatMul", Backend::kVulkan);
    }
};

TEST_F(VulkanMatMulTest, Basic2D) {
    auto a = MakeTensor<float>({2, 3}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
    auto b = MakeTensor<float>({3, 2}, {7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f});
    Tensor out;
    auto node = MakeNode("MatMul");
    auto op = CreateVulkanMatMul();
    ASSERT_TRUE(op->Compute({&a, &b}, {&out}, node));
    ExpectShape(out, {2, 2});
    ExpectClose(out, {58.0f, 64.0f, 139.0f, 154.0f});
}

TEST_F(VulkanMatMulTest, SquareMatrix) {
    auto a = MakeTensor<float>({2, 2}, {1.0f, 2.0f, 3.0f, 4.0f});
    auto b = MakeTensor<float>({2, 2}, {5.0f, 6.0f, 7.0f, 8.0f});
    Tensor out;
    auto node = MakeNode("MatMul");
    auto op = CreateVulkanMatMul();
    ASSERT_TRUE(op->Compute({&a, &b}, {&out}, node));
    ExpectShape(out, {2, 2});
    ExpectClose(out, {19.0f, 22.0f, 43.0f, 50.0f});
}

TEST_F(VulkanMatMulTest, ColumnTimesRow) {
    auto a = MakeTensor<float>({3, 1}, {1.0f, 2.0f, 3.0f});
    auto b = MakeTensor<float>({1, 3}, {4.0f, 5.0f, 6.0f});
    Tensor out;
    auto node = MakeNode("MatMul");
    auto op = CreateVulkanMatMul();
    ASSERT_TRUE(op->Compute({&a, &b}, {&out}, node));
    ExpectShape(out, {3, 3});
    ExpectClose(out, {4.0f, 5.0f, 6.0f, 8.0f, 10.0f, 12.0f, 12.0f, 15.0f, 18.0f});
}

TEST_F(VulkanMatMulTest, Identity) {
    auto a = MakeTensor<float>({2, 2}, {3.0f, 7.0f, 2.0f, 5.0f});
    auto eye = MakeTensor<float>({2, 2}, {1.0f, 0.0f, 0.0f, 1.0f});
    Tensor out;
    auto node = MakeNode("MatMul");
    auto op = CreateVulkanMatMul();
    ASSERT_TRUE(op->Compute({&a, &eye}, {&out}, node));
    ExpectClose(out, {3.0f, 7.0f, 2.0f, 5.0f});
}

// -- 1D 输入 --

TEST_F(VulkanMatMulTest, Vec1DxMat2D) {
    auto a = MakeTensor<float>({3}, {1.0f, 2.0f, 3.0f});
    auto b = MakeTensor<float>({3, 2}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
    Tensor out;
    auto node = MakeNode("MatMul");
    auto op = CreateVulkanMatMul();
    ASSERT_TRUE(op->Compute({&a, &b}, {&out}, node));
    ExpectShape(out, {2});
    ExpectClose(out, {22.0f, 28.0f});
}

TEST_F(VulkanMatMulTest, Mat2DxVec1D) {
    auto a = MakeTensor<float>({2, 3}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
    auto b = MakeTensor<float>({3}, {1.0f, 2.0f, 3.0f});
    Tensor out;
    auto node = MakeNode("MatMul");
    auto op = CreateVulkanMatMul();
    ASSERT_TRUE(op->Compute({&a, &b}, {&out}, node));
    ExpectShape(out, {2});
    ExpectClose(out, {14.0f, 32.0f});
}

TEST_F(VulkanMatMulTest, Vec1DxVec1D) {
    auto a = MakeTensor<float>({3}, {1.0f, 2.0f, 3.0f});
    auto b = MakeTensor<float>({3}, {4.0f, 5.0f, 6.0f});
    Tensor out;
    auto node = MakeNode("MatMul");
    auto op = CreateVulkanMatMul();
    ASSERT_TRUE(op->Compute({&a, &b}, {&out}, node));
    ExpectShape(out, {1});
    ExpectClose(out, {32.0f});
}

// -- broadcast batch --

TEST_F(VulkanMatMulTest, Broadcast3Dx2D) {
    auto a = MakeTensor<float>({2, 2, 3}, {
        1.0f, 2.0f, 3.0f,  4.0f,  5.0f,  6.0f,
        7.0f, 8.0f, 9.0f,  10.0f, 11.0f, 12.0f,
    });
    auto b = MakeTensor<float>({3, 2}, {
        1.0f, 0.0f,
        0.0f, 1.0f,
        1.0f, 1.0f,
    });
    Tensor out;
    auto node = MakeNode("MatMul");
    auto op = CreateVulkanMatMul();
    ASSERT_TRUE(op->Compute({&a, &b}, {&out}, node));
    ExpectShape(out, {2, 2, 2});
    ExpectClose(out, {4.0f, 5.0f, 10.0f, 11.0f, 16.0f, 17.0f, 22.0f, 23.0f});
}

// -- 较大矩阵（超出单个 tile 16×16）--

TEST_F(VulkanMatMulTest, LargerMatrix) {
    // 32×24 × 24×16，覆盖多 tile 场景
    int64_t const m = 32, k = 24, n = 16;
    std::vector<float> a_data(m * k);
    std::vector<float> b_data(k * n);
    std::vector<float> expected(m * n, 0.0f);

    // 填充数据：a[i][j] = i * 0.1 + j * 0.01, b[i][j] = j * 0.1 - i * 0.01
    for (int64_t i = 0; i < m; ++i)
        for (int64_t j = 0; j < k; ++j)
            a_data[i * k + j] = static_cast<float>(i) * 0.1f + static_cast<float>(j) * 0.01f;
    for (int64_t i = 0; i < k; ++i)
        for (int64_t j = 0; j < n; ++j)
            b_data[i * n + j] = static_cast<float>(j) * 0.1f - static_cast<float>(i) * 0.01f;

    // CPU 参考结果
    for (int64_t i = 0; i < m; ++i)
        for (int64_t j = 0; j < n; ++j)
            for (int64_t p = 0; p < k; ++p)
                expected[i * n + j] += a_data[i * k + p] * b_data[p * n + j];

    Tensor a({m, k}, DataType::kFloat32);
    std::memcpy(a.RawData(), a_data.data(), a_data.size() * sizeof(float));
    Tensor b({k, n}, DataType::kFloat32);
    std::memcpy(b.RawData(), b_data.data(), b_data.size() * sizeof(float));
    Tensor out;

    auto node = MakeNode("MatMul");
    auto op = CreateVulkanMatMul();
    ASSERT_TRUE(op->Compute({&a, &b}, {&out}, node));
    ExpectShape(out, {m, n});

    float const* actual = out.Data<float>();
    for (int64_t i = 0; i < m * n; ++i) {
        EXPECT_NEAR(actual[i], expected[i], 1e-3f) << "mismatch at index " << i;
    }
}

}  // namespace test
}  // namespace onnx_runner
