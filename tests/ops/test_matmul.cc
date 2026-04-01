// MatMul 算子测试（参数化：按 Backend 跨后端运行同一组用例）。
#include "test_helpers.h"

#include "vulkan/context.h"

namespace onnx_runner {
namespace test {

// 参数化 fixture：每个测试用例针对指定 Backend 创建算子。
// Vulkan 后端在无可用设备时自动跳过。
class MatMulTest : public ::testing::TestWithParam<Backend>
{
protected:
    void SetUp() override {
        if (GetParam() == Backend::kVulkan && !VulkanContext::Instance().IsValid()) {
            GTEST_SKIP() << "no Vulkan device available";
        }
    }

    std::unique_ptr<Operator> MakeOp() {
        return CreateOp("MatMul", GetParam());
    }
};

TEST_P(MatMulTest, Basic2D) {
    auto a = MakeTensor<float>({2, 3}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
    auto b = MakeTensor<float>({3, 2}, {7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f});
    Tensor out;
    auto node = MakeNode("MatMul");
    ASSERT_TRUE(MakeOp()->Compute({&a, &b}, {&out}, node));
    ExpectShape(out, {2, 2});
    ExpectClose(out, {58.0f, 64.0f, 139.0f, 154.0f});
}

TEST_P(MatMulTest, SquareMatrix) {
    auto a = MakeTensor<float>({2, 2}, {1.0f, 2.0f, 3.0f, 4.0f});
    auto b = MakeTensor<float>({2, 2}, {5.0f, 6.0f, 7.0f, 8.0f});
    Tensor out;
    auto node = MakeNode("MatMul");
    ASSERT_TRUE(MakeOp()->Compute({&a, &b}, {&out}, node));
    ExpectShape(out, {2, 2});
    ExpectClose(out, {19.0f, 22.0f, 43.0f, 50.0f});
}

TEST_P(MatMulTest, ColumnTimesRow) {
    // [3,1] × [1,3] = [3,3]
    auto a = MakeTensor<float>({3, 1}, {1.0f, 2.0f, 3.0f});
    auto b = MakeTensor<float>({1, 3}, {4.0f, 5.0f, 6.0f});
    Tensor out;
    auto node = MakeNode("MatMul");
    ASSERT_TRUE(MakeOp()->Compute({&a, &b}, {&out}, node));
    ExpectShape(out, {3, 3});
    ExpectClose(out, {4.0f, 5.0f, 6.0f, 8.0f, 10.0f, 12.0f, 12.0f, 15.0f, 18.0f});
}

TEST_P(MatMulTest, Identity) {
    auto a = MakeTensor<float>({2, 2}, {3.0f, 7.0f, 2.0f, 5.0f});
    auto eye = MakeTensor<float>({2, 2}, {1.0f, 0.0f, 0.0f, 1.0f});
    Tensor out;
    auto node = MakeNode("MatMul");
    ASSERT_TRUE(MakeOp()->Compute({&a, &eye}, {&out}, node));
    ExpectClose(out, {3.0f, 7.0f, 2.0f, 5.0f});
}

// -- 1D 输入 --

TEST_P(MatMulTest, Vec1DxMat2D) {
    // [3] × [3,2] → [2]
    auto a = MakeTensor<float>({3}, {1.0f, 2.0f, 3.0f});
    auto b = MakeTensor<float>({3, 2}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
    Tensor out;
    auto node = MakeNode("MatMul");
    ASSERT_TRUE(MakeOp()->Compute({&a, &b}, {&out}, node));
    ExpectShape(out, {2});
    ExpectClose(out, {22.0f, 28.0f});
}

TEST_P(MatMulTest, Mat2DxVec1D) {
    // [2,3] × [3] → [2]
    auto a = MakeTensor<float>({2, 3}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
    auto b = MakeTensor<float>({3}, {1.0f, 2.0f, 3.0f});
    Tensor out;
    auto node = MakeNode("MatMul");
    ASSERT_TRUE(MakeOp()->Compute({&a, &b}, {&out}, node));
    ExpectShape(out, {2});
    ExpectClose(out, {14.0f, 32.0f});
}

TEST_P(MatMulTest, Vec1DxVec1D) {
    // [3] × [3] → 标量 (内积)
    auto a = MakeTensor<float>({3}, {1.0f, 2.0f, 3.0f});
    auto b = MakeTensor<float>({3}, {4.0f, 5.0f, 6.0f});
    Tensor out;
    auto node = MakeNode("MatMul");
    ASSERT_TRUE(MakeOp()->Compute({&a, &b}, {&out}, node));
    ExpectShape(out, {1});
    ExpectClose(out, {32.0f});
}

// -- broadcast batch --

TEST_P(MatMulTest, Broadcast3Dx2D) {
    // [2,2,3] × [3,2] → [2,2,2]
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
    ASSERT_TRUE(MakeOp()->Compute({&a, &b}, {&out}, node));
    ExpectShape(out, {2, 2, 2});
    ExpectClose(out, {4.0f, 5.0f, 10.0f, 11.0f, 16.0f, 17.0f, 22.0f, 23.0f});
}

TEST_P(MatMulTest, BroadcastBothBatch) {
    // [1,2,3] × [2,3,2] → [2,2,2]
    auto a = MakeTensor<float>({1, 2, 3}, {
        1.0f, 2.0f, 3.0f,
        4.0f, 5.0f, 6.0f,
    });
    auto b = MakeTensor<float>({2, 3, 2}, {
        1.0f, 0.0f,  0.0f, 1.0f,  1.0f, 0.0f,
        0.0f, 1.0f,  1.0f, 0.0f,  0.0f, 1.0f,
    });
    Tensor out;
    auto node = MakeNode("MatMul");
    ASSERT_TRUE(MakeOp()->Compute({&a, &b}, {&out}, node));
    ExpectShape(out, {2, 2, 2});
    ExpectClose(out, {4.0f, 2.0f, 10.0f, 5.0f, 2.0f, 4.0f, 5.0f, 10.0f});
}

TEST_P(MatMulTest, Broadcast1DxBatch3D) {
    // [4] × [2,4,3] → [2,3]
    auto a = MakeTensor<float>({4}, {1.0f, 0.0f, 1.0f, 0.0f});
    auto b = MakeTensor<float>({2, 4, 3}, {
        1.0f, 2.0f, 3.0f,  4.0f, 5.0f, 6.0f,
        7.0f, 8.0f, 9.0f,  10.0f, 11.0f, 12.0f,
        2.0f, 0.0f, 1.0f,  0.0f, 3.0f, 0.0f,
        1.0f, 0.0f, 2.0f,  0.0f, 0.0f, 3.0f,
    });
    Tensor out;
    auto node = MakeNode("MatMul");
    ASSERT_TRUE(MakeOp()->Compute({&a, &b}, {&out}, node));
    ExpectShape(out, {2, 3});
    ExpectClose(out, {8.0f, 10.0f, 12.0f, 3.0f, 0.0f, 3.0f});
}

// -- 较大矩阵（超出单个 tile 16×16，仅 Vulkan 后端有意义但 CPU 同样验证正确性）--

TEST_P(MatMulTest, LargerMatrix) {
    int64_t const m = 32, k = 24, n = 16;
    std::vector<float> a_data(m * k);
    std::vector<float> b_data(k * n);
    std::vector<float> expected(m * n, 0.0f);

    for (int64_t i = 0; i < m; ++i)
        for (int64_t j = 0; j < k; ++j)
            a_data[i * k + j] = static_cast<float>(i) * 0.1f + static_cast<float>(j) * 0.01f;
    for (int64_t i = 0; i < k; ++i)
        for (int64_t j = 0; j < n; ++j)
            b_data[i * n + j] = static_cast<float>(j) * 0.1f - static_cast<float>(i) * 0.01f;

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
    ASSERT_TRUE(MakeOp()->Compute({&a, &b}, {&out}, node));
    ExpectShape(out, {m, n});

    float const* actual = out.Data<float>();
    for (int64_t i = 0; i < m * n; ++i) {
        EXPECT_NEAR(actual[i], expected[i], 1e-3f) << "mismatch at index " << i;
    }
}

// 实例化：CPU 和 Vulkan 两个后端各跑一遍全部用例
INSTANTIATE_TEST_SUITE_P(
    Cpu, MatMulTest,
    ::testing::Values(Backend::kCpu),
    [](auto const& info) -> std::string { return "cpu"; });

INSTANTIATE_TEST_SUITE_P(
    Vulkan, MatMulTest,
    ::testing::Values(Backend::kVulkan),
    [](auto const& info) -> std::string { return "vulkan"; });

}  // namespace test
}  // namespace onnx_runner
