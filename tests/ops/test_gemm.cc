// Gemm 算子测试。
#include "test_helpers.h"

#include <cstring>

namespace onnx_runner {
namespace test {

TEST(Gemm, BasicNoTranspose) {
    // Y = 1.0 * A * B + 0
    auto a = MakeTensor<float>({2, 3}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
    auto b = MakeTensor<float>({3, 2}, {1.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f});
    Tensor out;
    auto node = MakeNode("Gemm");
    auto op = CreateOp("Gemm");
    ASSERT_TRUE(op->Compute({&a, &b}, {&out}, node));
    ExpectShape(out, {2, 2});
    // [1*1+2*0+3*1, 1*0+2*1+3*1] = [4, 5]
    // [4*1+5*0+6*1, 4*0+5*1+6*1] = [10, 11]
    ExpectClose(out, {4.0f, 5.0f, 10.0f, 11.0f});
}

TEST(Gemm, TransB) {
    // Y = A * B^T
    auto a = MakeTensor<float>({2, 3}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
    auto b = MakeTensor<float>({2, 3}, {1.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f});
    Tensor out;
    auto node = MakeNode("Gemm");
    SetIntAttr(node, "transB", 1);
    auto op = CreateOp("Gemm");
    ASSERT_TRUE(op->Compute({&a, &b}, {&out}, node));
    ExpectShape(out, {2, 2});
    // A * B^T: B^T is [3,2], B^T = [[1,0],[0,1],[1,1]]
    // row0: [1*1+2*0+3*1, 1*0+2*1+3*1] = [4, 5]
    // row1: [4*1+5*0+6*1, 4*0+5*1+6*1] = [10, 11]
    ExpectClose(out, {4.0f, 5.0f, 10.0f, 11.0f});
}

TEST(Gemm, TransA) {
    // Y = A^T * B, A=[3,2], A^T=[2,3]
    auto a = MakeTensor<float>({3, 2}, {1.0f, 4.0f, 2.0f, 5.0f, 3.0f, 6.0f});
    auto b = MakeTensor<float>({3, 2}, {1.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f});
    Tensor out;
    auto node = MakeNode("Gemm");
    SetIntAttr(node, "transA", 1);
    auto op = CreateOp("Gemm");
    ASSERT_TRUE(op->Compute({&a, &b}, {&out}, node));
    ExpectShape(out, {2, 2});
    // A^T = [[1,2,3],[4,5,6]], same as BasicNoTranspose
    ExpectClose(out, {4.0f, 5.0f, 10.0f, 11.0f});
}

TEST(Gemm, TransATransB) {
    // Y = A^T * B^T, A=[3,2] → A^T=[2,3], B=[2,3] → B^T=[3,2]
    auto a = MakeTensor<float>({3, 2}, {1.0f, 4.0f, 2.0f, 5.0f, 3.0f, 6.0f});
    auto b = MakeTensor<float>({2, 3}, {1.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f});
    Tensor out;
    auto node = MakeNode("Gemm");
    SetIntAttr(node, "transA", 1);
    SetIntAttr(node, "transB", 1);
    auto op = CreateOp("Gemm");
    ASSERT_TRUE(op->Compute({&a, &b}, {&out}, node));
    ExpectShape(out, {2, 2});
    // A^T = [[1,2,3],[4,5,6]], B^T = [[1,0],[0,1],[1,1]]
    // same result as BasicNoTranspose
    ExpectClose(out, {4.0f, 5.0f, 10.0f, 11.0f});
}

TEST(Gemm, AlphaBetaBias) {
    // Y = 2.0 * A * B + 0.5 * C
    auto a = MakeTensor<float>({2, 2}, {1.0f, 2.0f, 3.0f, 4.0f});
    auto b = MakeTensor<float>({2, 2}, {1.0f, 0.0f, 0.0f, 1.0f});
    auto c = MakeTensor<float>({2}, {10.0f, 20.0f});
    Tensor out;
    auto node = MakeNode("Gemm");
    SetFloatAttr(node, "alpha", 2.0f);
    SetFloatAttr(node, "beta", 0.5f);
    auto op = CreateOp("Gemm");
    ASSERT_TRUE(op->Compute({&a, &b, &c}, {&out}, node));
    ExpectShape(out, {2, 2});
    // 2*A*I + 0.5*C: 2*[[1,2],[3,4]] + 0.5*[[10,20],[10,20]]
    // = [[2,4],[6,8]] + [[5,10],[5,10]] = [[7,14],[11,18]]
    ExpectClose(out, {7.0f, 14.0f, 11.0f, 18.0f});
}

TEST(Gemm, BiasMN) {
    // Y = A * B + C, C shape=[M, N]（非 broadcast）
    auto a = MakeTensor<float>({2, 2}, {1.0f, 2.0f, 3.0f, 4.0f});
    auto b = MakeTensor<float>({2, 2}, {1.0f, 0.0f, 0.0f, 1.0f});
    auto c = MakeTensor<float>({2, 2}, {10.0f, 20.0f, 30.0f, 40.0f});
    Tensor out;
    auto node = MakeNode("Gemm");
    auto op = CreateOp("Gemm");
    ASSERT_TRUE(op->Compute({&a, &b, &c}, {&out}, node));
    ExpectShape(out, {2, 2});
    // A*I + C = [[1,2],[3,4]] + [[10,20],[30,40]] = [[11,22],[33,44]]
    ExpectClose(out, {11.0f, 22.0f, 33.0f, 44.0f});
}

TEST(Gemm, NoBias) {
    // Y = A * B, 不传 C
    auto a = MakeTensor<float>({2, 2}, {1.0f, 2.0f, 3.0f, 4.0f});
    auto b = MakeTensor<float>({2, 2}, {5.0f, 6.0f, 7.0f, 8.0f});
    Tensor out;
    auto node = MakeNode("Gemm");
    auto op = CreateOp("Gemm");
    ASSERT_TRUE(op->Compute({&a, &b}, {&out}, node));
    ExpectShape(out, {2, 2});
    // [[1*5+2*7, 1*6+2*8], [3*5+4*7, 3*6+4*8]] = [[19,22],[43,50]]
    ExpectClose(out, {19.0f, 22.0f, 43.0f, 50.0f});
}

TEST(Gemm, AlphaOnly) {
    // Y = 0.5 * A * B（alpha != 1, beta = 0, 无 C）
    auto a = MakeTensor<float>({2, 2}, {2.0f, 4.0f, 6.0f, 8.0f});
    auto b = MakeTensor<float>({2, 2}, {1.0f, 0.0f, 0.0f, 1.0f});
    Tensor out;
    auto node = MakeNode("Gemm");
    SetFloatAttr(node, "alpha", 0.5f);
    auto op = CreateOp("Gemm");
    ASSERT_TRUE(op->Compute({&a, &b}, {&out}, node));
    ExpectShape(out, {2, 2});
    // 0.5 * A * I = [[1,2],[3,4]]
    ExpectClose(out, {1.0f, 2.0f, 3.0f, 4.0f});
}

TEST(Gemm, TransBWithBias) {
    // Y = A * B^T + C, A=[2,3], B=[2,3] → B^T=[3,2], C=[2]
    auto a = MakeTensor<float>({2, 3}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
    auto b = MakeTensor<float>({2, 3}, {1.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f});
    auto c = MakeTensor<float>({2}, {100.0f, 200.0f});
    Tensor out;
    auto node = MakeNode("Gemm");
    SetIntAttr(node, "transB", 1);
    auto op = CreateOp("Gemm");
    ASSERT_TRUE(op->Compute({&a, &b, &c}, {&out}, node));
    ExpectShape(out, {2, 2});
    // A * B^T = [[4,5],[10,11]], + C broadcast = [[104,205],[110,211]]
    ExpectClose(out, {104.0f, 205.0f, 110.0f, 211.0f});
}

// 较大矩阵：超出 tile 边界，验证 tiling 正确性
TEST(Gemm, LargeMatrix) {
    int64_t const m = 200, k = 150, n = 180;
    std::vector<float> a_data(m * k);
    std::vector<float> b_data(k * n);
    std::vector<float> expected(m * n, 0.0f);

    for (int64_t i = 0; i < m * k; ++i)
        a_data[i] = static_cast<float>(i % 7) * 0.1f;
    for (int64_t i = 0; i < k * n; ++i)
        b_data[i] = static_cast<float>(i % 11) * 0.1f;

    for (int64_t i = 0; i < m; ++i)
        for (int64_t j = 0; j < n; ++j)
            for (int64_t p = 0; p < k; ++p)
                expected[i * n + j] += a_data[i * k + p] * b_data[p * n + j];

    Tensor a({m, k}, DataType::kFloat32);
    std::memcpy(a.RawData(), a_data.data(), a_data.size() * sizeof(float));
    Tensor b({k, n}, DataType::kFloat32);
    std::memcpy(b.RawData(), b_data.data(), b_data.size() * sizeof(float));
    Tensor out;

    auto node = MakeNode("Gemm");
    auto op = CreateOp("Gemm");
    ASSERT_TRUE(op->Compute({&a, &b}, {&out}, node));
    ExpectShape(out, {m, n});

    float const* actual = out.Data<float>();
    for (int64_t i = 0; i < m * n; ++i) {
        EXPECT_NEAR(actual[i], expected[i], 1e-2f) << "mismatch at index " << i;
    }
}

// 大矩阵 + transB + alpha/beta + C，综合验证
TEST(Gemm, LargeTransBWithBias) {
    int64_t const m = 128, k = 256, n = 64;
    float const alpha = 0.5f;
    float const beta = 2.0f;

    std::vector<float> a_data(m * k);
    std::vector<float> b_data(n * k);  // transB: B shape=[N,K]
    std::vector<float> c_data(n);      // bias [N]
    std::vector<float> expected(m * n, 0.0f);

    for (int64_t i = 0; i < m * k; ++i)
        a_data[i] = static_cast<float>(i % 13) * 0.01f;
    for (int64_t i = 0; i < n * k; ++i)
        b_data[i] = static_cast<float>(i % 9) * 0.01f;
    for (int64_t i = 0; i < n; ++i)
        c_data[i] = static_cast<float>(i) * 0.1f;

    // Y = alpha * A * B^T + beta * C
    // B^T[p][j] = B[j][p] = b_data[j * k + p]
    for (int64_t i = 0; i < m; ++i)
        for (int64_t j = 0; j < n; ++j) {
            float sum = 0.0f;
            for (int64_t p = 0; p < k; ++p)
                sum += a_data[i * k + p] * b_data[j * k + p];
            expected[i * n + j] = alpha * sum + beta * c_data[j];
        }

    Tensor a({m, k}, DataType::kFloat32);
    std::memcpy(a.RawData(), a_data.data(), a_data.size() * sizeof(float));
    Tensor b({n, k}, DataType::kFloat32);
    std::memcpy(b.RawData(), b_data.data(), b_data.size() * sizeof(float));
    Tensor c({n}, DataType::kFloat32);
    std::memcpy(c.RawData(), c_data.data(), c_data.size() * sizeof(float));
    Tensor out;

    auto node = MakeNode("Gemm");
    SetIntAttr(node, "transB", 1);
    SetFloatAttr(node, "alpha", alpha);
    SetFloatAttr(node, "beta", beta);
    auto op = CreateOp("Gemm");
    ASSERT_TRUE(op->Compute({&a, &b, &c}, {&out}, node));
    ExpectShape(out, {m, n});

    float const* actual = out.Data<float>();
    for (int64_t i = 0; i < m * n; ++i) {
        EXPECT_NEAR(actual[i], expected[i], 1e-2f) << "mismatch at index " << i;
    }
}

}  // namespace test
}  // namespace onnx_runner
