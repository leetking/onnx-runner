// Cast 算子测试。
#include "test_helpers.h"

namespace onnx_runner {
namespace test {

TEST(Cast, Float32ToInt64) {
    auto x = MakeTensor<float>({3}, {1.5f, 2.7f, -3.1f});
    Tensor out;
    auto node = MakeNode("Cast");
    SetIntAttr(node, "to", static_cast<int64_t>(DataType::kInt64));
    auto op = CreateOp("Cast");
    ASSERT_TRUE(op->Compute({&x}, {&out}, node));
    ExpectShape(out, {3});
    EXPECT_EQ(out.GetDataType(), DataType::kInt64);
    ExpectEqual<int64_t>(out, {1, 2, -3});
}

TEST(Cast, Int64ToFloat32) {
    auto x = MakeTensor<int64_t>({3}, {10, 20, 30});
    Tensor out;
    auto node = MakeNode("Cast");
    SetIntAttr(node, "to", static_cast<int64_t>(DataType::kFloat32));
    auto op = CreateOp("Cast");
    ASSERT_TRUE(op->Compute({&x}, {&out}, node));
    ExpectShape(out, {3});
    EXPECT_EQ(out.GetDataType(), DataType::kFloat32);
    ExpectClose(out, {10.0f, 20.0f, 30.0f});
}

TEST(Cast, Float32ToInt32) {
    auto x = MakeTensor<float>({2}, {3.9f, -1.2f});
    Tensor out;
    auto node = MakeNode("Cast");
    SetIntAttr(node, "to", static_cast<int64_t>(DataType::kInt32));
    auto op = CreateOp("Cast");
    ASSERT_TRUE(op->Compute({&x}, {&out}, node));
    EXPECT_EQ(out.GetDataType(), DataType::kInt32);
    ExpectEqual<int32_t>(out, {3, -1});
}

TEST(Cast, Float32ToDouble) {
    auto x = MakeTensor<float>({2}, {1.5f, 2.5f});
    Tensor out;
    auto node = MakeNode("Cast");
    SetIntAttr(node, "to", static_cast<int64_t>(DataType::kDouble));
    auto op = CreateOp("Cast");
    ASSERT_TRUE(op->Compute({&x}, {&out}, node));
    EXPECT_EQ(out.GetDataType(), DataType::kDouble);
    ExpectCloseDouble(out, {1.5, 2.5});
}

TEST(Cast, Int32ToInt64) {
    auto x = MakeTensor<int32_t>({2}, {100, -200});
    Tensor out;
    auto node = MakeNode("Cast");
    SetIntAttr(node, "to", static_cast<int64_t>(DataType::kInt64));
    auto op = CreateOp("Cast");
    ASSERT_TRUE(op->Compute({&x}, {&out}, node));
    EXPECT_EQ(out.GetDataType(), DataType::kInt64);
    ExpectEqual<int64_t>(out, {100, -200});
}

}  // namespace test
}  // namespace onnx_runner
