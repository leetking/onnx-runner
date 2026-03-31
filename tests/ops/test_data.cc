// 数据操作算子测试：Gather, Slice, Split, Concat, Where, NonZero。
#include "test_helpers.h"

namespace onnx_runner {
namespace test {

// --- Gather ---

TEST(Gather, Axis0) {
    auto x = MakeTensor<float>({3, 2}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
    auto indices = MakeTensor<int64_t>({2}, {0, 2});
    Tensor out;
    auto node = MakeNode("Gather");
    SetIntAttr(node, "axis", 0);
    auto op = CreateOp("Gather");
    ASSERT_TRUE(op->Compute({&x, &indices}, {&out}, node));
    ExpectShape(out, {2, 2});
    ExpectClose(out, {1.0f, 2.0f, 5.0f, 6.0f});
}

TEST(Gather, Axis1) {
    auto x = MakeTensor<float>({2, 3}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
    auto indices = MakeTensor<int64_t>({2}, {0, 2});
    Tensor out;
    auto node = MakeNode("Gather");
    SetIntAttr(node, "axis", 1);
    auto op = CreateOp("Gather");
    ASSERT_TRUE(op->Compute({&x, &indices}, {&out}, node));
    ExpectShape(out, {2, 2});
    ExpectClose(out, {1.0f, 3.0f, 4.0f, 6.0f});
}

TEST(Gather, ScalarIndex) {
    auto x = MakeTensor<float>({3}, {10.0f, 20.0f, 30.0f});
    auto indices = MakeTensor<int64_t>({}, {1});
    Tensor out;
    auto node = MakeNode("Gather");
    SetIntAttr(node, "axis", 0);
    auto op = CreateOp("Gather");
    ASSERT_TRUE(op->Compute({&x, &indices}, {&out}, node));
    ExpectClose(out, {20.0f});
}

// --- Slice ---

TEST(Slice, Basic) {
    auto x = MakeTensor<float>({4}, {10.0f, 20.0f, 30.0f, 40.0f});
    auto starts = MakeTensor<int64_t>({1}, {1});
    auto ends = MakeTensor<int64_t>({1}, {3});
    auto axes = MakeTensor<int64_t>({1}, {0});
    Tensor out;
    auto node = MakeNode("Slice");
    auto op = CreateOp("Slice");
    ASSERT_TRUE(op->Compute({&x, &starts, &ends, &axes}, {&out}, node));
    ExpectShape(out, {2});
    ExpectClose(out, {20.0f, 30.0f});
}

TEST(Slice, 2D) {
    auto x = MakeTensor<float>({3, 4}, {
        1.0f, 2.0f, 3.0f, 4.0f,
        5.0f, 6.0f, 7.0f, 8.0f,
        9.0f, 10.0f, 11.0f, 12.0f,
    });
    auto starts = MakeTensor<int64_t>({2}, {0, 1});
    auto ends = MakeTensor<int64_t>({2}, {2, 3});
    auto axes = MakeTensor<int64_t>({2}, {0, 1});
    Tensor out;
    auto node = MakeNode("Slice");
    auto op = CreateOp("Slice");
    ASSERT_TRUE(op->Compute({&x, &starts, &ends, &axes}, {&out}, node));
    ExpectShape(out, {2, 2});
    ExpectClose(out, {2.0f, 3.0f, 6.0f, 7.0f});
}

// --- Split ---

TEST(Split, EqualSplit) {
    auto x = MakeTensor<float>({6}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
    Tensor out0, out1;
    auto node = MakeNode("Split");
    SetIntAttr(node, "axis", 0);
    auto split_lens = MakeTensor<int64_t>({2}, {3, 3});
    auto op = CreateOp("Split");
    ASSERT_TRUE(op->Compute({&x, &split_lens}, {&out0, &out1}, node));
    ExpectShape(out0, {3});
    ExpectShape(out1, {3});
    ExpectClose(out0, {1.0f, 2.0f, 3.0f});
    ExpectClose(out1, {4.0f, 5.0f, 6.0f});
}

TEST(Split, UnequalSplit) {
    auto x = MakeTensor<float>({5}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f});
    Tensor out0, out1;
    auto node = MakeNode("Split");
    SetIntAttr(node, "axis", 0);
    auto split_lens = MakeTensor<int64_t>({2}, {2, 3});
    auto op = CreateOp("Split");
    ASSERT_TRUE(op->Compute({&x, &split_lens}, {&out0, &out1}, node));
    ExpectShape(out0, {2});
    ExpectShape(out1, {3});
    ExpectClose(out0, {1.0f, 2.0f});
    ExpectClose(out1, {3.0f, 4.0f, 5.0f});
}

// --- Concat ---

TEST(Concat, Axis0) {
    auto a = MakeTensor<float>({2}, {1.0f, 2.0f});
    auto b = MakeTensor<float>({3}, {3.0f, 4.0f, 5.0f});
    Tensor out;
    auto node = MakeNode("Concat");
    SetIntAttr(node, "axis", 0);
    auto op = CreateOp("Concat");
    ASSERT_TRUE(op->Compute({&a, &b}, {&out}, node));
    ExpectShape(out, {5});
    ExpectClose(out, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f});
}

TEST(Concat, Axis1) {
    auto a = MakeTensor<float>({2, 2}, {1.0f, 2.0f, 3.0f, 4.0f});
    auto b = MakeTensor<float>({2, 3}, {5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f});
    Tensor out;
    auto node = MakeNode("Concat");
    SetIntAttr(node, "axis", 1);
    auto op = CreateOp("Concat");
    ASSERT_TRUE(op->Compute({&a, &b}, {&out}, node));
    ExpectShape(out, {2, 5});
    ExpectClose(out, {1.0f, 2.0f, 5.0f, 6.0f, 7.0f, 3.0f, 4.0f, 8.0f, 9.0f, 10.0f});
}

// --- Where ---

TEST(Where, Basic) {
    auto cond = MakeTensor<bool>({3}, {true, false, true});
    auto x = MakeTensor<float>({3}, {1.0f, 2.0f, 3.0f});
    auto y = MakeTensor<float>({3}, {10.0f, 20.0f, 30.0f});
    Tensor out;
    auto node = MakeNode("Where");
    auto op = CreateOp("Where");
    ASSERT_TRUE(op->Compute({&cond, &x, &y}, {&out}, node));
    ExpectShape(out, {3});
    ExpectClose(out, {1.0f, 20.0f, 3.0f});
}

TEST(Where, BroadcastCondition) {
    auto cond = MakeTensor<bool>({1}, {false});
    auto x = MakeTensor<float>({3}, {1.0f, 2.0f, 3.0f});
    auto y = MakeTensor<float>({3}, {10.0f, 20.0f, 30.0f});
    Tensor out;
    auto node = MakeNode("Where");
    auto op = CreateOp("Where");
    ASSERT_TRUE(op->Compute({&cond, &x, &y}, {&out}, node));
    ExpectClose(out, {10.0f, 20.0f, 30.0f});
}

// --- NonZero ---

TEST(NonZero, Basic) {
    auto x = MakeTensor<float>({4}, {0.0f, 1.0f, 0.0f, 3.0f});
    Tensor out;
    auto node = MakeNode("NonZero");
    auto op = CreateOp("NonZero");
    ASSERT_TRUE(op->Compute({&x}, {&out}, node));
    // 1D input: 1 row, 2 nonzero elements → shape [1, 2]
    ExpectShape(out, {1, 2});
    ExpectEqual<int64_t>(out, {1, 3});
}

TEST(NonZero, AllZero) {
    auto x = MakeTensor<float>({3}, {0.0f, 0.0f, 0.0f});
    Tensor out;
    auto node = MakeNode("NonZero");
    auto op = CreateOp("NonZero");
    ASSERT_TRUE(op->Compute({&x}, {&out}, node));
    ExpectShape(out, {1, 0});
}

}  // namespace test
}  // namespace onnx_runner
