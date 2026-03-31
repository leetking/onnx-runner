// ReduceMean 算子测试。
#include "test_helpers.h"

namespace onnx_runner {
namespace test {

TEST(ReduceMean, SingleAxis) {
    // shape [2,3], reduce axis=1, keepdims=1 → [2,1]
    auto x = MakeTensor<float>({2, 3}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
    Tensor out;
    auto node = MakeNode("ReduceMean");
    SetIntsAttr(node, "axes", {1});
    SetIntAttr(node, "keepdims", 1);
    auto op = CreateOp("ReduceMean");
    ASSERT_TRUE(op->Compute({&x}, {&out}, node));
    ExpectShape(out, {2, 1});
    ExpectClose(out, {2.0f, 5.0f});
}

TEST(ReduceMean, SingleAxisNoKeepdims) {
    auto x = MakeTensor<float>({2, 3}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
    Tensor out;
    auto node = MakeNode("ReduceMean");
    SetIntsAttr(node, "axes", {1});
    SetIntAttr(node, "keepdims", 0);
    auto op = CreateOp("ReduceMean");
    ASSERT_TRUE(op->Compute({&x}, {&out}, node));
    ExpectShape(out, {2});
    ExpectClose(out, {2.0f, 5.0f});
}

TEST(ReduceMean, MultipleAxes) {
    // shape [2,2,3], reduce axes=[1,2], keepdims=1 → [2,1,1]
    auto x = MakeTensor<float>({2, 2, 3}, {
        1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f,    // batch 0: mean = 3.5
        7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f,  // batch 1: mean = 9.5
    });
    Tensor out;
    auto node = MakeNode("ReduceMean");
    SetIntsAttr(node, "axes", {1, 2});
    SetIntAttr(node, "keepdims", 1);
    auto op = CreateOp("ReduceMean");
    ASSERT_TRUE(op->Compute({&x}, {&out}, node));
    ExpectShape(out, {2, 1, 1});
    ExpectClose(out, {3.5f, 9.5f});
}

TEST(ReduceMean, ReduceAxis0) {
    auto x = MakeTensor<float>({3, 2}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
    Tensor out;
    auto node = MakeNode("ReduceMean");
    SetIntsAttr(node, "axes", {0});
    SetIntAttr(node, "keepdims", 1);
    auto op = CreateOp("ReduceMean");
    ASSERT_TRUE(op->Compute({&x}, {&out}, node));
    ExpectShape(out, {1, 2});
    ExpectClose(out, {3.0f, 4.0f});
}

}  // namespace test
}  // namespace onnx_runner
