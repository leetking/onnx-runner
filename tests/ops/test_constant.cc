// Constant, ConstantOfShape 算子测试。
#include "test_helpers.h"

namespace onnx_runner {
namespace test {

// --- Constant ---

TEST(Constant, ValueFloat) {
    Tensor out;
    auto node = MakeNode("Constant");

    onnx::TensorProto proto;
    proto.set_data_type(onnx::TensorProto::FLOAT);
    proto.add_dims(3);
    proto.add_float_data(1.0f);
    proto.add_float_data(2.0f);
    proto.add_float_data(3.0f);
    SetTensorAttr(node, "value", proto);

    auto op = CreateOp("Constant");
    ASSERT_TRUE(op->Compute({}, {&out}, node));
    ExpectShape(out, {3});
    ExpectClose(out, {1.0f, 2.0f, 3.0f});
}

TEST(Constant, ValueInt) {
    Tensor out;
    auto node = MakeNode("Constant");
    SetIntAttr(node, "value_int", 42);

    auto op = CreateOp("Constant");
    ASSERT_TRUE(op->Compute({}, {&out}, node));
    EXPECT_EQ(out.GetDataType(), DataType::kInt64);
    ExpectEqual<int64_t>(out, {42});
}

TEST(Constant, ValueFloatScalar) {
    Tensor out;
    auto node = MakeNode("Constant");
    SetFloatAttr(node, "value_float", 3.14f);

    auto op = CreateOp("Constant");
    ASSERT_TRUE(op->Compute({}, {&out}, node));
    EXPECT_EQ(out.GetDataType(), DataType::kFloat32);
    ExpectClose(out, {3.14f});
}

// --- ConstantOfShape ---

TEST(ConstantOfShape, DefaultZero) {
    auto shape = MakeTensor<int64_t>({2}, {2, 3});
    Tensor out;
    auto node = MakeNode("ConstantOfShape");
    auto op = CreateOp("ConstantOfShape");
    ASSERT_TRUE(op->Compute({&shape}, {&out}, node));
    ExpectShape(out, {2, 3});
    EXPECT_EQ(out.GetDataType(), DataType::kFloat32);
    ExpectClose(out, {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f});
}

TEST(ConstantOfShape, FloatValue) {
    auto shape = MakeTensor<int64_t>({1}, {4});
    Tensor out;
    auto node = MakeNode("ConstantOfShape");

    onnx::TensorProto val_proto;
    val_proto.set_data_type(onnx::TensorProto::FLOAT);
    val_proto.add_float_data(1.5f);
    SetTensorAttr(node, "value", val_proto);

    auto op = CreateOp("ConstantOfShape");
    ASSERT_TRUE(op->Compute({&shape}, {&out}, node));
    ExpectShape(out, {4});
    ExpectClose(out, {1.5f, 1.5f, 1.5f, 1.5f});
}

TEST(ConstantOfShape, Int64Value) {
    auto shape = MakeTensor<int64_t>({1}, {3});
    Tensor out;
    auto node = MakeNode("ConstantOfShape");

    onnx::TensorProto val_proto;
    val_proto.set_data_type(onnx::TensorProto::INT64);
    val_proto.add_int64_data(7);
    SetTensorAttr(node, "value", val_proto);

    auto op = CreateOp("ConstantOfShape");
    ASSERT_TRUE(op->Compute({&shape}, {&out}, node));
    ExpectShape(out, {3});
    EXPECT_EQ(out.GetDataType(), DataType::kInt64);
    ExpectEqual<int64_t>(out, {7, 7, 7});
}

}  // namespace test
}  // namespace onnx_runner
