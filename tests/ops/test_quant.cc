// 量化算子测试：DequantizeLinear, DynamicQuantizeLinear, MatMulInteger。
#include "test_helpers.h"

namespace onnx_runner {
namespace test {

// ===== DequantizeLinear =====

TEST(DequantizeLinear, PerTensorUint8) {
    // x=[0,3,128,255], scale=0.1, zero_point=128
    // y = (x - 128) * 0.1
    auto x = MakeTensor<uint8_t>({4}, {0, 3, 128, 255});
    auto scale = MakeTensor<float>({}, {0.1f});
    auto zp = MakeTensor<uint8_t>({}, {128});
    Tensor out;
    auto node = MakeNode("DequantizeLinear");
    auto op = CreateOp("DequantizeLinear");
    ASSERT_TRUE(op->Compute({&x, &scale, &zp}, {&out}, node));
    ExpectShape(out, {4});
    ExpectClose(out, {-12.8f, -12.5f, 0.0f, 12.7f});
}

TEST(DequantizeLinear, PerTensorInt8) {
    // x=[-128, 0, 127], scale=0.5, zero_point=0
    auto x = MakeTensor<int8_t>({3}, {-128, 0, 127});
    auto scale = MakeTensor<float>({}, {0.5f});
    auto zp = MakeTensor<int8_t>({}, {0});
    Tensor out;
    auto node = MakeNode("DequantizeLinear");
    auto op = CreateOp("DequantizeLinear");
    ASSERT_TRUE(op->Compute({&x, &scale, &zp}, {&out}, node));
    ExpectShape(out, {3});
    ExpectClose(out, {-64.0f, 0.0f, 63.5f});
}

TEST(DequantizeLinear, NoZeroPoint) {
    // zero_point 省略，默认为 0
    auto x = MakeTensor<uint8_t>({3}, {0, 100, 200});
    auto scale = MakeTensor<float>({}, {0.01f});
    Tensor out;
    auto node = MakeNode("DequantizeLinear");
    auto op = CreateOp("DequantizeLinear");
    ASSERT_TRUE(op->Compute({&x, &scale}, {&out}, node));
    ExpectShape(out, {3});
    ExpectClose(out, {0.0f, 1.0f, 2.0f});
}

TEST(DequantizeLinear, PerAxis) {
    // shape=[2,3], axis=1, 3 个通道各有独立的 scale
    // y[i,c] = (x[i,c] - zp[c]) * scale[c]
    auto x = MakeTensor<uint8_t>({2, 3}, {0, 1, 2, 3, 4, 5});
    auto scale = MakeTensor<float>({3}, {0.5f, 1.0f, 2.0f});
    auto zp = MakeTensor<uint8_t>({3}, {0, 0, 0});
    Tensor out;
    auto node = MakeNode("DequantizeLinear");
    SetIntAttr(node, "axis", 1);
    auto op = CreateOp("DequantizeLinear");
    ASSERT_TRUE(op->Compute({&x, &scale, &zp}, {&out}, node));
    ExpectShape(out, {2, 3});
    ExpectClose(out, {0.0f, 1.0f, 4.0f, 1.5f, 4.0f, 10.0f});
}

// ===== DynamicQuantizeLinear =====

TEST(DynamicQuantizeLinear, PositiveRange) {
    // x 全非负 → zero_point=0, scale=(max-0)/255
    auto x = MakeTensor<float>({5}, {0.0f, 1.0f, 2.0f, 3.0f, 255.0f});
    Tensor y, y_scale, y_zp;
    auto node = MakeNode("DynamicQuantizeLinear");
    auto op = CreateOp("DynamicQuantizeLinear");
    ASSERT_TRUE(op->Compute({&x}, {&y, &y_scale, &y_zp}, node));
    ExpectShape(y, {5});
    EXPECT_EQ(y.GetDataType(), DataType::kUint8);
    EXPECT_EQ(y_scale.GetDataType(), DataType::kFloat32);
    EXPECT_EQ(y_zp.GetDataType(), DataType::kUint8);

    // scale = 255.0 / 255 = 1.0, zp = 0
    EXPECT_NEAR(y_scale.Data<float>()[0], 1.0f, 1e-5f);
    EXPECT_EQ(y_zp.Data<uint8_t>()[0], 0);

    // 量化后应为 [0, 1, 2, 3, 255]
    auto const* y_data = y.Data<uint8_t>();
    EXPECT_EQ(y_data[0], 0);
    EXPECT_EQ(y_data[1], 1);
    EXPECT_EQ(y_data[2], 2);
    EXPECT_EQ(y_data[3], 3);
    EXPECT_EQ(y_data[4], 255);
}

TEST(DynamicQuantizeLinear, MixedRange) {
    // x 含负值 → zero_point > 0
    auto x = MakeTensor<float>({3}, {-1.0f, 0.0f, 1.0f});
    Tensor y, y_scale, y_zp;
    auto node = MakeNode("DynamicQuantizeLinear");
    auto op = CreateOp("DynamicQuantizeLinear");
    ASSERT_TRUE(op->Compute({&x}, {&y, &y_scale, &y_zp}, node));

    float scale = y_scale.Data<float>()[0];
    uint8_t zp = y_zp.Data<uint8_t>()[0];
    // scale = 2.0/255 ≈ 0.00784, zp ≈ 128
    EXPECT_NEAR(scale, 2.0f / 255.0f, 1e-5f);
    EXPECT_NEAR(zp, 128, 1);

    // 反量化验证：(y - zp) * scale ≈ x
    auto const* y_data = y.Data<uint8_t>();
    for (int i = 0; i < 3; ++i) {
        float original[] = {-1.0f, 0.0f, 1.0f};
        float recovered = (static_cast<float>(y_data[i]) - static_cast<float>(zp)) * scale;
        EXPECT_NEAR(recovered, original[i], scale + 1e-5f);
    }
}

TEST(DynamicQuantizeLinear, AllZeros) {
    // 全零输入 → scale=1 (避免除零), zp=0, y 全 0
    auto x = MakeTensor<float>({4}, {0.0f, 0.0f, 0.0f, 0.0f});
    Tensor y, y_scale, y_zp;
    auto node = MakeNode("DynamicQuantizeLinear");
    auto op = CreateOp("DynamicQuantizeLinear");
    ASSERT_TRUE(op->Compute({&x}, {&y, &y_scale, &y_zp}, node));

    auto const* y_data = y.Data<uint8_t>();
    for (int i = 0; i < 4; ++i) {
        EXPECT_EQ(y_data[i], y_zp.Data<uint8_t>()[0]);
    }
}

// ===== MatMulInteger =====

TEST(MatMulInteger, Basic2DUint8) {
    // [2,2] × [2,2], no zero_point
    auto a = MakeTensor<uint8_t>({2, 2}, {1, 2, 3, 4});
    auto b = MakeTensor<uint8_t>({2, 2}, {5, 6, 7, 8});
    Tensor out;
    auto node = MakeNode("MatMulInteger");
    auto op = CreateOp("MatMulInteger");
    ASSERT_TRUE(op->Compute({&a, &b}, {&out}, node));
    ExpectShape(out, {2, 2});
    // [1*5+2*7, 1*6+2*8, 3*5+4*7, 3*6+4*8] = [19, 22, 43, 50]
    ExpectEqual<int32_t>(out, {19, 22, 43, 50});
}

TEST(MatMulInteger, Basic2DInt8) {
    auto a = MakeTensor<int8_t>({2, 2}, {1, -2, 3, -4});
    auto b = MakeTensor<int8_t>({2, 2}, {5, 6, -7, -8});
    Tensor out;
    auto node = MakeNode("MatMulInteger");
    auto op = CreateOp("MatMulInteger");
    ASSERT_TRUE(op->Compute({&a, &b}, {&out}, node));
    ExpectShape(out, {2, 2});
    // [1*5+(-2)*(-7), 1*6+(-2)*(-8), 3*5+(-4)*(-7), 3*6+(-4)*(-8)]
    // = [5+14, 6+16, 15+28, 18+32] = [19, 22, 43, 50]
    ExpectEqual<int32_t>(out, {19, 22, 43, 50});
}

TEST(MatMulInteger, WithZeroPoints) {
    // a=[128,130], a_zp=128 → effective a=[0,2]
    // b=[[1],[2]], b_zp=0
    // result = [0*1 + 2*2] = [4]
    auto a = MakeTensor<uint8_t>({1, 2}, {128, 130});
    auto b = MakeTensor<uint8_t>({2, 1}, {1, 2});
    auto a_zp = MakeTensor<uint8_t>({}, {128});
    auto b_zp = MakeTensor<uint8_t>({}, {0});
    Tensor out;
    auto node = MakeNode("MatMulInteger");
    auto op = CreateOp("MatMulInteger");
    ASSERT_TRUE(op->Compute({&a, &b, &a_zp, &b_zp}, {&out}, node));
    ExpectShape(out, {1, 1});
    ExpectEqual<int32_t>(out, {4});
}

TEST(MatMulInteger, OnlyAZeroPoint) {
    // 只提供 a_zero_point，b_zero_point 省略（默认 0）
    auto a = MakeTensor<uint8_t>({1, 3}, {10, 20, 30});
    auto b = MakeTensor<uint8_t>({3, 1}, {1, 1, 1});
    auto a_zp = MakeTensor<uint8_t>({}, {10});
    Tensor out;
    auto node = MakeNode("MatMulInteger");
    auto op = CreateOp("MatMulInteger");
    ASSERT_TRUE(op->Compute({&a, &b, &a_zp}, {&out}, node));
    ExpectShape(out, {1, 1});
    // (10-10)*1 + (20-10)*1 + (30-10)*1 = 0+10+20 = 30
    ExpectEqual<int32_t>(out, {30});
}

TEST(MatMulInteger, MixedTypes) {
    // A(uint8) × B(int8)
    auto a = MakeTensor<uint8_t>({1, 2}, {100, 200});
    auto b = MakeTensor<int8_t>({2, 1}, {1, -1});
    Tensor out;
    auto node = MakeNode("MatMulInteger");
    auto op = CreateOp("MatMulInteger");
    ASSERT_TRUE(op->Compute({&a, &b}, {&out}, node));
    ExpectShape(out, {1, 1});
    // 100*1 + 200*(-1) = -100
    ExpectEqual<int32_t>(out, {-100});
}

TEST(MatMulInteger, BatchBroadcast) {
    // [2,1,2] × [2,1] → batch broadcast → [2,1,1]
    auto a = MakeTensor<uint8_t>({2, 1, 2}, {1, 2, 3, 4});
    auto b = MakeTensor<uint8_t>({2, 1}, {10, 20});
    Tensor out;
    auto node = MakeNode("MatMulInteger");
    auto op = CreateOp("MatMulInteger");
    ASSERT_TRUE(op->Compute({&a, &b}, {&out}, node));
    ExpectShape(out, {2, 1, 1});
    // batch 0: [1,2] × [10,20]^T = 1*10+2*20 = 50
    // batch 1: [3,4] × [10,20]^T = 3*10+4*20 = 110
    ExpectEqual<int32_t>(out, {50, 110});
}

// ===== 端到端量化流水线 =====

TEST(QuantPipeline, DynamicQuantize_MatMulInteger_Dequantize) {
    // 模拟: float input → DynamicQuantize → MatMulInteger(with int8 weight) → Dequantize → float output
    // 验证整个流水线的数值一致性

    // 1. 准备 float 输入和 int8 权重
    auto float_input = MakeTensor<float>({1, 4}, {1.0f, 2.0f, 3.0f, 4.0f});
    auto weight = MakeTensor<int8_t>({4, 2}, {1, 0, 0, 1, 1, 0, 0, 1});
    auto weight_scale = MakeTensor<float>({}, {1.0f});
    auto weight_zp = MakeTensor<int8_t>({}, {0});

    // 2. DynamicQuantizeLinear: float → uint8
    Tensor quant_input, input_scale, input_zp;
    {
        auto node = MakeNode("DynamicQuantizeLinear");
        auto op = CreateOp("DynamicQuantizeLinear");
        ASSERT_TRUE(op->Compute({&float_input}, {&quant_input, &input_scale, &input_zp}, node));
    }

    // 3. MatMulInteger: uint8 × int8 → int32
    Tensor matmul_out;
    {
        auto node = MakeNode("MatMulInteger");
        auto op = CreateOp("MatMulInteger");
        ASSERT_TRUE(op->Compute({&quant_input, &weight, &input_zp, &weight_zp}, {&matmul_out}, node));
        ExpectShape(matmul_out, {1, 2});
    }

    // 4. DequantizeLinear: int32 → float (scale = input_scale * weight_scale)
    float combined_scale = input_scale.Data<float>()[0] * weight_scale.Data<float>()[0];
    auto deq_scale = MakeTensor<float>({}, {combined_scale});
    Tensor final_output;
    {
        auto node = MakeNode("DequantizeLinear");
        auto op = CreateOp("DequantizeLinear");
        ASSERT_TRUE(op->Compute({&matmul_out, &deq_scale}, {&final_output}, node));
        ExpectShape(final_output, {1, 2});
    }

    // 5. 验证: [1,2,3,4] × [[1,0],[0,1],[1,0],[0,1]] = [4, 6]
    // 量化有精度损失，但对这种简单数据应该很接近
    float const* result = final_output.Data<float>();
    EXPECT_NEAR(result[0], 4.0f, 0.5f);
    EXPECT_NEAR(result[1], 6.0f, 0.5f);
}

}  // namespace test
}  // namespace onnx_runner
