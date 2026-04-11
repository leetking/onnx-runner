// input_loader 测试：JSONL 解析、PGM 加载、DataTypeFromName。
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>

#include "gtest/gtest.h"

#include "cli/input_loader.h"
#include "onnx/graph.h"
#include "runtime/session.h"
#include "tensor/tensor.h"

namespace onnx_runner {
namespace test {

// ---------------------------------------------------------------------------
// DataTypeFromName / DataTypeName 往返测试
// ---------------------------------------------------------------------------

TEST(DataType, FromNameBasic) {
    EXPECT_EQ(DataTypeFromName("float32"), DataType::kFloat32);
    EXPECT_EQ(DataTypeFromName("float"),   DataType::kFloat32);
    EXPECT_EQ(DataTypeFromName("float64"), DataType::kDouble);
    EXPECT_EQ(DataTypeFromName("double"),  DataType::kDouble);
    EXPECT_EQ(DataTypeFromName("int64"),   DataType::kInt64);
    EXPECT_EQ(DataTypeFromName("int32"),   DataType::kInt32);
    EXPECT_EQ(DataTypeFromName("int8"),    DataType::kInt8);
    EXPECT_EQ(DataTypeFromName("uint8"),   DataType::kUint8);
    EXPECT_EQ(DataTypeFromName("bool"),    DataType::kBool);
}

TEST(DataType, FromNameUnknown) {
    EXPECT_EQ(DataTypeFromName(""),        DataType::kUndefined);
    EXPECT_EQ(DataTypeFromName("fp16"),    DataType::kUndefined);
    EXPECT_EQ(DataTypeFromName("INT64"),   DataType::kUndefined);
}

TEST(DataType, NameRoundTrip) {
    auto check = [](DataType dt) {
        auto name = DataTypeName(dt);
        EXPECT_EQ(DataTypeFromName(name), dt) << "roundtrip failed for " << name;
    };
    check(DataType::kFloat32);
    check(DataType::kDouble);
    check(DataType::kInt64);
    check(DataType::kInt32);
    check(DataType::kInt8);
    check(DataType::kUint8);
    check(DataType::kBool);
}

// ---------------------------------------------------------------------------
// JSONL 输入加载
// ---------------------------------------------------------------------------

// 辅助：创建临时 JSONL 文件并返回路径。
static std::string WriteTempJsonl(std::string const& content)
{
    auto path = std::string("/tmp/test_input_loader_") +
                std::to_string(::testing::UnitTest::GetInstance()->random_seed()) +
                ".jsonl";
    std::ofstream ofs(path);
    ofs << content;
    return path;
}

// 构建最简 Graph：单个 float32 输入 "x"，shape [2, 3]。
static Graph MakeSimpleGraph()
{
    onnx::GraphProto gp;
    auto* inp = gp.add_input();
    inp->set_name("x");
    auto* type = inp->mutable_type()->mutable_tensor_type();
    type->set_elem_type(1);  // FLOAT
    auto* sp = type->mutable_shape();
    sp->add_dim()->set_dim_value(2);
    sp->add_dim()->set_dim_value(3);

    auto* out = gp.add_output();
    out->set_name("y");
    auto* otype = out->mutable_type()->mutable_tensor_type();
    otype->set_elem_type(1);
    otype->mutable_shape()->add_dim()->set_dim_value(2);

    Graph graph;
    Graph::Build(gp, graph);
    return graph;
}

TEST(InputLoader, JsonlFloat32) {
    auto path = WriteTempJsonl(
        R"({"name":"x","dtype":"float32","shape":[2,3],"value":[1.0,2.0,3.0,4.0,5.0,6.0]})"
        "\n");
    auto graph = MakeSimpleGraph();
    Session session;
    Session::Build(graph, session);
    int count = LoadInputs(path, graph, session);
    ASSERT_EQ(count, 1);

    auto const* tensor = session.GetOutput("x");
    ASSERT_NE(tensor, nullptr);
    EXPECT_EQ(tensor->GetDataType(), DataType::kFloat32);
    EXPECT_EQ(tensor->GetShape(), (Shape{2, 3}));
    float const* data = tensor->Data<float>();
    EXPECT_FLOAT_EQ(data[0], 1.0f);
    EXPECT_FLOAT_EQ(data[5], 6.0f);

    std::remove(path.c_str());
}

TEST(InputLoader, JsonlInt64) {
    auto path = WriteTempJsonl(
        R"({"name":"input1","dtype":"int64","shape":[1,1,3],"value":[10,20,30]})"
        "\n");
    auto graph = MakeSimpleGraph();
    Session session;
    Session::Build(graph, session);
    int count = LoadInputs(path, graph, session);
    ASSERT_EQ(count, 1);

    auto const* tensor = session.GetOutput("input1");
    ASSERT_NE(tensor, nullptr);
    EXPECT_EQ(tensor->GetDataType(), DataType::kInt64);
    int64_t const* data = tensor->Data<int64_t>();
    EXPECT_EQ(data[0], 10);
    EXPECT_EQ(data[2], 30);

    std::remove(path.c_str());
}

TEST(InputLoader, JsonlMultipleInputs) {
    auto path = WriteTempJsonl(
        R"({"name":"a","dtype":"float32","shape":[2],"value":[1.0,2.0]})"
        "\n"
        R"({"name":"b","dtype":"int32","shape":[3],"value":[10,20,30]})"
        "\n");
    auto graph = MakeSimpleGraph();
    Session session;
    Session::Build(graph, session);
    int count = LoadInputs(path, graph, session);
    ASSERT_EQ(count, 2);

    auto const* a = session.GetOutput("a");
    ASSERT_NE(a, nullptr);
    EXPECT_EQ(a->GetDataType(), DataType::kFloat32);
    EXPECT_EQ(a->NumElements(), 2);

    auto const* b = session.GetOutput("b");
    ASSERT_NE(b, nullptr);
    EXPECT_EQ(b->GetDataType(), DataType::kInt32);
    EXPECT_EQ(b->NumElements(), 3);

    std::remove(path.c_str());
}

TEST(InputLoader, JsonlSkipEmptyAndComment) {
    auto path = WriteTempJsonl(
        "\n"
        "# this is a comment\n"
        R"({"name":"x","dtype":"float32","shape":[2],"value":[1.0,2.0]})"
        "\n"
        "\n");
    auto graph = MakeSimpleGraph();
    Session session;
    Session::Build(graph, session);
    int count = LoadInputs(path, graph, session);
    ASSERT_EQ(count, 1);

    std::remove(path.c_str());
}

TEST(InputLoader, JsonlBadDtype) {
    auto path = WriteTempJsonl(
        R"({"name":"x","dtype":"fp16","shape":[2],"value":[1.0,2.0]})"
        "\n");
    auto graph = MakeSimpleGraph();
    Session session;
    Session::Build(graph, session);
    int count = LoadInputs(path, graph, session);
    EXPECT_EQ(count, -1);

    std::remove(path.c_str());
}

TEST(InputLoader, JsonlSizeMismatch) {
    auto path = WriteTempJsonl(
        R"({"name":"x","dtype":"float32","shape":[3],"value":[1.0,2.0]})"
        "\n");
    auto graph = MakeSimpleGraph();
    Session session;
    Session::Build(graph, session);
    int count = LoadInputs(path, graph, session);
    EXPECT_EQ(count, -1);

    std::remove(path.c_str());
}

TEST(InputLoader, JsonlInvalidJson) {
    auto path = WriteTempJsonl("not valid json\n");
    auto graph = MakeSimpleGraph();
    Session session;
    Session::Build(graph, session);
    int count = LoadInputs(path, graph, session);
    EXPECT_EQ(count, -1);

    std::remove(path.c_str());
}

// ---------------------------------------------------------------------------
// Dummy 输入
// ---------------------------------------------------------------------------

TEST(InputLoader, DummyInputs) {
    auto graph = MakeSimpleGraph();
    Session session;
    Session::Build(graph, session);
    int count = LoadDummyInputs(graph, session);
    EXPECT_EQ(count, 1);

    auto const* tensor = session.GetOutput("x");
    ASSERT_NE(tensor, nullptr);
    EXPECT_EQ(tensor->GetDataType(), DataType::kFloat32);
    EXPECT_EQ(tensor->GetShape(), (Shape{2, 3}));
}

// ---------------------------------------------------------------------------
// PGM 加载
// ---------------------------------------------------------------------------

TEST(InputLoader, PgmLoad) {
    auto graph = MakeSimpleGraph();
    Session session;
    Session::Build(graph, session);

    // tests/test_7.pgm 是已知的测试文件
    std::string pgm_path = "tests/test_7.pgm";
    std::ifstream check(pgm_path);
    if (!check.good()) {
        GTEST_SKIP() << "test_7.pgm not found, skipping PGM test";
    }

    int count = LoadInputs(pgm_path, graph, session);
    ASSERT_EQ(count, 1);

    auto const* tensor = session.GetOutput("x");
    ASSERT_NE(tensor, nullptr);
    EXPECT_EQ(tensor->GetDataType(), DataType::kFloat32);
    EXPECT_EQ(tensor->Rank(), 4);
}

}  // namespace test
}  // namespace onnx_runner
