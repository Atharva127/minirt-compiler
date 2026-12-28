// Checks the build itself: the ONNX classes that protoc generated compile,
// link, and can write a model to bytes and read it back.

#include <gtest/gtest.h>

#include <string>

#include "onnx.proto3.pb.h"

TEST(OnnxProto, ModelSurvivesARoundTrip) {
  onnx::ModelProto written;
  written.set_ir_version(8);
  onnx::NodeProto* node = written.mutable_graph()->add_node();
  node->set_op_type("Relu");
  node->add_input("x");
  node->add_output("y");

  std::string bytes;
  ASSERT_TRUE(written.SerializeToString(&bytes));

  onnx::ModelProto read;
  ASSERT_TRUE(read.ParseFromString(bytes));
  EXPECT_EQ(read.ir_version(), 8);
  ASSERT_EQ(read.graph().node_size(), 1);
  EXPECT_EQ(read.graph().node(0).op_type(), "Relu");
  EXPECT_EQ(read.graph().node(0).input(0), "x");
  EXPECT_EQ(read.graph().node(0).output(0), "y");
}
