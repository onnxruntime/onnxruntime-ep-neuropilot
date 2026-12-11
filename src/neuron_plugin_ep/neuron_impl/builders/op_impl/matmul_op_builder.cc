// matmul_op_builder.cc
// Plugin EP version – uses onnx::NodeProto + NeuronGraphContext.
//
// Ported from in-tree matmul_op_builder.cc.
//
// Translation notes:
//   node_unit.Inputs()[i].node_arg.Name()       → node.input(i)
//   node_unit.Outputs()[i].node_arg.Name()       → node.output(i)
//   node_unit.OpType()                           → node.op_type()
//   node_unit.Name()                             → node.name()
//   ORT_RETURN_IF_ERROR / ORT_RETURN_IF_NOT      → NEURON_RETURN_IF_ERROR / NEURON_RETURN_IF_NOT
//   ORT_MAKE_STATUS(ONNXRUNTIME, ...)            → NeuronStatus{false, MakeNeuronString(...)}
//   Status::OK()                                 → NeuronStatus::OK()
//
// Quantized path:
//   QLinearMatMul / QDQMatMul: scale and zero-point are resolved via
//   GetConvMatMulOpQuantizationScaleAndZeroPoint(ctx, node, ...).
//
//   AddInitializersToSkip for the quantized path:
//     QLinearMatMul layout:
//       0: A, 1: a_scale, 2: a_zp, 3: B, 4: b_scale, 5: b_zp, 6: y_scale, 7: y_zp
//     QDQMatMul (same quant param layout but split across DQ/Q nodes in ORT).
//   We skip: a_scale(1), a_zp(2), b_scale(4), b_zp(5), y_scale(6), y_zp(7)
//   and possibly B(3) if the batch-matmul path is not used.

#include <cstring>

#include "base_op_builder.h"

#include <onnx/onnx_pb.h>

#include "../op_builder_helpers.h"

namespace onnxruntime {
namespace neuron {
using namespace onnxruntime::neuron::op_builder_helpers;
using namespace onnxruntime::neuron::wrapper;

// Resolves a MatMul's B edge to a constant weight initializer name: either a
// direct initializer or one wrapped in an (absorbed) DequantizeLinear.
// Returns an empty string when B is a runtime tensor.
static std::string ResolveConstantMatMulB(const onnx::NodeProto& node,
                                          const NeuronGraphContext& ctx) {
  if (node.op_type() != "MatMul" || node.input_size() < 2) return {};
  const std::string& b_edge = node.input(1);
  if (ctx.GetInitializer(b_edge)) return b_edge;
  if (const auto* dq = ctx.GetProducer(b_edge)) {
    if (dq->op_type() == "DequantizeLinear" && dq->input_size() > 0 &&
        ctx.GetInitializer(dq->input(0))) {
      return dq->input(0);
    }
  }
  return {};
}

// A MatMul with a constant rank-2 B and a rank-2 (or rank-3, batch-1) A lowers
// to NEURON_FULLY_CONNECTED.  This is not an optimisation but a correctness
// requirement: lowering this class as NEURON_BATCH_MATMUL with a rank-3
// expanded constant B produces garbage on MDLA (measured on the Genio 720 EVK:
// cosine ~0.000 against the CPU EP for [S,2048]x[2048,N] at N=512, 2048 and
// 64128, while the same driver computes runtime-B BATCH_MATMUL correctly).
static bool ShouldLowerAsFullyConnected(const onnx::NodeProto& node,
                                        const NeuronGraphContext& ctx) {
  const std::string b_name = ResolveConstantMatMulB(node, ctx);
  if (b_name.empty()) return false;
  const auto* b_init = ctx.GetInitializer(b_name);
  if (b_init == nullptr || b_init->dims_size() != 2) return false;
  const Shape a_shape = ctx.GetShape(node.input(0));
  if (a_shape.size() < 2) return false;
  // FC flattens every leading dim of A into rows; any rank works while the
  // row count stays within MDLA's 65535 dimension limit (e.g. a Linear on an
  // NHWC map [1, H, W, C] x [C, N]).
  uint64_t rows = 1;
  for (size_t i = 0; i + 1 < a_shape.size(); ++i) {
    if (a_shape[i] == 0) return false;  // static shapes only
    rows *= a_shape[i];
  }
  return rows <= 65535;
}

// A float MatMul whose B is a constant of rank >= 3 lowers to one
// NEURON_FULLY_CONNECTED per batch slice of B, for the same MDLA defect: a
// constant B in NEURON_BATCH_MATMUL is garbage at every rank (measured on the
// Genio 720 EVK: Conformer relative-position attention [1,8,7,128]x[1,8,128,125]
// gives cosine ~0.01 against the CPU EP), while FULLY_CONNECTED with a constant
// rank-2 weight is exact.  Handles B's batch dims equal to A's, or all 1 (B
// broadcast over A's batch); anything else keeps the BATCH_MATMUL lowering.
static bool ShouldLowerAsBatchedFullyConnected(const onnx::NodeProto& node,
                                               const NeuronGraphContext& ctx) {
  if (node.op_type() != "MatMul" || node.input_size() < 2) return false;
  const auto* b = ctx.GetInitializer(node.input(1));
  if (b == nullptr) {
    // QDQ: B is a per-tensor int8/uint8 constant behind a DequantizeLinear, in a group with quantized A and output
    const auto* qdq = ctx.GetQDQGroup(node.output(0));
    const std::string b_name = ResolveConstantMatMulB(node, ctx);
    if (b_name.empty() || !qdq || qdq->input_quant_params.size() < 2 || !qdq->input_quant_params[0].has_value() ||
        !qdq->input_quant_params[1].has_value() || qdq->input_quant_params[1]->IsPerChannel() ||
        !qdq->output_quant_params.has_value())
      return false;
    b = ctx.GetInitializer(b_name);
    if (b->data_type() != onnx::TensorProto::INT8 && b->data_type() != onnx::TensorProto::UINT8) return false;
  } else if (b->data_type() != onnx::TensorProto::FLOAT && b->data_type() != onnx::TensorProto::FLOAT16) {
    return false;
  }
  if (b->dims_size() < 3) return false;
  const Shape a_shape = ctx.GetShape(node.input(0));
  const size_t rank = a_shape.size();
  if (rank != static_cast<size_t>(b->dims_size())) return false;
  for (const uint32_t d : a_shape)
    if (d == 0) return false;  // static shapes only
  if (static_cast<int64_t>(a_shape[rank - 1]) != b->dims(static_cast<int>(rank) - 2)) return false;

  bool b_batch_is_one = true, same_batch = true;
  for (size_t i = 0; i + 2 < rank; ++i) {
    if (b->dims(static_cast<int>(i)) != 1) b_batch_is_one = false;
    if (static_cast<int64_t>(a_shape[i]) != b->dims(static_cast<int>(i))) same_batch = false;
  }
  return b_batch_is_one || same_batch;
}

class MatMulOpBuilder : public BaseOpBuilder {
 public:
  // constant-B MatMuls become FULLY_CONNECTED, not the BATCH_MATMUL the
  // capability library checks (it refuses B batch dims broadcast over A's)
  bool UsesOwnLowering(const onnx::NodeProto& node,
                       const NeuronGraphContext& ctx) const override {
    return ShouldLowerAsFullyConnected(node, ctx) || ShouldLowerAsBatchedFullyConnected(node, ctx);
  }

  void AddInitializersToSkip(ModelBuilder& model_builder,
                              const onnx::NodeProto& node,
                              const NeuronGraphContext& ctx) const override;

 private:
  NeuronStatus AddToModelBuilderImpl(ModelBuilder& model_builder,
                                      const onnx::NodeProto& node,
                                      const NeuronGraphContext& ctx) const override;

  NeuronStatus BuildConstBFullyConnected(ModelBuilder& model_builder,
                                          const onnx::NodeProto& node,
                                          const NeuronGraphContext& ctx) const;
  NeuronStatus BuildConstBBatchedFullyConnected(ModelBuilder& model_builder,
                                                 const onnx::NodeProto& node,
                                                 const NeuronGraphContext& ctx) const;

  bool HasSupportedInputsImpl(const onnx::NodeProto& node,
                                     const NeuronGraphContext& ctx,
                                     const OpSupportCheckParams& params) const override;

  bool IsNodeUnitTypeSupported(const onnx::NodeProto& /*node*/) const override { return true; }

  bool IsQuantizedOp(const onnx::NodeProto& node,
                     const NeuronGraphContext& ctx) const override {
    return IsQuantizedMatMul(GetQuantizedOpType(node, ctx));
  }

  bool IsComputeHeavy(const onnx::NodeProto& /*node*/) const override { return true; }
};


// ---------------------------------------------------------------------------
// AddInitializersToSkip
// ---------------------------------------------------------------------------
void MatMulOpBuilder::AddInitializersToSkip(ModelBuilder& model_builder,
                                              const onnx::NodeProto& node,
                                              const NeuronGraphContext& ctx) const {
  const bool use_neuron_batch_matmul = GreaterEqualVersion(model_builder.GetNeuronVersion(), {5, 1, 2});

  if (IsQuantizedOp(node, ctx)) {
    // QLinearMatMul: 0:A, 1:a_scale, 2:a_zp, 3:B, 4:b_scale, 5:b_zp, 6:y_scale, 7:y_zp
    if (node.input_size() > 1) AddQuantizationScaleAndZeroPointToSkip(model_builder, node.input(1),
        node.input_size() > 2 ? node.input(2) : std::string{});
    if (use_neuron_batch_matmul) {
      if (node.input_size() > 4) AddQuantizationScaleAndZeroPointToSkip(model_builder, node.input(4),
          node.input_size() > 5 ? node.input(5) : std::string{});
    } else {
      // Skip B and its quant params entirely.
      if (node.input_size() > 3 && !node.input(3).empty())
        AddInputToSkip(model_builder, node.input(3),
                       node.input_size() > 4 ? node.input(4) : std::string{},
                       node.input_size() > 5 ? node.input(5) : std::string{});
    }
    if (node.input_size() > 6) AddQuantizationScaleAndZeroPointToSkip(model_builder, node.input(6),
        node.input_size() > 7 ? node.input(7) : std::string{});
  } else if (!use_neuron_batch_matmul) {
    // Non-quantized 2-D MatMul: B must be an initializer that we transpose.
    if (node.input_size() > 1 && !node.input(1).empty())
      model_builder.AddInitializerToSkip(node.input(1));
  }

  // The const-B FULLY_CONNECTED route adds the weight itself (transposed);
  // keep RegisterInitializers from adding an untransposed duplicate.
  if (node.op_type() == "MatMul" && ShouldLowerAsFullyConnected(node, ctx)) {
    model_builder.AddInitializerToSkip(ResolveConstantMatMulB(node, ctx));
  }
  // The per-batch FULLY_CONNECTED route adds each slice of B itself (transposed).
  if (ShouldLowerAsBatchedFullyConnected(node, ctx)) {
    model_builder.AddInitializerToSkip(ResolveConstantMatMulB(node, ctx));
  }
}

// ---------------------------------------------------------------------------
// HasSupportedInputsImpl
// ---------------------------------------------------------------------------
bool MatMulOpBuilder::HasSupportedInputsImpl(const onnx::NodeProto& node,
                                               const NeuronGraphContext& ctx,
                                               const OpSupportCheckParams& params) const {
  // For QLinearMatMul, the first tensor input is at index 0.
  std::unordered_set<int32_t> supported_types{onnx::TensorProto::UINT8,
                                              onnx::TensorProto::INT8,
                                              onnx::TensorProto::INT16,
                                              onnx::TensorProto::UINT16};

  if (params.use_fp16 || IsQuantizedOp(node, ctx)) {
    supported_types.insert(onnx::TensorProto::FLOAT);
  }
  supported_types.insert(onnx::TensorProto::FLOAT16);

  if (!IsTypeSupported(node, ctx, 0, /*is_input*/ true, supported_types)) {
    return false;
  }

  if (IsQuantizedOp(node, ctx)) {
    // Check quantized IO support.
    if (!IsQuantizedIOSupported(ctx, node, {0, 1}, params, /*is_input*/ true))
      return false;
    if (!IsQuantizedIOSupported(ctx, node, {0}, params, /*is_input*/ false))
      return false;
  }

  return true;
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------// ---------------------------------------------------------------------------
// AddToModelBuilderImpl
// ---------------------------------------------------------------------------
NeuronStatus MatMulOpBuilder::AddToModelBuilderImpl(ModelBuilder& model_builder,
                                                      const onnx::NodeProto& node,
                                                      const NeuronGraphContext& ctx) const {
  if (ShouldLowerAsFullyConnected(node, ctx)) {
    LOGS_NEURON(VERBOSE) << "Const-B MatMul: lowering as NEURON_FULLY_CONNECTED";
    return BuildConstBFullyConnected(model_builder, node, ctx);
  }
  if (ShouldLowerAsBatchedFullyConnected(node, ctx)) {
    LOGS_NEURON(VERBOSE) << "Const-B batched MatMul: lowering as per-batch NEURON_FULLY_CONNECTED";
    return BuildConstBBatchedFullyConnected(model_builder, node, ctx);
  }
  if (op_builder_helpers::IsSupportedBatchMatMul(node, ctx, model_builder.GetNeuronVersion())) {
    LOGS_NEURON(VERBOSE) << "Use NEURON_BATCH_MATMUL to support MatMul";
    return op_builder_helpers::BuildBatchMatMul(model_builder, node, ctx);
  }
  LOGS_NEURON(VERBOSE) << "BatchMatMul not supported. Use FullyConnected to support 2D MatMul";

  auto& shaper(model_builder.GetShaper());
  const auto& operand_indices(model_builder.GetOperandIndices());
  const auto& operand_types(model_builder.GetOperandTypes());

  const bool is_quant_matmul = IsQuantizedOp(node, ctx);

  const auto& input1 = node.input(0);                                          // A
  const auto& input2 = is_quant_matmul ? node.input(3) : node.input(1);        // B
  const auto& output = node.output(0);                                          // Y

  float a_scale = 0.0f, b_scale = 0.0f, y_scale = 0.0f;
  int32_t a_zero_point = 0, b_zero_point = 0, y_zero_point = 0;
  bool is_per_tensor_u8s8 = false;
  Type onnx_mat_b_type = Type::TENSOR_FLOAT32;
  if (const auto* b_init = ctx.GetInitializer(input2);
      b_init && b_init->data_type() == onnx::TensorProto::FLOAT16) {
    onnx_mat_b_type = Type::TENSOR_FLOAT16;
  }

  if (is_quant_matmul) {
    std::optional<std::vector<float>> w_scales;
    NEURON_RETURN_IF_ERROR(
        GetConvMatMulOpQuantizationScaleAndZeroPoint(
            model_builder, ctx, node,
            a_scale, b_scale, y_scale,
            a_zero_point, b_zero_point, y_zero_point,
            w_scales, is_per_tensor_u8s8));
    onnx_mat_b_type = Type::TENSOR_QUANT8_ASYMM;
  }

  const auto* mat_b_tensor_ptr = ctx.GetInitializer(input2);
  NEURON_RETURN_IF_NOT(mat_b_tensor_ptr != nullptr,
                        "MatMul: B (", input2, ") must be a constant initializer");
  const auto& mat_b_tensor = *mat_b_tensor_ptr;

  Shape onnx_mat_b_shape;
  for (auto dim : mat_b_tensor.dims())
    onnx_mat_b_shape.push_back(static_cast<uint32_t>(dim));

  const OperandType onnx_mat_b_operand_type(onnx_mat_b_type, onnx_mat_b_shape, b_scale, b_zero_point);
  NEURON_RETURN_IF_ERROR(AddInitializerTransposed(model_builder, onnx_mat_b_operand_type, input2, is_per_tensor_u8s8));

  uint32_t input_2_idx = operand_indices.at(input2);

  if (is_quant_matmul) {
    NEURON_RETURN_IF_ERROR(IsValidInputQuantizedType(model_builder, input1, a_scale, a_zero_point));
    NEURON_RETURN_IF_ERROR(IsValidInputQuantizedType(model_builder, input2, b_scale, b_zero_point));
  }

  LOGS_NEURON(VERBOSE) << "Use FullyConnected with zero bias for MatMul node: " << node.name();
  std::string bias = model_builder.GetUniqueName(node.name() + node.op_type() + "_bias");
  const auto& bias_type = operand_types.at(input2).type;
  const Shape& bias_dimen = {shaper[input2][0]};
  if (bias_type == Type::TENSOR_FLOAT32) {
    std::vector<float> buffer(bias_dimen[0], 0.f);
    OperandType bias_operand_type(Type::TENSOR_FLOAT32, bias_dimen);
    NEURON_RETURN_IF_ERROR(model_builder.AddOperandFromPersistMemoryBuffer(bias, buffer.data(), bias_operand_type));
  } else if (bias_type == Type::TENSOR_FLOAT16) {
    std::vector<uint16_t> buffer(bias_dimen[0], 0);  // fp16 zero is all-zero bits
    OperandType bias_operand_type(Type::TENSOR_FLOAT16, bias_dimen);
    NEURON_RETURN_IF_ERROR(model_builder.AddOperandFromPersistMemoryBuffer(bias, buffer.data(), bias_operand_type));
  } else if (bias_type == Type::TENSOR_QUANT8_ASYMM) {
    std::vector<int32_t> buffer(bias_dimen[0], 0);
    OperandType bias_operand_type(Type::TENSOR_INT32, bias_dimen, a_scale * b_scale, 0);
    NEURON_RETURN_IF_ERROR(model_builder.AddOperandFromPersistMemoryBuffer(bias, buffer.data(), bias_operand_type));
  } else {
    return NeuronStatus{false, MakeNeuronString("MatMulOpBuilder: unknown weight type ", TypeToStr(bias_type))};
  }

  uint32_t bias_idx = operand_indices.at(bias);

  std::vector<uint32_t> input_indices;
  input_indices.push_back(operand_indices.at(input1));  // A
  input_indices.push_back(input_2_idx);                 // B
  input_indices.push_back(bias_idx);                    // zero bias
  int32_t fuse_code = model_builder.FindActivation(node, ctx);
  ADD_SCALAR_OPERAND(model_builder, input_indices, fuse_code);

  const OperandType output_operand_type(operand_types.at(input1).type, shaper[output], y_scale, y_zero_point);
  NEURON_RETURN_IF_ERROR(model_builder.AddOperation(NEURON_FULLY_CONNECTED, input_indices,
                                                     {output}, {output_operand_type}));
  return NeuronStatus::OK();
}

// ---------------------------------------------------------------------------
// BuildConstBFullyConnected — MatMul (QDQ or float) with a constant rank-2 B.
// Modeled on the Gemm builder's QDQ path; wraps the FC in reshapes when A is
// rank-3 batch-1 so the FC sees the 2-D layout MDLA is built for.
// ---------------------------------------------------------------------------
NeuronStatus MatMulOpBuilder::BuildConstBFullyConnected(
    ModelBuilder& model_builder, const onnx::NodeProto& node,
    const NeuronGraphContext& ctx) const {
  auto& shaper(model_builder.GetShaper());
  const auto& operand_indices(model_builder.GetOperandIndices());
  const auto& operand_types(model_builder.GetOperandTypes());

  const bool is_quant = IsQuantizedOp(node, ctx);
  const std::string& input1 = node.input(0);
  const std::string& output = node.output(0);
  const std::string actual_b_name = ResolveConstantMatMulB(node, ctx);

  float a_scale = 0.0f, b_scale = 0.0f, y_scale = 0.0f;
  int32_t a_zero_point = 0, b_zero_point = 0, y_zero_point = 0;
  Type b_type = Type::TENSOR_FLOAT32;
  if (const auto* b_init = ctx.GetInitializer(actual_b_name);
      !is_quant && b_init && b_init->data_type() == onnx::TensorProto::FLOAT16) {
    b_type = Type::TENSOR_FLOAT16;
  }
  Type out_type = operand_types.at(input1).type;
  const QDQNodeGroup* qdq = is_quant ? ctx.GetQDQGroup(output) : nullptr;
  if (is_quant) {
    NEURON_RETURN_IF_NOT(qdq != nullptr,
                          "QDQMatMul: no QDQ group found for output '", output, "'");
    if (qdq->input_quant_params.size() > 0 && qdq->input_quant_params[0].has_value()) {
      a_scale      = qdq->input_quant_params[0]->scale;
      a_zero_point = qdq->input_quant_params[0]->zero_point;
    }
    NEURON_RETURN_IF_NOT(qdq->input_quant_params.size() > 1 &&
                              qdq->input_quant_params[1].has_value(),
                          "QDQMatMul: B has no quant params");
    const auto& bqp = *qdq->input_quant_params[1];
    if (bqp.IsPerChannel()) {
      // Per-channel weights: ONNX quantizes [K,N] along axis 1 (the output
      // channel); after the FC transpose to [N,K] that is channelDim 0, which
      // is what NEURON_TENSOR_QUANT8_SYMM_PER_CHANNEL expects.  Symmetric only.
      NEURON_RETURN_IF_NOT(bqp.axis == 1,
                            "QDQMatMul: per-channel B axis must be 1, got ", bqp.axis);
      for (const int32_t zp : bqp.per_channel_zero_points) {
        NEURON_RETURN_IF_NOT(zp == 0,
                              "QDQMatMul: per-channel B must be symmetric (zp 0)");
      }
      b_type = Type::TENSOR_QUANT8_SYMM_PER_CHANNEL;
    } else {
      b_scale      = bqp.scale;
      b_zero_point = bqp.zero_point;
      if (bqp.quant_type == onnx::TensorProto::INT4) {
        // Per-tensor symmetric int4 weights (W4A8 / W4A16): the Neuron adapter
        // rejects per-channel int4, so a model keeps per-column scales in a Mul
        // after this MatMul.
        NEURON_RETURN_IF_NOT(b_zero_point == 0, "QDQMatMul: int4 B must be symmetric (zp 0)");
        b_type = Type::TENSOR_QUANT4_ASYMM_SIGNED;
      } else {
        b_type = bqp.IsSigned() ? Type::TENSOR_QUANT8_ASYMM_SIGNED : Type::TENSOR_QUANT8_ASYMM;
      }
    }
    if (qdq->output_quant_params.has_value()) {
      y_scale      = qdq->output_quant_params->scale;
      y_zero_point = qdq->output_quant_params->zero_point;
      if (qdq->output_quant_params->Is16Bit()) {
        NEURON_RETURN_IF_NOT(qdq->output_quant_params->quant_type == onnx::TensorProto::INT16 && y_zero_point == 0,
                              "QDQMatMul: 16-bit output must be symmetric int16");
        out_type = Type::TENSOR_QUANT16_SYMM;
      } else {
        out_type = qdq->output_quant_params->IsSigned() ? Type::TENSOR_QUANT8_ASYMM_SIGNED
                                                         : Type::TENSOR_QUANT8_ASYMM;
      }
    }
  }

  // B, transposed to FC's [units, input_size] layout.
  const auto& mat_b_tensor = *ctx.GetInitializer(actual_b_name);
  Shape onnx_b_shape;
  for (auto dim : mat_b_tensor.dims())
    onnx_b_shape.push_back(static_cast<uint32_t>(dim));
  const uint32_t k_dim = onnx_b_shape[0];
  const uint32_t n_dim = onnx_b_shape[1];
  const bool b_per_channel = b_type == Type::TENSOR_QUANT8_SYMM_PER_CHANNEL;
  if (b_per_channel) {
    SymmPerChannelQuantParams pc_params(qdq->input_quant_params[1]->per_channel_scales,
                                        /*channelDim=*/0);
    const OperandType onnx_b_operand_type(b_type, onnx_b_shape, std::move(pc_params));
    NEURON_RETURN_IF_ERROR(AddInitializerTransposed(model_builder, onnx_b_operand_type,
                                                    actual_b_name, /*is_per_tensor_u8s8=*/false));
  } else if (b_type == Type::TENSOR_QUANT4_ASYMM_SIGNED) {
    // ONNX packs int4 two per byte (low nibble first) in [K, N]; the adapter
    // takes one value per byte, transposed to FC's [N, K].
    const auto& tensor = *model_builder.GetInitializerTensors().at(actual_b_name);
    const auto* src = reinterpret_cast<const uint8_t*>(op_builder_helpers::GetRawInitializerData(tensor));
    NEURON_RETURN_IF_NOT(src != nullptr, "QDQMatMul: no data for int4 B ", actual_b_name);
    std::vector<uint8_t> buffer(static_cast<size_t>(k_dim) * n_dim);
    for (uint32_t k = 0; k < k_dim; ++k) {
      for (uint32_t n = 0; n < n_dim; ++n) {
        const size_t i = static_cast<size_t>(k) * n_dim + n;
        int v = (src[i / 2] >> ((i & 1) * 4)) & 0xF;
        if (v > 7) v -= 16;
        buffer[static_cast<size_t>(n) * k_dim + k] = static_cast<uint8_t>(static_cast<int8_t>(v));
      }
    }
    const OperandType b_operand_type(b_type, Shape{n_dim, k_dim}, b_scale, 0);
    NEURON_RETURN_IF_ERROR(model_builder.AddOperandFromPersistMemoryBuffer(actual_b_name, buffer.data(),
                                                                           b_operand_type));
  } else {
    const OperandType onnx_b_operand_type(b_type, onnx_b_shape, b_scale, b_zero_point);
    NEURON_RETURN_IF_ERROR(AddInitializerTransposed(model_builder, onnx_b_operand_type,
                                                    actual_b_name, /*is_per_tensor_u8s8=*/false));
  }

  // The MDLA's FC with int4 weights ignores a non-zero input zero point (its results are garbage, cosine ~0,
  // while zero point 0 is exact): feed it a zero-point-0 int8 copy of A, made once per A and shared by every
  // int4 FC reading it.  uint8 zero point 128 keeps the scale (exact); other zero points widen it to fit.
  std::string a_in = input1;
  if (b_type == Type::TENSOR_QUANT4_ASYMM_SIGNED && a_zero_point != 0) {
    const Type a_type = operand_types.at(input1).type;
    NEURON_RETURN_IF_NOT(a_type == Type::TENSOR_QUANT8_ASYMM || a_type == Type::TENSOR_QUANT8_ASYMM_SIGNED,
                         "QDQMatMul: int4 weights need a quant8 A with zero point 0, got A type ", static_cast<int>(a_type),
                         " zero point ", a_zero_point);
    const int32_t lo = a_type == Type::TENSOR_QUANT8_ASYMM ? 0 : -128;
    const float widen = std::max({1.0f, (a_zero_point - lo) / 128.0f, (lo + 255 - a_zero_point) / 127.0f});
    a_in = input1 + "/int4_zp0";
    if (!operand_indices.count(a_in)) {
      NEURON_RETURN_IF_ERROR(op_builder_helpers::AddRequantize(model_builder, input1, a_scale * widen, 0, a_in,
                                                               onnx::TensorProto::INT8));
    }
    a_scale *= widen;
    a_zero_point = 0;
  }

  // A: FC wants [rows, input_size]; flatten every leading dim of a rank > 2 A.
  const Shape a_shape = ctx.GetShape(input1);
  const bool need_reshape = a_shape.size() != 2;
  uint32_t rows = 1;
  for (size_t i = 0; i + 1 < a_shape.size(); ++i) rows *= a_shape[i];
  std::string fc_in = a_in;
  if (need_reshape) {
    fc_in = model_builder.GetUniqueName(node.name() + "/fc_in");
    NEURON_RETURN_IF_ERROR(model_builder.AddReshape(a_in, {rows, k_dim}, fc_in));
  }

  // Zero bias in the type FC requires.
  const std::string bias = model_builder.GetUniqueName(node.name() + node.op_type() + "_bias");
  if (b_type == Type::TENSOR_FLOAT32) {
    std::vector<float> buffer(n_dim, 0.f);
    NEURON_RETURN_IF_ERROR(model_builder.AddOperandFromPersistMemoryBuffer(
        bias, buffer.data(), OperandType(Type::TENSOR_FLOAT32, Shape{n_dim})));
  } else if (b_type == Type::TENSOR_FLOAT16) {
    std::vector<uint16_t> buffer(n_dim, 0);
    NEURON_RETURN_IF_ERROR(model_builder.AddOperandFromPersistMemoryBuffer(
        bias, buffer.data(), OperandType(Type::TENSOR_FLOAT16, Shape{n_dim})));
  } else {
    // Per NNAPI, a per-channel filter takes an INT32 bias with scale 0 (the
    // driver derives input_scale * filter_scale[i]); per-tensor uses the
    // explicit product scale.
    std::vector<int32_t> buffer(n_dim, 0);
    const float bias_scale = b_per_channel ? 0.0f : a_scale * b_scale;
    NEURON_RETURN_IF_ERROR(model_builder.AddOperandFromPersistMemoryBuffer(
        bias, buffer.data(),
        OperandType(Type::TENSOR_INT32, Shape{n_dim}, bias_scale, 0)));
  }

  std::vector<uint32_t> input_indices;
  input_indices.push_back(operand_indices.at(fc_in));
  input_indices.push_back(operand_indices.at(actual_b_name));
  input_indices.push_back(operand_indices.at(bias));
  int32_t fuse_code = model_builder.FindActivation(node, ctx);
  ADD_SCALAR_OPERAND(model_builder, input_indices, fuse_code);

  const Shape fc_out_shape{rows, n_dim};
  if (!need_reshape) {
    const OperandType out_operand(out_type, fc_out_shape, y_scale, y_zero_point);
    return model_builder.AddOperation(NEURON_FULLY_CONNECTED, input_indices,
                                      {output}, {out_operand});
  }
  const std::string fc_out = model_builder.GetUniqueName(node.name() + "/fc_out");
  shaper.AddShape(fc_out, fc_out_shape);
  const OperandType fc_out_operand(out_type, fc_out_shape, y_scale, y_zero_point);
  NEURON_RETURN_IF_ERROR(model_builder.AddOperation(NEURON_FULLY_CONNECTED, input_indices,
                                                    {fc_out}, {fc_out_operand}));
  Shape out_shape(a_shape.begin(), a_shape.end() - 1);
  out_shape.push_back(n_dim);
  return model_builder.AddReshape(fc_out, SqueezeLeadingUnitDims(out_shape), output);
}

// ---------------------------------------------------------------------------
// BuildConstBBatchedFullyConnected — float MatMul with a constant B of rank >= 3
// (see ShouldLowerAsBatchedFullyConnected).  Each batch slice of B becomes a
// constant FC weight, transposed here to FC's [n, k] layout.
//   B batch all 1:   A -> [batch*m, k] -> one FC -> reshape to the output
//   B batch == A's:  A -> [batch, m, k] -> split -> per-slice FC -> concat
// ---------------------------------------------------------------------------
NeuronStatus MatMulOpBuilder::BuildConstBBatchedFullyConnected(
    ModelBuilder& model_builder, const onnx::NodeProto& node,
    const NeuronGraphContext& ctx) const {
  auto& shaper(model_builder.GetShaper());
  const auto& operand_indices(model_builder.GetOperandIndices());
  const auto& operand_types(model_builder.GetOperandTypes());

  const std::string& a = node.input(0);
  const std::string& output = node.output(0);
  const auto* b_direct = ctx.GetInitializer(node.input(1));
  const bool quant = b_direct == nullptr;  // QDQ (see ShouldLowerAsBatchedFullyConnected)
  const onnx::TensorProto& b = quant ? *ctx.GetInitializer(ResolveConstantMatMulB(node, ctx)) : *b_direct;
  const Shape a_shape = ctx.GetShape(a);
  const size_t rank = a_shape.size();
  const uint32_t m = a_shape[rank - 2];
  const uint32_t k = a_shape[rank - 1];
  const uint32_t n = static_cast<uint32_t>(b.dims(static_cast<int>(rank) - 1));
  uint32_t a_batch = 1, b_batch = 1;
  for (size_t i = 0; i + 2 < rank; ++i) {
    a_batch *= a_shape[i];
    b_batch *= static_cast<uint32_t>(b.dims(static_cast<int>(i)));
  }
  Shape out_shape(a_shape.begin(), a_shape.end() - 2);
  out_shape.push_back(m);
  out_shape.push_back(n);

  const bool b_fp16 = b.data_type() == onnx::TensorProto::FLOAT16;
  const Type b_op_type = quant ? operand_types.at(a).type : (b_fp16 ? Type::TENSOR_FLOAT16 : Type::TENSOR_FLOAT32);
  const size_t b_elem = quant ? 1 : (b_fp16 ? sizeof(uint16_t) : sizeof(float));
  const auto* b_raw = static_cast<const uint8_t*>(GetRawInitializerData(b));
  NEURON_RETURN_IF_NOT(b_raw != nullptr, "MatMul: constant B '", node.input(1), "' has no data");
  const Type out_type = operand_types.at(a).type;
  const int32_t fuse_code = model_builder.FindActivation(node, ctx);

  // Quantized: the weights take A's signedness (FULLY_CONNECTED needs input and weight of one quant8 type), int8
  // <-> uint8 by +-128 on values and zero point (exact); int32 zero bias at a_scale * b_scale; output at the Q params.
  float b_scale = 0.0f, y_scale = 0.0f;
  int32_t b_zp = 0, y_zp = 0;
  std::vector<uint8_t> b_conv;
  const uint8_t* b_data = b_raw;
  if (quant) {
    const auto* qdq = ctx.GetQDQGroup(node.output(0));
    b_scale = qdq->input_quant_params[1]->scale;
    b_zp = qdq->input_quant_params[1]->zero_point;
    y_scale = qdq->output_quant_params->scale;
    y_zp = qdq->output_quant_params->zero_point;
    const bool a_signed = out_type == Type::TENSOR_QUANT8_ASYMM_SIGNED;
    const bool b_signed = b.data_type() == onnx::TensorProto::INT8;
    const size_t total = static_cast<size_t>(b_batch) * k * n;
    if (a_signed != b_signed) {
      b_conv.resize(total);
      for (size_t i = 0; i < total; ++i) b_conv[i] = static_cast<uint8_t>(b_raw[i] ^ 0x80);  // +-128 mod 256
      b_zp += b_signed ? 128 : -128;
      b_data = b_conv.data();
    }
  }

  const std::string bias = model_builder.GetUniqueName(node.name() + "/zero_bias");
  if (quant) {
    const std::vector<int32_t> zeros(n, 0);
    NEURON_RETURN_IF_ERROR(model_builder.AddOperandFromPersistMemoryBuffer(
        bias, zeros.data(), OperandType(Type::TENSOR_INT32, Shape{n}, operand_types.at(a).operandType.scale * b_scale, 0)));
  } else {
    const std::vector<uint8_t> zeros(static_cast<size_t>(n) * b_elem, 0);  // all-zero bits are 0 in fp32 and fp16
    NEURON_RETURN_IF_ERROR(model_builder.AddOperandFromPersistMemoryBuffer(
        bias, zeros.data(), OperandType(b_op_type, Shape{n})));
  }

  // FC of a [rows, k] input against slice `s` of B ([k, n] -> weight [n, k]).
  auto add_fc = [&](const std::string& in, uint32_t rows, uint32_t s,
                    const std::string& out) -> NeuronStatus {
    const std::string weight =
        model_builder.GetUniqueName(node.input(1) + "/fc_weight_" + std::to_string(s));
    const uint8_t* src = b_data + static_cast<size_t>(s) * k * n * b_elem;
    std::vector<uint8_t> transposed(static_cast<size_t>(n) * k * b_elem);
    for (uint32_t r = 0; r < k; ++r)
      for (uint32_t c = 0; c < n; ++c)
        std::memcpy(&transposed[(static_cast<size_t>(c) * k + r) * b_elem],
                    &src[(static_cast<size_t>(r) * n + c) * b_elem], b_elem);
    NEURON_RETURN_IF_ERROR(model_builder.AddOperandFromPersistMemoryBuffer(
        weight, transposed.data(), quant ? OperandType(b_op_type, Shape{n, k}, b_scale, b_zp) : OperandType(b_op_type, Shape{n, k})));

    std::vector<uint32_t> input_indices{operand_indices.at(in), operand_indices.at(weight),
                                        operand_indices.at(bias)};
    ADD_SCALAR_OPERAND(model_builder, input_indices, fuse_code);
    const Shape fc_shape{rows, n};
    shaper.AddShape(out, fc_shape);
    return model_builder.AddOperation(NEURON_FULLY_CONNECTED, input_indices, {out},
                                      {quant ? OperandType(out_type, fc_shape, y_scale, y_zp) : OperandType(out_type, fc_shape)});
  };

  if (b_batch == 1) {
    const uint32_t rows = a_batch * m;
    const std::string fc_in = model_builder.GetUniqueName(node.name() + "/fc_in");
    NEURON_RETURN_IF_ERROR(model_builder.AddReshape(a, {rows, k}, fc_in));
    const std::string fc_out = model_builder.GetUniqueName(node.name() + "/fc_out");
    NEURON_RETURN_IF_ERROR(add_fc(fc_in, rows, 0, fc_out));
    return model_builder.AddReshape(fc_out, out_shape, output);
  }

  // b_batch == a_batch >= 2 here.
  const std::string a3 = model_builder.GetUniqueName(node.name() + "/a3");
  NEURON_RETURN_IF_ERROR(model_builder.AddReshape(a, {a_batch, m, k}, a3));
  std::vector<std::string> a_slices;
  a_slices.reserve(a_batch);
  for (uint32_t s = 0; s < a_batch; ++s)
    a_slices.push_back(model_builder.GetUniqueName(node.name() + "/a_slice_" + std::to_string(s)));
  NEURON_RETURN_IF_ERROR(op_builder_helpers::AddNeuronSplit(model_builder, a3, 0, a_slices));

  std::vector<uint32_t> concat_indices;
  concat_indices.reserve(a_batch + 1);
  for (uint32_t s = 0; s < a_batch; ++s) {
    const std::string a2 = model_builder.GetUniqueName(node.name() + "/fc_in_" + std::to_string(s));
    NEURON_RETURN_IF_ERROR(model_builder.AddReshape(a_slices[s], {m, k}, a2));
    const std::string fc_out = model_builder.GetUniqueName(node.name() + "/fc_out_" + std::to_string(s));
    NEURON_RETURN_IF_ERROR(add_fc(a2, m, s, fc_out));
    const std::string y3 = model_builder.GetUniqueName(node.name() + "/y_slice_" + std::to_string(s));
    NEURON_RETURN_IF_ERROR(model_builder.AddReshape(fc_out, {1, m, n}, y3));
    concat_indices.push_back(operand_indices.at(y3));
  }
  const int32_t concat_axis = 0;
  ADD_SCALAR_OPERAND(model_builder, concat_indices, concat_axis);
  const std::string joined = model_builder.GetUniqueName(node.name() + "/joined");
  const Shape joined_shape{a_batch, m, n};
  shaper.AddShape(joined, joined_shape);
  NEURON_RETURN_IF_ERROR(model_builder.AddOperation(
      NEURON_CONCATENATION, concat_indices, {joined},
      {quant ? OperandType(out_type, joined_shape, y_scale, y_zp) : OperandType(out_type, joined_shape)}));
  return model_builder.AddReshape(joined, out_shape, output);
}

void CreateMatMulOpBuilder(const std::string& op_type, OpBuilderRegistrations& op_registrations) {
  CreateSharedOpBuilderImpl<MatMulOpBuilder>(
      op_type, op_registrations,
      {
          "MatMul",
          "QLinearMatMul",
      });
}

}  // namespace neuron
}  // namespace onnxruntime
