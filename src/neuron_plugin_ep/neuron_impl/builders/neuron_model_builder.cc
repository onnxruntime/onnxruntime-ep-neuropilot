// neuron_model_builder.cc
// Plugin EP version – uses NeuronGraphContext instead of GraphViewer/NodeUnit.
//
// Key changes from original:
//  - Constructor: NeuronGraphContext& ctx instead of GraphViewer& graph_viewer
//  - No QDQ::GetAllNodeUnits, no NodeUnit
//  - PreprocessActivations: iterates ctx_.graph.node() directly
//  - RegisterInitializers: reads onnx::TensorProto raw bytes
//  - RegisterModelInputs / RegisterModelOutputs: use ctx_.graph.input/output()
//  - AddOperations: iterates ctx_.topo_order
//  - FindActivation: uses activation_output_map_ keyed on output name
//  - InlinedVector<T> → std::vector<T>
//  - Status → NeuronStatus
//  - ORT_MAKE_STATUS → NeuronStatus{false, MakeNeuronString(...)}

#include "neuron_model_builder.h"

#include <algorithm>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <onnx/onnx_pb.h>
#include <gsl/span>

#include "../neuron_types_internal.h"
#include "../neuron_graph_context.h"
#include "helper.h"
#include "onnx_ctx_model_helper.h"
#include "op_builder_factory.h"
#include "op_builder_helpers.h"
#include "shaper.h"
#include "../neuron_lib/neuron_implementation.h"
#include "../neuron_lib/neuron_wrapper_device.h"
#include "../neuron_lib/neuron_wrapper_model.h"
#include "../neuron_lib/neuron_wrapper_operand.h"

using namespace onnxruntime::neuron::wrapper;

#define MAX_OEM_OP_STRING_LEN 100

namespace onnxruntime {
namespace neuron {

// ---------------------------------------------------------------------------
// Constructor
// ---------------------------------------------------------------------------
ModelBuilder::ModelBuilder(const NeuronGraphContext& ctx,
                           const NeuronApi& neuron_handle,
                           NeuronRuntimeVersion neuron_version,
                           gsl::span<const wrapper::Device> neuron_target_devices,
                           wrapper::TargetDeviceOption target_device_option,
                           const std::string& neuron_optimization_string)
    : neuron_(neuron_handle),
      neuron_version_(neuron_version),
      ctx_(ctx),
      neuron_model_{std::make_unique<wrapper::Model>(neuron_handle)},
      shaper_{ctx},
      neuron_target_devices_(neuron_target_devices),
      target_device_option_(target_device_option),
      neuron_optimization_string_(neuron_optimization_string) {
}

// ---------------------------------------------------------------------------
// Scalar operand helpers
// ---------------------------------------------------------------------------
#define DEFINE_ADD_OPERAND_FROM_SCALAR(scalar_type, op_type)                           \
  NeuronStatus ModelBuilder::AddOperandFromScalar(scalar_type value, uint32_t& index) { \
    OperandType operandType(Type::op_type, std::vector<uint32_t>{});                   \
    NEURON_RETURN_IF_ERROR(AddNewNeuronOperand(operandType, index));                    \
    NEURON_RETURN_STATUS_ON_ERROR_WITH_NOTE(                                           \
        neuron_.NeuronModel_setOperandValue(                                           \
            neuron_model_->model_, index, &value, sizeof(value)),                      \
        "value: " + std::to_string(value));                                            \
    LOGS_NEURON(VERBOSE) << "Set Scalar Operand index: " << index << " value: " << value; \
    return NeuronStatus::OK();                                                         \
  }

DEFINE_ADD_OPERAND_FROM_SCALAR(bool, BOOL)
DEFINE_ADD_OPERAND_FROM_SCALAR(int32_t, INT32)
DEFINE_ADD_OPERAND_FROM_SCALAR(float, FLOAT32)
#undef DEFINE_ADD_OPERAND_FROM_SCALAR

static float HalfBitsToFloat(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1Fu, mant = h & 0x3FFu, bits;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {  // subnormal half: normalize
      exp = 127 - 15 + 1;
      while (!(mant & 0x400u)) { mant <<= 1; --exp; }
      bits = sign | (exp << 23) | ((mant & 0x3FFu) << 13);
    }
  } else if (exp == 31) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
  }
  float f;
  memcpy(&f, &bits, sizeof(f));
  return f;
}

// float -> IEEE half bits (round to nearest even; overflow gives inf, tiny values flush to 0).
static uint16_t FloatToHalfBits(float f) {
  uint32_t x;
  memcpy(&x, &f, sizeof(x));
  const uint32_t sign = (x >> 16) & 0x8000u;
  const int32_t exp = static_cast<int32_t>((x >> 23) & 0xFF) - 127 + 15;
  uint32_t mant = x & 0x7FFFFFu;
  if (((x >> 23) & 0xFF) == 0xFF) return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x200u : 0u));
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
  if (exp <= 0) {
    if (exp < -10) return static_cast<uint16_t>(sign);
    mant |= 0x800000u;
    const uint32_t shift = static_cast<uint32_t>(14 - exp);
    uint32_t half = mant >> shift;
    const uint32_t rem = mant & ((1u << shift) - 1u), mid = 1u << (shift - 1);
    if (rem > mid || (rem == mid && (half & 1u))) ++half;
    return static_cast<uint16_t>(sign | half);
  }
  uint32_t half = (static_cast<uint32_t>(exp) << 10) | (mant >> 13);
  const uint32_t rem = mant & 0x1FFFu;
  if (rem > 0x1000u || (rem == 0x1000u && (half & 1u))) ++half;
  return static_cast<uint16_t>(sign | half);
}

NeuronStatus ModelBuilder::AddOperandFromFloat16Scalar(float value, uint32_t& index) {
  OperandType operandType(Type::FLOAT16, std::vector<uint32_t>{});
  NEURON_RETURN_IF_ERROR(AddNewNeuronOperand(operandType, index));
  const uint16_t bits = FloatToHalfBits(value);
  NEURON_RETURN_STATUS_ON_ERROR_WITH_NOTE(
      neuron_.NeuronModel_setOperandValue(neuron_model_->model_, index, &bits, sizeof(bits)),
      "value: " + std::to_string(value));
  LOGS_NEURON(VERBOSE) << "Set FLOAT16 Scalar Operand index: " << index << " value: " << value;
  return NeuronStatus::OK();
}

// ---------------------------------------------------------------------------
// AddInitializerToSkip
// ---------------------------------------------------------------------------
void ModelBuilder::AddInputToSkip(const std::string& tensor_name) {
  skipped_inputs_.insert(tensor_name);
}

void ModelBuilder::AddInitializerToSkip(const std::string& tensor_name) {
  skipped_initializers_.insert(tensor_name);
  // Remember which node asked.  A builder only ever speaks for its *own* use of
  // the tensor, so the claim is provisional until PruneUnsafeInitializerSkips
  // confirms no other consumer still needs a real operand.
  if (skip_claim_node_ != nullptr) {
    initializer_skip_claims_[tensor_name].insert(skip_claim_node_);
  }
}

// ---------------------------------------------------------------------------
// ComposeNeuronModel – the main build pipeline
// ---------------------------------------------------------------------------
NeuronStatus ModelBuilder::ComposeNeuronModel() {
  NEURON_RETURN_STATUS_ON_ERROR(neuron_.NeuronModel_create(&neuron_model_->model_));
  const onnx::NodeProto* dla_node =
      (ctx_.graph.node_size() == 1 && IsValidDlaNode(ctx_.graph.node(0))) ? &ctx_.graph.node(0)
                                                                            : nullptr;
  if (dla_node) {
    // A cached network with host-computed inputs: restore their record.  The
    // seqlens input feeds only the host fill, so it is not a network input.
    NEURON_RETURN_IF_ERROR(ParseHostInputs(
        NeuronGraphContext::GetAttrString(*dla_node, NOTES, ""), host_inputs_, has_host_inputs_));
    if (has_host_inputs_) skipped_inputs_.insert(host_inputs_.seqlens);
  }
  PreprocessInitializers();
  PreprocessActivations();
  NEURON_RETURN_IF_ERROR(RegisterInitializers());
  NEURON_RETURN_IF_ERROR(RegisterModelInputs(/*add_new_operand*/ true));
  if (has_host_inputs_) NEURON_RETURN_IF_ERROR(RegisterRestoredSynthInputs());
  NEURON_RETURN_IF_ERROR(AddOperations());
  NEURON_RETURN_IF_ERROR(RegisterModelOutputs());
  if (dla_node) NEURON_RETURN_IF_ERROR(OrderIoLikeDlaNode(*dla_node));
  return NeuronStatus::OK();
}

// ---------------------------------------------------------------------------
// Host-computed (synth) inputs in EPContext models
//
// Record format (text, one item per line), stored in the EPContext "notes":
//   neuron_host_inputs v1
//   seqlens <name>
//   in r <name>                                       real input, network order
//   in s <name> <kind> <type> <scale> <zp> <rank> <dims...>   synth input
//   rotary <half> <count>
//   cos <count x 8-hex-digit IEEE-754 floats>
//   sin <count x 8-hex-digit IEEE-754 floats>
// Floats are written as their bit patterns so the round trip is exact.
// ---------------------------------------------------------------------------
namespace {
constexpr const char* kHostInputsTag = "neuron_host_inputs v1";

void WriteFloatBits(std::ostringstream& os, float f) {
  uint32_t u;
  std::memcpy(&u, &f, sizeof(u));
  os << std::hex << std::setw(8) << std::setfill('0') << u << std::dec << std::setfill(' ');
}

bool ReadFloatBits(std::istringstream& is, float& f) {
  std::string tok;
  if (!(is >> tok) || tok.size() != 8) return false;
  uint32_t u = static_cast<uint32_t>(std::stoul(tok, nullptr, 16));
  std::memcpy(&f, &u, sizeof(f));
  return true;
}

const neuron::wrapper::Model::SynthInput* FindSynth(const neuron::wrapper::Model& model,
                                                    const std::string& name) {
  for (const auto& si : model.GetSynthInputs())
    if (si.name == name) return &si;
  return nullptr;
}
}  // namespace

std::string ModelBuilder::SerializeHostInputs(const neuron::wrapper::Model& model) {
  if (model.GetSynthInputs().empty()) return {};
  std::ostringstream os;
  os << kHostInputsTag << "\n";
  os << "seqlens " << model.GetSeqlensInputName() << "\n";
  for (const auto& name : model.GetInputs()) {
    const auto* si = FindSynth(model, name);
    if (!si) {
      os << "in r " << name << "\n";
      continue;
    }
    const auto& t = model.GetInputType(name);
    os << "in s " << name << ' ' << static_cast<int>(si->kind) << ' '
       << static_cast<int32_t>(t.type) << ' ';
    WriteFloatBits(os, t.operandType.scale);
    os << ' ' << t.operandType.zeroPoint << ' ' << t.dimensions.size();
    for (auto d : t.dimensions) os << ' ' << d;
    os << "\n";
  }
  const auto& cos = model.GetRotaryCos();
  const auto& sin = model.GetRotarySin();
  os << "rotary " << model.GetRotaryHalf() << ' ' << cos.size() << "\n";
  os << "cos";
  for (float f : cos) { os << ' '; WriteFloatBits(os, f); }
  os << "\nsin";
  for (float f : sin) { os << ' '; WriteFloatBits(os, f); }
  os << "\n";
  return os.str();
}

std::vector<std::string> ModelBuilder::EpContextInputs(const neuron::wrapper::Model& model) {
  std::vector<std::string> names;
  for (const auto& name : model.GetInputs())
    if (!FindSynth(model, name)) names.push_back(name);
  const auto& seqlens = model.GetSeqlensInputName();
  if (!model.GetSynthInputs().empty() && !seqlens.empty() &&
      std::find(names.begin(), names.end(), seqlens) == names.end())
    names.push_back(seqlens);
  return names;
}

NeuronStatus ModelBuilder::ParseHostInputs(const std::string& notes, HostInputRecord& rec,
                                           bool& present) {
  present = false;
  rec = HostInputRecord{};
  const std::string tag = kHostInputsTag;
  if (notes.compare(0, tag.size(), tag) != 0) return NeuronStatus::OK();  // no record
  std::istringstream lines(notes);
  std::string line;
  std::getline(lines, line);  // tag
  size_t cos_count = 0;
  try {
    while (std::getline(lines, line)) {
      if (line.empty()) continue;
      std::istringstream is(line);
      std::string key;
      is >> key;
      if (key == "seqlens") {
        is >> rec.seqlens;
      } else if (key == "in") {
        std::string kind_tag;
        HostInputRecord::Entry e;
        is >> kind_tag >> e.name;
        e.synth = kind_tag == "s";
        if (e.synth) {
          size_t rank = 0;
          is >> e.kind >> e.type;
          NEURON_RETURN_IF_NOT(ReadFloatBits(is, e.scale), "host inputs: bad scale");
          is >> e.zero_point >> rank;
          e.dims.resize(rank);
          for (auto& d : e.dims) is >> d;
        }
        NEURON_RETURN_IF_NOT(!is.fail() && !e.name.empty(), "host inputs: bad input line");
        rec.network_inputs.push_back(std::move(e));
      } else if (key == "rotary") {
        is >> rec.rotary_half >> cos_count;
      } else if (key == "cos" || key == "sin") {
        auto& v = key == "cos" ? rec.rotary_cos : rec.rotary_sin;
        v.resize(cos_count);
        for (auto& f : v)
          NEURON_RETURN_IF_NOT(ReadFloatBits(is, f), "host inputs: bad rotary table");
      }
    }
  } catch (const std::exception& e) {
    return NeuronStatus{false, MakeNeuronString("host inputs: ", e.what())};
  }
  NEURON_RETURN_IF_NOT(!rec.seqlens.empty() && !rec.network_inputs.empty() &&
                           rec.rotary_cos.size() == cos_count &&
                           rec.rotary_sin.size() == cos_count,
                       "host inputs: incomplete record in EPContext notes");
  present = true;
  return NeuronStatus::OK();
}

std::vector<std::string> ModelBuilder::RestoredInputOrder(const onnx::NodeProto& node) const {
  if (!has_host_inputs_) return {node.input().begin(), node.input().end()};
  std::vector<std::string> names;
  for (const auto& e : host_inputs_.network_inputs) names.push_back(e.name);
  return names;
}

NeuronStatus ModelBuilder::RegisterRestoredSynthInputs() {
  for (const auto& e : host_inputs_.network_inputs) {
    if (!e.synth) continue;
    const neuron::wrapper::OperandType type(static_cast<neuron::wrapper::Type>(e.type), e.dims,
                                            e.scale, e.zero_point);
    uint32_t index = 0;
    NEURON_RETURN_IF_ERROR(AddSynthModelInput(
        e.name, type, static_cast<neuron::wrapper::Model::SynthInput::Kind>(e.kind), index));
  }
  SetSynthRotaryTables(host_inputs_.rotary_cos, host_inputs_.rotary_sin, host_inputs_.rotary_half);
  SetSynthSeqlensName(host_inputs_.seqlens);
  return NeuronStatus::OK();
}

// ---------------------------------------------------------------------------
// OrderIoLikeDlaNode
// A cached DLA is restored through one RESTORE operation, and Neuron binds the
// model's inputs and outputs to the DLA's by position.  The DLA was written
// with the EPContext node's order, but ORT's subgraph may list them in another
// order; with differently sized tensors that fails at execute time with
// NEURON_OUTPUT_INSUFFICIENT_SIZE (seen on Depth Anything 3).  Put both lists
// in the node's order.
// ---------------------------------------------------------------------------
NeuronStatus ModelBuilder::OrderIoLikeDlaNode(const onnx::NodeProto& node) {
  auto reorder = [this](const auto& node_names, std::vector<uint32_t>& index_vec,
                        std::vector<std::string>& model_names) -> NeuronStatus {
    std::vector<uint32_t> indices;
    std::vector<std::string> names;
    for (const std::string& name : node_names) {
      if (std::find(model_names.begin(), model_names.end(), name) == model_names.end())
        continue;  // not a model input/output (e.g. an initializer)
      indices.push_back(operand_indices_.at(name));
      names.push_back(name);
    }
    NEURON_RETURN_IF_NOT(indices.size() == index_vec.size(),
                         "OrderIoLikeDlaNode: EPContext node I/O does not match the model I/O");
    index_vec = std::move(indices);
    model_names = std::move(names);
    return NeuronStatus::OK();
  };
  NEURON_RETURN_IF_ERROR(reorder(RestoredInputOrder(node), input_index_vec_, neuron_model_->input_names_));
  NEURON_RETURN_IF_ERROR(reorder(node.output(), output_index_vec_, neuron_model_->output_names_));
  return NeuronStatus::OK();
}

// ---------------------------------------------------------------------------
// Alignment helper
// ---------------------------------------------------------------------------
constexpr size_t kDefaultByteAlignmentForNeuron = 16;
static size_t GetPaddedByteSize(size_t size) {
  return (size + kDefaultByteAlignmentForNeuron - 1) & ~(kDefaultByteAlignmentForNeuron - 1);
}

// ---------------------------------------------------------------------------
// PreprocessInitializers
// Calls each op builder's AddInitializersToSkip so that Q/DQ params that are
// folded into quantized operand types are not registered as standalone inputs.
// ---------------------------------------------------------------------------
void ModelBuilder::PreprocessInitializers() {
  const auto& op_builders = GetOpBuilders();
  for (const auto& node : ctx_.graph.node()) {
    const auto it = op_builders.find(node.op_type());
    if (it != op_builders.end()) {
      skip_claim_node_ = &node;
      it->second->AddInitializersToSkip(*this, node, ctx_);
    }
  }
  skip_claim_node_ = nullptr;
  PruneUnsafeInitializerSkips();
}

// ---------------------------------------------------------------------------
// PruneUnsafeInitializerSkips
//
// AddInitializerToSkip is keyed by tensor *name* and applies to the whole
// partition, but each builder only speaks for its own use of that tensor.  When
// ORT's constant folding + CSE collapse several identical scalars into a single
// initializer, one tensor can serve two incompatible roles at once, e.g.
//
//   Clip(x, -1, K)   K is the clip bound  → folded into NEURON_RELU1, no operand
//   Sub(K, v)        K is a real data input → must exist in operand_indices_
//
// Honouring Clip's skip in that case drops the operand Sub needs, and Sub's
// operand_indices_.at(K) throws std::out_of_range ("_Map_base::at") during
// compile.  So a skip is only safe when *every* node that consumes the tensor
// asked to skip it; otherwise the tensor is registered normally and the
// claiming builders simply do not reference the operand.
//
// Nodes absorbed into a QDQ group are not consumers: they are never built, so
// e.g. a quantized Conv weight reached via an absorbed DequantizeLinear stays
// skipped as intended.
// ---------------------------------------------------------------------------
void ModelBuilder::PruneUnsafeInitializerSkips() {
  if (skipped_initializers_.empty()) return;

  // tensor name → nodes that actually consume it and will be built
  std::unordered_map<std::string, std::vector<const onnx::NodeProto*>> consumers;
  for (int i = 0; i < ctx_.graph.node_size(); ++i) {
    if (ctx_.qdq_absorbed_node_indices.count(i)) continue;
    const auto& node = ctx_.graph.node(i);
    for (const auto& input : node.input()) {
      if (input.empty()) continue;
      if (!Contains(skipped_initializers_, input)) continue;
      auto& v = consumers[input];
      if (std::find(v.begin(), v.end(), &node) == v.end()) v.push_back(&node);
    }
  }

  for (const auto& [name, nodes] : consumers) {
    const auto claims_it = initializer_skip_claims_.find(name);
    for (const auto* node : nodes) {
      const bool claimed = claims_it != initializer_skip_claims_.end() &&
                           claims_it->second.count(node) != 0;
      if (claimed) continue;
      // This consumer expects a real operand — the skip cannot be honoured.
      LOGS_NEURON(VERBOSE)
          << "Initializer [" << name << "] was marked skipped, but node ["
          << node->name() << "] op_type [" << node->op_type()
          << "] consumes it as a real input; registering it as an operand";
      skipped_initializers_.erase(name);
      break;
    }
  }
}

// ---------------------------------------------------------------------------
// GetClipMinMax – read min/max from a Clip node (opset 6 attrs or opset 11+
// scalar initializer inputs).
// ---------------------------------------------------------------------------
static bool GetClipMinMax(const NeuronGraphContext& ctx,
                          const onnx::NodeProto& node,
                          float& min_val, float& max_val) {
  min_val = -std::numeric_limits<float>::max();
  max_val =  std::numeric_limits<float>::max();

  // Opset 11+: inputs[1] = min, inputs[2] = max (optional scalar initializers)
  if (node.input_size() >= 2 && !node.input(1).empty()) {
    const auto* t = ctx.GetInitializer(node.input(1));
    if (!t) return false;
    std::vector<float> v;
    if (!NeuronGraphContext::GetFloatData(*t, v).IsOK() || v.empty()) return false;
    min_val = v[0];
  } else {
    // Opset 6: attribute
    min_val = static_cast<float>(NeuronGraphContext::GetAttrFloat(node, "min", min_val));
  }

  if (node.input_size() >= 3 && !node.input(2).empty()) {
    const auto* t = ctx.GetInitializer(node.input(2));
    if (!t) return false;
    std::vector<float> v;
    if (!NeuronGraphContext::GetFloatData(*t, v).IsOK() || v.empty()) return false;
    max_val = v[0];
  } else {
    max_val = static_cast<float>(NeuronGraphContext::GetAttrFloat(node, "max", max_val));
  }
  return true;
}

// ---------------------------------------------------------------------------
// PreprocessActivations
// Detect Relu / Clip (Relu1, Relu6) nodes that can be fused with a preceding
// op.  Store the mapping from their *input* name to the fuse code.
// Only when the activation is the input's only consumer: fused, every other
// consumer would read the activated value.
// ---------------------------------------------------------------------------
void ModelBuilder::PreprocessActivations() {
  std::unordered_map<std::string, int> consumers;
  for (const auto& node : ctx_.graph.node())
    for (const auto& input : node.input()) ++consumers[input];

  for (const auto& node : ctx_.graph.node()) {
    const auto& op = node.op_type();
    if (node.input_size() >= 1 && consumers[node.input(0)] != 1) continue;
    if (op == "Relu") {
      // Map the input name so FindActivation can look it up
      if (node.input_size() >= 1)
        activation_output_map_[node.input(0)] = NEURON_FUSED_RELU;
    } else if (op == "Clip") {
      float min_val, max_val;
      if (!GetClipMinMax(ctx_, node, min_val, max_val)) continue;
      int32_t fuse_code = NEURON_FUSED_NONE;
      if (min_val == -1.0f && max_val == 1.0f)
        fuse_code = NEURON_FUSED_RELU1;
      else if (min_val == 0.0f && max_val == 6.0f)
        fuse_code = NEURON_FUSED_RELU6;
      else
        continue;
      if (node.input_size() >= 1)
        activation_output_map_[node.input(0)] = fuse_code;
    }
  }
}

// ---------------------------------------------------------------------------
// Helper: get raw bytes from a TensorProto
// ---------------------------------------------------------------------------
static std::vector<uint8_t> GetTensorRawBytes(const onnx::TensorProto& tensor) {
  if (!tensor.raw_data().empty()) {
    const auto& rd = tensor.raw_data();
    return std::vector<uint8_t>(
        reinterpret_cast<const uint8_t*>(rd.data()),
        reinterpret_cast<const uint8_t*>(rd.data()) + rd.size());
  }
  // Typed fields — convert to bytes
  switch (tensor.data_type()) {
    case onnx::TensorProto::FLOAT: {
      std::vector<uint8_t> buf(tensor.float_data_size() * sizeof(float));
      memcpy(buf.data(), tensor.float_data().data(), buf.size());
      return buf;
    }
    case onnx::TensorProto::INT32:
    case onnx::TensorProto::BOOL: {
      std::vector<uint8_t> buf(tensor.int32_data_size() * sizeof(int32_t));
      memcpy(buf.data(), tensor.int32_data().data(), buf.size());
      return buf;
    }
    case onnx::TensorProto::INT64: {
      std::vector<uint8_t> buf(tensor.int64_data_size() * sizeof(int64_t));
      memcpy(buf.data(), tensor.int64_data().data(), buf.size());
      return buf;
    }
    case onnx::TensorProto::DOUBLE: {
      std::vector<uint8_t> buf(tensor.double_data_size() * sizeof(double));
      memcpy(buf.data(), tensor.double_data().data(), buf.size());
      return buf;
    }
    case onnx::TensorProto::UINT64: {
      std::vector<uint8_t> buf(tensor.uint64_data_size() * sizeof(uint64_t));
      memcpy(buf.data(), tensor.uint64_data().data(), buf.size());
      return buf;
    }
    default:
      return {};
  }
}

// ---------------------------------------------------------------------------
// RegisterInitializers
// ---------------------------------------------------------------------------
NeuronStatus ModelBuilder::RegisterInitializers() {
  const auto& graph = ctx_.graph;

  // Pre-build a map: quantized-initializer-name → first DQ node consuming it.
  // Used below so that INT8/UINT8 initializers absorbed via DQ nodes get the
  // correct scale/ZP registered with the Neuron SDK instead of scale=0.
  std::unordered_map<std::string, const onnx::NodeProto*> init_dq_consumer;
  for (const auto& node : graph.node()) {
    if (node.op_type() == "DequantizeLinear" &&
        node.input_size() >= 2 && !node.input(0).empty() &&
        ctx_.IsInitializer(node.input(0))) {
      init_dq_consumer.emplace(node.input(0), &node);
    }
  }

  // First pass: collect index / size / padded_size for each initializer to add.
  struct InitEntry { uint32_t index; size_t size; size_t padded_size; };
  std::vector<InitEntry> entries;
  size_t sizeAll = 0;

  for (const auto& tensor : graph.initializer()) {
    const auto& name = tensor.name();
    if (Contains(skipped_initializers_, name)) continue;

    Shape shape;
    for (auto dim : tensor.dims()) shape.push_back(static_cast<uint32_t>(dim));
    // Neuron treats empty-shape as dynamic-rank; treat scalar as {1}
    if (shape.empty()) shape.push_back(1);
    shape = SqueezeLeadingUnitDims(std::move(shape));

    // Build OnnxDataTypeInfo from element type.
    // For INT8/UINT8/INT16 initializers consumed by an absorbed DQ node,
    // look up the DQ's scale/ZP so the Neuron operand gets a valid
    // quantized type (not TENSOR_QUANT8_SYMM with scale=0 which Neuron
    // rejects when the operand is later used in elementwise or conv ops).
    wrapper::OnnxDataTypeInfo type_info;
    type_info.onnx_data_type = tensor.data_type();
    const bool is_quantized_init =
        (tensor.data_type() == onnx::TensorProto::INT8  ||
         tensor.data_type() == onnx::TensorProto::UINT8 ||
         tensor.data_type() == onnx::TensorProto::INT16);
    if (is_quantized_init) {
      const auto dq_it = init_dq_consumer.find(name);
      if (dq_it != init_dq_consumer.end()) {
        const auto* dq = dq_it->second;
        float scale = 0.0f;
        if (ctx_.GetScalarFloat(dq->input(1), scale).IsOK()) {
          type_info.scales = {scale};
          int32_t zp = 0;
          if (dq->input_size() > 2 && !dq->input(2).empty())
            ctx_.GetScalarInt32(dq->input(2), zp);  // best-effort; stays 0 on fail
          type_info.zero_points = {zp};
        }
      }
    }
    OperandType operand_type = [&]() -> OperandType {
      try {
        return OperandType(type_info, shape);
      } catch (const std::exception& e) {
        throw std::runtime_error(
            std::string("RegisterInitializers: initializer '") + name +
            "' (dtype=" + std::to_string(type_info.onnx_data_type) + "): " + e.what());
      }
    }();
    shaper_.AddShape(name, shape);

    uint32_t index = 0;
    NEURON_RETURN_IF_ERROR(AddNewOperand(name, operand_type, index));
    const size_t size         = operand_type.GetOperandBlobByteSize();
    const size_t padded_size  = GetPaddedByteSize(size);
    sizeAll += padded_size;
    entries.push_back({index, size, padded_size});
  }

  if (entries.empty()) return NeuronStatus::OK();

  // Allocate shared memory for all initializers in one block.
  neuron_model_->mem_initializers_ =
      std::make_unique<wrapper::Model::NNMemory>(neuron_, "mem_initializers_", sizeAll);

  // Second pass: copy data into shared memory.
  size_t entry_idx = 0;
  size_t offset = 0;
  for (const auto& tensor : graph.initializer()) {
    const auto& name = tensor.name();
    if (Contains(skipped_initializers_, name)) continue;

    auto& e = entries[entry_idx++];
    std::vector<uint8_t> raw = GetTensorRawBytes(tensor);
    NEURON_RETURN_IF_NOT(!raw.empty() || e.size == 0,
                         "Empty raw bytes for initializer: ", name);

    uint8_t* dest = neuron_model_->mem_initializers_->GetDataPtr() + offset;
    if (!raw.empty()) {
      size_t copy_size = std::min(raw.size(), e.size);
      memcpy(dest, raw.data(), copy_size);
    }
    NEURON_RETURN_IF_ERROR(
        SetOperandValue(e.index, neuron_model_->mem_initializers_.get(), e.size, offset));
    offset += e.padded_size;
  }

  return NeuronStatus::OK();
}

// ---------------------------------------------------------------------------
// RegisterModelInputs
// ---------------------------------------------------------------------------
NeuronStatus ModelBuilder::RegisterModelInputs(bool add_new_operand) {
  // Build a map: quantized-tensor-name → DequantizeLinear node that consumes
  // it at input(0).  Used below to recover scale/ZP for quantized graph inputs
  // whose ONNX type proto carries no quantization annotation.
  std::unordered_map<std::string, const onnx::NodeProto*> dq_consumer;
  std::unordered_map<std::string, float> gqa_cache_scale;
  for (const auto& node : ctx_.graph.node()) {
    if (node.op_type() == "DequantizeLinear" &&
        node.input_size() >= 2 && !node.input(0).empty()) {
      dq_consumer.emplace(node.input(0), &node);
    }
    if (node.op_type() == "GroupQueryAttention" && node.input_size() >= 14) {
      float scale = 0.0f;
      if (!node.input(3).empty() && !node.input(12).empty() &&
          ctx_.GetScalarFloat(node.input(12), scale).IsOK()) {
        gqa_cache_scale.emplace(node.input(3), scale);
      }
      if (!node.input(4).empty() && !node.input(13).empty() &&
          ctx_.GetScalarFloat(node.input(13), scale).IsOK()) {
        gqa_cache_scale.emplace(node.input(4), scale);
      }
    }
  }

  for (const auto& input : ctx_.graph.input()) {
    const auto& name = input.name();

    // Skip initializers (they were handled in RegisterInitializers)
    if (ctx_.IsInitializer(name)) continue;

    if (Contains(skipped_inputs_, name)) continue;

    // Skip if already registered
    if (Contains(operands_, name)) continue;

    Shape shape = shaper_[name];
    if (shape.empty()) shape.push_back(1);

    const auto& type_proto = input.type();
    if (!type_proto.has_tensor_type() || !type_proto.tensor_type().has_elem_type()) {
      return NeuronStatus{false, MakeNeuronString(
          "Graph input '", name, "' has no element type")};
    }
    int32_t elem_type = type_proto.tensor_type().elem_type();

    wrapper::OnnxDataTypeInfo type_info;
    type_info.onnx_data_type = elem_type;

    // ONNX type protos for quantized tensors carry no scale/ZP.  If a
    // DequantizeLinear node consumes this input we can recover the correct
    // values from its constant initializer inputs so Neuron gets a valid
    // (non-zero) scale rather than the default 0, which causes SDK hangs.
    const bool is_quantized = (elem_type == onnx::TensorProto::UINT8  ||
                               elem_type == onnx::TensorProto::INT8   ||
                               elem_type == onnx::TensorProto::INT16);
    if (is_quantized) {
      const auto dq_it = dq_consumer.find(name);
      if (dq_it != dq_consumer.end()) {
        const onnx::NodeProto* dq = dq_it->second;
        float scale = 0.0f;
        if (ctx_.GetScalarFloat(dq->input(1), scale).IsOK()) {
          type_info.scales = {scale};
          int32_t zp = 0;
          if (dq->input_size() > 2 && !dq->input(2).empty())
            ctx_.GetScalarInt32(dq->input(2), zp);  // best-effort; zp stays 0 on failure
          type_info.zero_points = {zp};
        }
      } else if (const auto gqa_it = gqa_cache_scale.find(name);
                 gqa_it != gqa_cache_scale.end()) {
        type_info.scales = {gqa_it->second};
        type_info.zero_points = {0};
      }
    }

    OperandType operand_type = [&]() -> OperandType {
      try {
        return OperandType(type_info, shape);
      } catch (const std::exception& e) {
        throw std::runtime_error(
            std::string("RegisterModelInputs: graph input '") + name +
            "' (dtype=" + std::to_string(type_info.onnx_data_type) + "): " + e.what());
      }
    }();

    if (add_new_operand) {
      uint32_t index = 0;
      NEURON_RETURN_IF_ERROR(AddNewOperand(name, operand_type, index));
      input_index_vec_.push_back(index);
    }
    neuron_model_->AddInput(name, operand_type);
  }
  return NeuronStatus::OK();
}

// ---------------------------------------------------------------------------
// Synth model inputs (host-computed per-inference; GQA position machinery)
// ---------------------------------------------------------------------------
NeuronStatus ModelBuilder::AddSynthModelInput(
    const std::string& name,
    const neuron::wrapper::OperandType& operand_type,
    neuron::wrapper::Model::SynthInput::Kind kind,
    uint32_t& index) {
  if (Contains(operands_, name)) {
    index = operand_indices_.at(name);
    return NeuronStatus::OK();
  }
  NEURON_RETURN_IF_ERROR(AddNewOperand(name, operand_type, index));
  input_index_vec_.push_back(index);
  neuron_model_->AddInput(name, operand_type);
  neuron_model_->synth_inputs_.push_back(
      {name, kind, operand_type.GetOperandBlobByteSize()});
  LOGS_NEURON(VERBOSE) << "Added synth model input [" << name << "] kind " << kind;
  return NeuronStatus::OK();
}

void ModelBuilder::SetSynthRotaryTables(std::vector<float> cos_rows,
                                        std::vector<float> sin_rows, uint32_t half) {
  if (!neuron_model_->rotary_cos_.empty()) return;
  neuron_model_->rotary_cos_ = std::move(cos_rows);
  neuron_model_->rotary_sin_ = std::move(sin_rows);
  neuron_model_->rotary_half_ = half;
}

void ModelBuilder::SetSynthSeqlensName(const std::string& name) {
  if (neuron_model_->seqlens_input_name_.empty()) neuron_model_->seqlens_input_name_ = name;
}

// ---------------------------------------------------------------------------
// RegisterModelOutputs
// ---------------------------------------------------------------------------
NeuronStatus ModelBuilder::RegisterModelOutputs() {
  for (const auto& output : ctx_.graph.output()) {
    const auto& output_name = output.name();

    if (!Contains(operands_, output_name)) {
      return NeuronStatus{false, MakeNeuronString(
          "Output '", output_name, "' is not registered as Neuron Operand")};
    }

    // Scalar outputs have {1} shape in Neuron but {} in ONNX
    const auto& output_shape = shaper_[output_name];
    if (output_shape.empty() || (output_shape.size() == 1 && output_shape[0] == 1)) {
      // Check if ONNX type is truly scalar (no dims)
      const auto& type_proto = output.type();
      if (type_proto.has_tensor_type() && type_proto.tensor_type().has_shape()) {
        if (type_proto.tensor_type().shape().dim_size() == 0) {
          neuron_model_->AddScalarOutput(output_name);
        }
      }
    }

    output_index_vec_.push_back(operand_indices_[output_name]);
    neuron_model_->AddOutput(output_name, output_name,
                             operand_types_.at(output_name));

    // Outputs squeezed, must be reported to ORT at their
    // original ONNX rank, we record that rank here.
    const auto& out_type_proto = output.type();
    if (out_type_proto.has_tensor_type() && out_type_proto.tensor_type().has_shape()) {
      neuron_model_->SetOrtOutputRank(
          output_name,
          static_cast<size_t>(out_type_proto.tensor_type().shape().dim_size()));
    }
  }
  return NeuronStatus::OK();
}

// ---------------------------------------------------------------------------
// AddQDQOperandAlias
//
// Called instead of adding a NEURON_DEQUANTIZE / NEURON_QUANTIZE operation
// when a DQ or Q node is absorbed into a QDQ group.
//
// For an absorbed DequantizeLinear:
//   dq.input(0)  → quantized activation (already registered as QUANT8 operand)
//   dq.output(0) → must alias to the same Neuron operand index, so the target
//                  Op sees a QUANT8 input instead of a FLOAT32 dequantized one.
//
// For an absorbed QuantizeLinear:
//   The target Op's output was already registered as QUANT8 by the target Op's
//   own AddToModelBuilder (which reads QDQ params from ctx_.qdq_groups).
//   q.output(0) must alias to that same operand index.
// ---------------------------------------------------------------------------
NeuronStatus ModelBuilder::AddQDQOperandAlias(const onnx::NodeProto& dq_or_q_node) {
  const bool is_dq = (dq_or_q_node.op_type() == "DequantizeLinear");

  // Source name: the operand that already exists in operand_indices_.
  //   DQ: input(0) is the quantized tensor registered as a graph input.
  //   Q:  input(0) is the target Op's output, registered by that Op's builder.
  const std::string& src_name = is_dq ? dq_or_q_node.input(0)
                                       : dq_or_q_node.input(0);
  // Destination name: the name we need to map to the same operand index.
  //   DQ: output(0) is what the target Op's input(j) refers to.
  //   Q:  output(0) is what ORT reports as the fused node's output.
  if (dq_or_q_node.output_size() == 0 || dq_or_q_node.output(0).empty())
    return NeuronStatus::OK();  // nothing to alias
  const std::string& dst_name = dq_or_q_node.output(0);

  // Look up the existing operand index for the source.
  const auto src_it = operand_indices_.find(src_name);
  if (src_it == operand_indices_.end()) {
    // Soft-fail: the source is a weight initializer that was intentionally
    // skipped by the downstream op builder (e.g., Conv's AddInitializersToSkip).
    // The op builder will register the weight operand directly with the correct
    // quantized type and layout.  No alias is needed here.
    LOGS_NEURON(VERBOSE) << "QDQ alias: skipping alias for '" << dst_name
                         << "' — source '" << src_name
                         << "' not registered (handled by downstream op builder)";
    return NeuronStatus::OK();
  }

  // TODO: proper QuantizeLinear support. Emit a real NEURON_QUANTIZE instead.
  if (!is_dq) {
    const auto src_type_it = operand_types_.find(src_name);
    if (src_type_it != operand_types_.end() &&
        (src_type_it->second.type == Type::TENSOR_FLOAT32 ||
         src_type_it->second.type == Type::TENSOR_FLOAT16)) {
      float scale = 0.0f;
      int32_t zp = 0;
      NEURON_RETURN_IF_ERROR(ctx_.GetScalarFloat(dq_or_q_node.input(1), scale));
      if (dq_or_q_node.input_size() > 2 && !dq_or_q_node.input(2).empty()) {
        NEURON_RETURN_IF_ERROR(ctx_.GetScalarInt32(dq_or_q_node.input(2), zp));
      }
      int32_t onnx_dtype = ctx_.GetElementType(dst_name);
      if (onnx_dtype == 0) onnx_dtype = onnx::TensorProto::UINT8;
      wrapper::OnnxDataTypeInfo info;
      info.onnx_data_type = onnx_dtype;
      info.scales         = {scale};
      info.zero_points    = {zp};
      shaper_.AddShape(dst_name, shaper_[src_name]);
      LOGS_NEURON(VERBOSE) << "QDQ alias: source '" << src_name
                           << "' is float; emitting NEURON_QUANTIZE for '"
                           << dst_name << "'";
      return AddQuantizeLinear(src_name, info, dst_name);
    }
  }

  // Register the alias — must mirror all three tracking structures that
  // RegisterOperand() populates, so that RegisterModelOutputs()'s
  // Contains(operands_, name) check succeeds when a Q output is a graph output.
  operand_indices_[dst_name] = src_it->second;
  operands_.insert(dst_name);

  // Copy the OperandType entry so downstream builders that look up
  // operand_types_.at(dst_name) get the correct (quantized) type.
  const auto type_it = operand_types_.find(src_name);
  if (type_it != operand_types_.end()) {
    operand_types_.insert_or_assign(dst_name, type_it->second);
  }

  LOGS_NEURON(VERBOSE) << "QDQ alias: '" << dst_name << "' → operand #"
                       << src_it->second << " ('" << src_name << "')";
  return NeuronStatus::OK();
}

// ---------------------------------------------------------------------------
// AddOperations
// ---------------------------------------------------------------------------
NeuronStatus ModelBuilder::AddOperations() {
  const auto& op_builders = GetOpBuilders();
  for (int node_idx : ctx_.topo_order) {
    const auto& node = ctx_.graph.node(node_idx);

    // ── Skip DQ/Q nodes absorbed into QDQ groups ──────────────────────────
    // Instead of emitting a NEURON_DEQUANTIZE / NEURON_QUANTIZE operation,
    // register an operand alias so downstream ops see the quantized tensor
    // directly.  The Neuron SDK will then operate on quantized data natively.
    if (ctx_.qdq_absorbed_node_indices.count(node_idx)) {
      LOGS_NEURON(VERBOSE) << "QDQ: absorbing [" << node.op_type()
                           << "] node " << node_idx << " into adjacent QDQ group";
      NEURON_RETURN_IF_ERROR(AddQDQOperandAlias(node));
      continue;
    }

    LOGS_NEURON(VERBOSE) << "Adding node [" << node_idx << "] op_type: ["
                         << node.op_type() << "]";

    // the Neuron operations added below belong to this node
    current_node_index_ = node_idx;

    const auto it = op_builders.find(node.op_type());
    if (it != op_builders.end()) {
      NEURON_RETURN_IF_ERROR(it->second->AddToModelBuilder(*this, node, ctx_));
    } else if (node.op_type() == EP_CONTEXT_OP) {
      NEURON_RETURN_IF_ERROR(AddDlaOperation(node, ctx_));
    } else {
      return NeuronStatus{false, MakeNeuronString(
          "Node op_type [", node.op_type(), "] is not supported")};
    }
  }
  return NeuronStatus::OK();
}

// ---------------------------------------------------------------------------
// AddOperation
// ---------------------------------------------------------------------------
NeuronStatus ModelBuilder::AddOperation(int op,
                                         const std::vector<uint32_t>& input_indices,
                                         const std::vector<std::string>& output_names,
                                         const std::vector<OperandType>& output_types) {
  std::vector<uint32_t> output_indices;
  output_indices.reserve(output_types.size());
  for (size_t i = 0; i < output_types.size(); i++) {
    uint32_t index = 0;
    NEURON_RETURN_IF_ERROR(AddNewOperand(output_names[i], output_types[i], index));
    output_indices.push_back(index);
  }

  NEURON_RETURN_STATUS_ON_ERROR_WITH_NOTE(
      neuron_.NeuronModel_addOperation(
          neuron_model_->model_,
          static_cast<NeuronOperationType>(op),
          static_cast<uint32_t>(input_indices.size()),
          input_indices.data(),
          static_cast<uint32_t>(output_indices.size()),
          output_indices.data()),
      "op = " + std::to_string(op));

  num_neuron_ops_++;
  neuron_op_node_.push_back(current_node_index_);
  LOGS_NEURON(VERBOSE) << "Added Neuron Operation [" << NeuronOperationTypeToStr(op) << "]"
                       << " inputs: " << Shape2String(input_indices)
                       << " outputs: " << Shape2String(output_indices);
  return NeuronStatus::OK();
}

// ---------------------------------------------------------------------------
// AddNewOperand + AddNewNeuronOperand + RegisterOperand
// ---------------------------------------------------------------------------
NeuronStatus ModelBuilder::AddNewOperand(const std::string& name,
                                          const OperandType& operand_type,
                                          uint32_t& index) {
  LOGS_NEURON(VERBOSE) << "operand name: " << name;
  NEURON_RETURN_IF_ERROR(AddNewNeuronOperand(operand_type, index));
  RegisterOperand(name, index, operand_type);
  return NeuronStatus::OK();
}

NeuronStatus ModelBuilder::AddNewNeuronOperand(const OperandType& operand_type, uint32_t& index) {
  NEURON_RETURN_STATUS_ON_ERROR(
      neuron_.NeuronModel_addOperand(neuron_model_->model_, &operand_type.operandType));
  index = next_index_++;

  if (operand_type.channelQuant) {
    if (!GreaterEqualVersion(neuron_version_, {5, 1, 0})) {
      return NeuronStatus{false, MakeNeuronString(
          "Per-channel quant requires Neuron >= 5.1.0, current: ",
          GetNeuronVersionDescription(neuron_version_))};
    }
    NEURON_RETURN_STATUS_ON_ERROR(neuron_.NeuronModel_setOperandSymmPerChannelQuantParams(
        neuron_model_->model_, index, &operand_type.channelQuant->params));
  } else if (operand_type.asymmChannelQuant) {
    if (!GreaterEqualVersion(neuron_version_, {6, 0, 0})) {
      return NeuronStatus{false, MakeNeuronString(
          "Asymm per-channel quant requires Neuron >= 6.0.0, current: ",
          GetNeuronVersionDescription(neuron_version_))};
    }
    NEURON_RETURN_STATUS_ON_ERROR(neuron_.NeuronModel_setOperandPerChannelQuantParams(
        neuron_model_->model_, index, &operand_type.asymmChannelQuant->params));
  }
  const std::string type_str = NeuronOperandTypeToStr(static_cast<int>(operand_type.type));
  LOGS_NEURON(VERBOSE) << "Added Operand type: " << type_str
                       << " shape: " << Shape2String(operand_type.dimensions)
                       << " scale: " << operand_type.operandType.scale
                       << " zp: " << operand_type.operandType.zeroPoint
                       << " index: " << index;
  // A quantized operand with scale 0 is invalid — the hardware compiler rejects
  // it (MDLA "shift exceeds range").  Surface it loudly with the operand index
  // so the offending tensor can be traced back to its registration path.
  if (operand_type.operandType.scale == 0.0f &&
      type_str.find("QUANT") != std::string::npos && !operand_type.channelQuant &&
      !operand_type.asymmChannelQuant) {
    LOGS_NEURON(WARNING) << "Quantized operand index " << index << " (" << type_str
                         << ") registered with scale 0 — invalid; the hardware "
                            "compiler will reject it";
  }
  return NeuronStatus::OK();
}

void ModelBuilder::RegisterOperand(const std::string& name, uint32_t index,
                                    const OperandType& operand_type) {
  operand_indices_[name] = index;
  operand_types_.emplace(name, operand_type);
  operands_.insert(name);
}

// ---------------------------------------------------------------------------
// SetOperandValue
// ---------------------------------------------------------------------------
NeuronStatus ModelBuilder::SetOperandValue(uint32_t index,
                                            wrapper::Model::NNMemory* memory,
                                            size_t size, size_t offset) {
  NEURON_RETURN_STATUS_ON_ERROR(
      neuron_.NeuronModel_setOperandValue(
          neuron_model_->model_, index,
          memory->GetDataPtr() + offset,
          size));
  return NeuronStatus::OK();
}

// ---------------------------------------------------------------------------
// AddOperandFromPersistMemoryBuffer
// ---------------------------------------------------------------------------
NeuronStatus ModelBuilder::AddOperandFromPersistMemoryBuffer(
    const std::string& name, const void* buffer,
    const wrapper::OperandType& operand_type) {
  uint32_t index = 0;
  NEURON_RETURN_IF_ERROR(AddNewOperand(name, operand_type, index));
  const size_t size = operand_type.GetOperandBlobByteSize();

  if (size < NEURON_MAX_SIZE_OF_IMMEDIATELY_COPIED_VALUES) {
    NEURON_RETURN_STATUS_ON_ERROR(
        neuron_.NeuronModel_setOperandValue(neuron_model_->model_, index, buffer, size));
  } else {
    const size_t padded_size = GetPaddedByteSize(size);
    auto persist_buffer = std::make_unique<wrapper::Model::NNMemory>(neuron_, name.c_str(), padded_size);
    memcpy(persist_buffer->GetDataPtr(), buffer, size);
    NEURON_RETURN_IF_ERROR(SetOperandValue(index, persist_buffer.get(), size, 0));
    neuron_model_->mem_persist_buffers_.push_back(std::move(persist_buffer));
  }
  return NeuronStatus::OK();
}

// ---------------------------------------------------------------------------
// AddOperandFromPersistMemoryBufferWithNewLayout
// ---------------------------------------------------------------------------
NeuronStatus ModelBuilder::AddOperandFromPersistMemoryBufferWithNewLayout(
    const std::string& name, const void* buffer,
    const wrapper::OperandType& operand_type,
    ModelBuilder::DataLayout new_layout) {
  if (new_layout == ModelBuilder::DataLayout::NO_CHANGE)
    return AddOperandFromPersistMemoryBuffer(name, buffer, operand_type);

  if (operand_type.dimensions.size() != 4)
    return NeuronStatus{false, MakeNeuronString(
        "Can't transpose initializer of shape [",
        Shape2String(operand_type.dimensions), "] to new layout")};

  Shape permutation;
  if (new_layout == ModelBuilder::DataLayout::L_0231)
    permutation = {0, 2, 3, 1};
  else if (new_layout == ModelBuilder::DataLayout::L_1230)
    permutation = {1, 2, 3, 0};
  else
    return NeuronStatus{false, MakeNeuronString("Unknown layout: ", static_cast<int>(new_layout))};

  auto do_transpose = [&](auto type_tag) {
    using T = decltype(type_tag);
    Shape new_shape;
    std::vector<T> new_buffer =
        op_builder_helpers::TransposeToNewBuffer<T>(
            buffer,
            operand_type.GetOperandBlobByteSize(),
            operand_type.dimensions,
            permutation,
            new_shape);
    wrapper::OperandType new_op_type = operand_type;
    new_op_type.SetDimensions(new_shape);

    auto channel_quant = new_op_type.channelQuant;
    auto asymm_quant   = new_op_type.asymmChannelQuant;
    if (channel_quant.has_value()) {
      auto qv = channel_quant.value();
      auto it = std::find(permutation.begin(), permutation.end(), qv.params.channelDim);
      qv.params.channelDim = static_cast<uint32_t>(std::distance(permutation.begin(), it));
      channel_quant = qv;
    }
    if (asymm_quant.has_value()) {
      auto qv = asymm_quant.value();
      auto it = std::find(permutation.begin(), permutation.end(), qv.params.channelDim);
      qv.params.channelDim = static_cast<uint32_t>(std::distance(permutation.begin(), it));
      asymm_quant = qv;
    }
    new_op_type.SetNeuronOperandType(new_op_type.operandType, channel_quant, asymm_quant);
    return AddOperandFromPersistMemoryBuffer(name, new_buffer.data(), new_op_type);
  };

  switch (operand_type.GetElementByteSize()) {
    case 8: return do_transpose(int64_t{});
    case 4: return do_transpose(int32_t{});
    case 2: return do_transpose(int16_t{});
    case 1: return do_transpose(int8_t{});
    default:
      return NeuronStatus{false, MakeNeuronString(
          "Can't transpose operand of type [",
          NeuronOperandTypeToStr(operand_type.operandType.type), "]")};
  }
}

// ---------------------------------------------------------------------------
// AddOperandFromConstantInitializer (plugin EP version)
// Takes the initializer directly from ctx instead of going through NodeUnit.
// ---------------------------------------------------------------------------
NeuronStatus ModelBuilder::AddOperandFromConstantInitializer(
    const onnx::NodeProto& node,
    const NeuronGraphContext& ctx,
    int input_index,
    bool dequantize_to_float32,
    ModelBuilder::DataLayout new_layout,
    const std::string& new_operand_name) {

  NEURON_RETURN_IF_NOT(input_index < node.input_size(),
                       "AddOperandFromConstantInitializer: input index out of range");
  const auto& initializer_name = node.input(input_index);
  const auto* initializer = ctx.GetInitializer(initializer_name);

  // For QDQ ops (e.g., Conv with a DQ-wrapped weight), the input at input_index
  // may be a DQ output, not a direct initializer.  Trace through the DQ producer
  // to find the actual quantized weight initializer and read its scale/ZP.
  const onnx::NodeProto* dq_producer = nullptr;
  if (!initializer) {
    dq_producer = ctx.GetProducer(initializer_name);
    if (dq_producer && dq_producer->op_type() == "DequantizeLinear" &&
        dq_producer->input_size() > 0) {
      initializer = ctx.GetInitializer(dq_producer->input(0));
    }
  }

  NEURON_RETURN_IF_NOT(initializer != nullptr,
                       "AddOperandFromConstantInitializer: '", initializer_name,
                       "' is not an initializer");

  Shape shape;
  for (auto dim : initializer->dims()) shape.push_back(static_cast<uint32_t>(dim));
  if (shape.empty()) shape.push_back(1);
  shape = SqueezeLeadingUnitDims(std::move(shape));
  shaper_.AddShape(initializer_name, shape);

  wrapper::OnnxDataTypeInfo type_info;
  type_info.onnx_data_type = initializer->data_type();

  // If we traced through a DQ node, populate scale/ZP so OperandType gets the
  // correct quantized type (not scale=0 QUANT8_SYMM).
  if (dq_producer) {
    QuantParamTensor qp;
    if (ReadQuantParam(*dq_producer, ctx, qp)) {
      if (qp.IsPerChannel()) {
        type_info.scales      = qp.per_channel_scales;
        type_info.zero_points = qp.per_channel_zero_points;
        type_info.channel_dim = qp.axis;
      } else {
        type_info.scales      = {qp.scale};
        type_info.zero_points = {qp.zero_point};
      }
    }
  }

  if (!dequantize_to_float32 ||
      type_info.onnx_data_type == onnx::TensorProto::FLOAT) {
    std::vector<uint8_t> raw = GetTensorRawBytes(*initializer);
    const OperandType op_type(type_info, shape);
    return AddOperandFromPersistMemoryBufferWithNewLayout(
        new_operand_name, raw.data(), op_type, new_layout);
  }

  // Dequantize to float32
  OperandType float_op_type(Type::TENSOR_FLOAT32, shape);
  std::vector<float> float_buffer;
  using op_builder_helpers::DequantizeInitializerToBuffer;
  std::optional<int64_t> axis = type_info.scales.size() > 1 ? type_info.channel_dim : std::nullopt;
  switch (type_info.onnx_data_type) {
    case onnx::TensorProto::INT8:
      NEURON_RETURN_IF_ERROR(DequantizeInitializerToBuffer<int8_t>(
          *initializer, type_info.scales, type_info.zero_points, axis, float_buffer));
      break;
    case onnx::TensorProto::UINT8:
      NEURON_RETURN_IF_ERROR(DequantizeInitializerToBuffer<uint8_t>(
          *initializer, type_info.scales, type_info.zero_points, axis, float_buffer));
      break;
    case onnx::TensorProto::INT16:
      NEURON_RETURN_IF_ERROR(DequantizeInitializerToBuffer<int16_t>(
          *initializer, type_info.scales, type_info.zero_points, axis, float_buffer));
      break;
    case onnx::TensorProto::INT32:
      NEURON_RETURN_IF_ERROR(DequantizeInitializerToBuffer<int32_t>(
          *initializer, type_info.scales, type_info.zero_points, axis, float_buffer));
      break;
    case onnx::TensorProto::FLOAT16: {
      // Not quantized: just widen the half-precision values to float32.
      const std::vector<uint8_t> raw = GetTensorRawBytes(*initializer);
      const size_t n = raw.size() / sizeof(uint16_t);
      float_buffer.resize(n);
      for (size_t i = 0; i < n; ++i) {
        uint16_t h;
        memcpy(&h, raw.data() + i * sizeof(h), sizeof(h));
        float_buffer[i] = HalfBitsToFloat(h);
      }
      break;
    }
    default:
      return NeuronStatus{false, MakeNeuronString(
          "Cannot dequantize initializer of type: ",
          GetTensorProtoDataTypeStr(type_info.onnx_data_type))};
  }
  return AddOperandFromPersistMemoryBufferWithNewLayout(
      new_operand_name, float_buffer.data(), float_op_type, new_layout);
}

// ---------------------------------------------------------------------------
// FindActivation
// Returns a fuse code (NEURON_FUSED_RELU etc.) if the single output of `node`
// feeds directly into a fusable activation.
// ---------------------------------------------------------------------------
int32_t ModelBuilder::FindActivation(const onnx::NodeProto& node,
                                      const NeuronGraphContext& /*ctx*/) {
  if (node.output_size() != 1) return NEURON_FUSED_NONE;

  const auto& output_name = node.output(0);

  // If this output is a graph output, can't fuse
  for (const auto& gout : ctx_.graph.output()) {
    if (gout.name() == output_name) return NEURON_FUSED_NONE;
  }

  auto it = activation_output_map_.find(output_name);
  if (it == activation_output_map_.end()) return NEURON_FUSED_NONE;

  // Mark the output as fused so the activation op builder can skip adding the op
  const int32_t fuse_code = it->second;
  fused_activations_.insert(output_name);
  LOGS_NEURON(VERBOSE) << "Node [" << node.name() << "] op [" << node.op_type()
                       << "] fused activation on output [" << output_name << "]";
  return fuse_code;
}

// ---------------------------------------------------------------------------
// Composite helpers: Reshape, ExpandDims, Cast, Mul, Quantize, Dequantize
// ---------------------------------------------------------------------------
NeuronStatus ModelBuilder::AddReshape(const std::string& input,
                                       const Shape& new_shape,
                                       const std::string& output) {
  LOGS_NEURON(VERBOSE) << "AddReshape " << input << " → " << Shape2String(new_shape);
  const std::string shape_name = GetUniqueName(input + "/new_shape");
  std::vector<int32_t> shape_i32;
  shape_i32.reserve(new_shape.size());
  std::transform(new_shape.begin(), new_shape.end(), std::back_inserter(shape_i32),
                 [](uint32_t d) { return narrow<int32_t>(d); });
  return op_builder_helpers::AddNeuronReshape(*this, input, shape_name, shape_i32, output);
}

NeuronStatus ModelBuilder::AddExpandDims(const std::string& input,
                                          int32_t index_to_insert,
                                          const std::string& output) {
  auto output_shape = GetShaper()[input];
  output_shape.insert(output_shape.begin() + index_to_insert, 1);
  auto output_operand = GetOperandTypes().at(input);
  output_operand.SetDimensions(output_shape);
  std::vector<uint32_t> input_indices = {GetOperandIndices().at(input)};
  NEURON_RETURN_IF_ERROR(op_builder_helpers::AddScalarOperand(*this, input_indices, index_to_insert));
  return AddOperation(NEURON_EXPAND_DIMS, input_indices, {output}, {output_operand});
}

NeuronStatus ModelBuilder::AddCast(const std::string& input,
                                    wrapper::OperandType target_type,
                                    const std::string& output) {
  std::vector<uint32_t> input_indices = {GetOperandIndices().at(input)};
  return AddOperation(NEURON_CAST, input_indices, {output}, {target_type});
}

NeuronStatus ModelBuilder::AddMul(const std::string& input, float value,
                                   const std::string& output) {
  int32_t fuse_code = NEURON_FUSED_NONE;
  const std::string mul_value_name = GetUniqueName(input + "/mul_value");
  const OperandType& input_type = GetOperandTypes().at(input);
  OperandType value_type(input_type.type, {1});
  NEURON_RETURN_IF_ERROR(AddOperandFromPersistMemoryBuffer(mul_value_name, &value, value_type));
  std::vector<uint32_t> input_indices = {
      GetOperandIndices().at(input), GetOperandIndices().at(mul_value_name)};
  NEURON_RETURN_IF_ERROR(op_builder_helpers::AddScalarOperand(*this, input_indices, fuse_code));
  return AddOperation(NEURON_MUL, input_indices, {output}, {input_type});
}

NeuronStatus ModelBuilder::AddQuantizeLinear(const std::string& input,
                                              const wrapper::OnnxDataTypeInfo& output_type_info,
                                              const std::string& output) {
  NEURON_RETURN_IF_NOT(output_type_info.scales.size() == 1,
                       "QuantizeLinear per-channel quant not supported");
  const OperandType output_op_type(output_type_info, shaper_[output]);
  std::vector<uint32_t> input_indices = {GetOperandIndices().at(input)};
  return AddOperation(NEURON_QUANTIZE, input_indices, {output}, {output_op_type});
}

NeuronStatus ModelBuilder::AddDequantizeLinear(const std::string& input,
                                                const wrapper::OnnxDataTypeInfo& input_type_info,
                                                const std::string& output) {
  NEURON_RETURN_IF_NOT(input_type_info.scales.size() == 1,
                       "DequantizeLinear per-channel quant not supported");
  NEURON_RETURN_IF_ERROR(op_builder_helpers::IsValidInputQuantizedType(
      *this, input, input_type_info.scales[0], input_type_info.zero_points[0]));
  OperandType output_op_type(Type::TENSOR_FLOAT32, shaper_[output]);
  if (input_type_info.onnx_data_type != onnx::TensorProto::INT32) {
    std::vector<uint32_t> input_indices = {GetOperandIndices().at(input)};
    return AddOperation(NEURON_DEQUANTIZE, input_indices, {output}, {output_op_type});
  } else {
    const std::string cast_out = GetUniqueName(input + "/cast");
    NEURON_RETURN_IF_ERROR(AddCast(input, output_op_type, cast_out));
    return AddMul(cast_out, input_type_info.scales[0], output);
  }
}

// ---------------------------------------------------------------------------
// Extension / OEM / DLA helpers
// ---------------------------------------------------------------------------
NeuronStatus ModelBuilder::GetExtensionGeneralOperationType(NeuronOperationType* type) {
  NeuronOperationType operation_type = NEURON_OEM_OPERATION;
  if (neuron_.SupportsExtensionOps()) {
    NEURON_RETURN_STATUS_ON_ERROR_WITH_NOTE(
        neuron_.NeuronModel_getExtensionOperationType(
            neuron_model_->model_,
            kExtensionGeneralOpration,
            ADAPTER_EXTENSION_GENERAL_OPERATION_TYPE,
            &operation_type),
        "getting extension operation type");
  }
  *type = static_cast<NeuronOperationType>(operation_type);
  return NeuronStatus::OK();
}

NeuronStatus ModelBuilder::AddScalarExtensionOperand(const std::string& operand_name,
                                                      const uint8_t* value,
                                                      uint32_t length,
                                                      uint32_t& operand_index) {
  int32_t operand_type;
  NEURON_RETURN_STATUS_ON_ERROR_WITH_NOTE(
      neuron_.NeuronModel_getExtensionOperandType(
          neuron_model_->model_, kExtensionGeneralOpration,
          ADAPTER_EXTENSION_GENERAL_OPERAND_ARGSTRING, &operand_type),
      "getting extension operand type");

  NeuronOperandType operand_ext_type;
  operand_ext_type.type = operand_type;
  operand_ext_type.scale = 0.0f;
  operand_ext_type.zeroPoint = 0;
  operand_ext_type.dimensionCount = 1;
  uint32_t dims[1] = {length};
  operand_ext_type.dimensions = dims;

  OperandType ext_op_type(operand_ext_type);
  NEURON_RETURN_IF_ERROR(AddNewOperand(operand_name, ext_op_type, operand_index));
  NEURON_RETURN_STATUS_ON_ERROR_WITH_NOTE(
      neuron_.NeuronModel_setOperandValue(
          neuron_model_->model_, operand_index, value, length),
      "setting extension operand value");
  return NeuronStatus::OK();
}

/*
 * Pack a C-string into the OEM scalar operand encoding:
 *  [1B typeLen | N bytes type | 4B dataLen | N bytes data]
 */
// OemOperandValue is defined in neuron_model_builder.h
static int EncodeOperandValue(OemOperandValue* op, uint8_t* output) {
  if (!output) return -1;
  size_t pos = 0;
  output[pos++] = op->typeLen;
  memcpy(output + pos, op->type, op->typeLen); pos += op->typeLen;
  uint32_t* len = reinterpret_cast<uint32_t*>(&output[pos]); *len = op->dataLen; pos += 4;
  memcpy(output + pos, op->data, op->dataLen);
  return 0;
}
static size_t PackOemScalarString(const char* str, std::unique_ptr<uint8_t[]>& out) {
  if (!str) return 0;
  uint8_t type[] = {'s','t','r','i','n','g'};
  OemOperandValue ov;
  ov.typeLen = sizeof(type); ov.type = type;
  ov.dataLen = static_cast<uint32_t>(strlen(str));
  if (ov.dataLen > MAX_OEM_OP_STRING_LEN) return 0;
  std::vector<uint8_t> buf(ov.dataLen);
  ov.data = buf.data();
  memcpy(ov.data, str, ov.dataLen);
  size_t out_len = ov.typeLen + ov.dataLen + sizeof(size_t) * 2;
  out = std::make_unique<uint8_t[]>(out_len);
  if (EncodeOperandValue(&ov, out.get()) != 0) return 0;
  return out_len;
}

NeuronStatus ModelBuilder::AddCustomNameStringOperand(const std::string& custom_op_name,
                                                       const std::string& operand_name,
                                                       uint32_t& index) {
  std::unique_ptr<uint8_t[]> oem_scalar;
  uint32_t oem_size = static_cast<uint32_t>(
      PackOemScalarString(custom_op_name.c_str(), oem_scalar));
  if (oem_scalar && oem_size > 0)
    NEURON_RETURN_IF_ERROR(AddScalarExtensionOperand(operand_name, oem_scalar.get(), oem_size, index));
  return NeuronStatus::OK();
}

NeuronStatus ModelBuilder::AddDLaOperand(const onnx::NodeProto& node,
                                          const NeuronGraphContext& /*ctx*/,
                                          uint32_t& index) {
  int32_t dla_operand_data_type;
  NEURON_RETURN_STATUS_ON_ERROR_WITH_NOTE(
      neuron_.NeuronModel_getExtensionOperandType(
          neuron_model_->model_,
          RESTORE_DLA_EXTENSION_NAME,
          ADAPTER_EXTENSION_HINT_OPERAND_RESTORE_DATA_NO_COPY,
          &dla_operand_data_type),
      "Getting restore dla operand type");

  NeuronOperandType dla_op_type{
      .type = dla_operand_data_type,
      .dimensionCount = 0,
      .dimensions = nullptr,
      .scale = 0.0f,
      .zeroPoint = 0,
  };

  OperandType op_type(dla_op_type);
  NEURON_RETURN_IF_ERROR(AddNewOperand("NeuronDLAContent", op_type, index));

  auto raw_dla_payload = std::make_unique<std::string>();
  NEURON_RETURN_IF_ERROR(GetDlaPayload(node, ep_context_dir_, *raw_dla_payload));

  // NO_COPY means Neuron keeps a pointer to these bytes instead of copying them.
  // Let the model own the string so it stays alive after this function returns.
  neuron_model_->raw_dla_payloads_.push_back(std::move(raw_dla_payload));
  const std::string& context_binary = *neuron_model_->raw_dla_payloads_.back();
  NEURON_RETURN_STATUS_ON_ERROR_WITH_NOTE(
      neuron_.NeuronModel_setOperandValue(
          neuron_model_->model_, index,
          const_cast<char*>(context_binary.c_str()),
          static_cast<uint64_t>(context_binary.length())),
      "Setting DLA operand value");
  return NeuronStatus::OK();
}

NeuronStatus ModelBuilder::AddDlaOperation(const onnx::NodeProto& node,
                                            const NeuronGraphContext& ctx) {
  if (node.input_size() == 0)
    return NeuronStatus{false, "AddDlaOperation: no inputs"};
  if (node.output_size() == 0)
    return NeuronStatus{false, "AddDlaOperation: no outputs"};

  const auto& operand_indices = GetOperandIndices();
  std::vector<uint32_t> input_indices;
  for (const auto& inp : RestoredInputOrder(node))  // the cached network's input order
    input_indices.push_back(operand_indices.at(inp));

  uint32_t dla_index;
  NEURON_RETURN_IF_ERROR(AddDLaOperand(node, ctx, dla_index));
  input_indices.push_back(dla_index);

  std::vector<std::string> output_names;
  std::vector<OperandType> output_types;
  for (const auto& out_name : node.output()) {
    Shape output_shape = shaper_[out_name];
    int32_t elem_type = ctx.GetElementType(out_name);
    wrapper::OnnxDataTypeInfo type_info;
    type_info.onnx_data_type = (elem_type != 0) ? elem_type : onnx::TensorProto::FLOAT;
    OperandType op_type(type_info, output_shape);
    output_names.push_back(out_name);
    output_types.push_back(op_type);
  }

  NeuronOperationType restore_op;
  NEURON_RETURN_STATUS_ON_ERROR_WITH_NOTE(
      neuron_.NeuronModel_getExtensionOperationType(
          neuron_model_->model_,
          RESTORE_DLA_EXTENSION_NAME,
          ADAPTER_EXTENSION_HINT_OPERATION_TYPE_RESTORE,
          &restore_op),
      "Getting restore DLA operation code");

  return AddOperation(restore_op, input_indices, output_names, output_types);
}

// ---------------------------------------------------------------------------
// ValidateDeviceSupport
// ---------------------------------------------------------------------------
NeuronStatus ModelBuilder::ValidateDeviceSupport() {
  if (composed_) return NeuronStatus::OK();
  NEURON_RETURN_IF_ERROR(ComposeNeuronModel());

  LOGS_NEURON(VERBOSE) << "Identifying inputs: " << Shape2String(input_index_vec_)
                       << " outputs: " << Shape2String(output_index_vec_);
  NEURON_RETURN_STATUS_ON_ERROR_WITH_NOTE(
      neuron_.NeuronModel_identifyInputsAndOutputs(
          neuron_model_->model_,
          static_cast<uint32_t>(input_index_vec_.size()),
          input_index_vec_.data(),
          static_cast<uint32_t>(output_index_vec_.size()),
          output_index_vec_.data()),
      "identifyInputsAndOutputs");

  if (use_fp16_ && GreaterEqualVersion(neuron_version_, {4, 1, 0})) {
    NEURON_RETURN_STATUS_ON_ERROR_WITH_NOTE(
        neuron_.NeuronModel_relaxComputationFloat32toFloat16(neuron_model_->model_, true),
        "Set fp16");
  }

  NEURON_RETURN_STATUS_ON_ERROR_WITH_NOTE(
      neuron_.NeuronModel_finish(neuron_model_->model_),
      "NeuronModel_finish");
  composed_ = true;

  if (neuron_target_devices_.empty()) return NeuronStatus::OK();

  std::vector<NeuronDevice*> device_handles;
  for (const auto& dev : neuron_target_devices_) {
    LOGS_NEURON(VERBOSE) << "Using device: " << dev.name;
    device_handles.push_back(dev.device);
  }

  std::unique_ptr<bool[]> supported_ops_holder =
      std::make_unique<bool[]>(num_neuron_ops_);
  NEURON_RETURN_STATUS_ON_ERROR_WITH_NOTE(
      neuron_.NeuronModel_getSupportedOperationsForDevices(
          neuron_model_->model_, device_handles.data(),
          static_cast<uint32_t>(device_handles.size()),
          supported_ops_holder.get()),
      "getSupportedOperationsForDevices");

  bool all_ok = std::all_of(supported_ops_holder.get(),
                            supported_ops_holder.get() + num_neuron_ops_,
                            [](bool s) { return s; });
  if (!all_ok) {
    // map the unsupported operations back to their nodes
    unsupported_node_indices_.clear();
    std::unordered_set<int> seen;
    for (size_t i = 0; i < num_neuron_ops_; ++i) {
      if (supported_ops_holder[i]) continue;
      const int node = (i < neuron_op_node_.size()) ? neuron_op_node_[i] : -1;
      if (node >= 0 && seen.insert(node).second)
        unsupported_node_indices_.push_back(node);
    }
    LOGS_NEURON(VERBOSE) << "Some ops not supported by target devices: "
                         << GetDevicesDescription(neuron_target_devices_);
    return NeuronStatus{false, MakeNeuronString(
        "Some ops unsupported by devices: ",
        GetDevicesDescription(neuron_target_devices_))};
  }

  device_support_validated_ = true;
  return NeuronStatus::OK();
}

// ---------------------------------------------------------------------------
// Compile
// ---------------------------------------------------------------------------
NeuronStatus ModelBuilder::Compile(std::unique_ptr<wrapper::Model>& model) {
  NEURON_RETURN_IF_ERROR(ValidateDeviceSupport());

  std::vector<NeuronDevice*> device_handles;
  for (const auto& dev : neuron_target_devices_)
    device_handles.push_back(dev.device);

  const bool use_create_for_devices =
      device_support_validated_ &&
      target_device_option_ != wrapper::TargetDeviceOption::ALL_DEVICES;

  if (use_create_for_devices) {
    NEURON_RETURN_STATUS_ON_ERROR_WITH_NOTE(
        neuron_.NeuronCompilation_createForDevices(
            neuron_model_->model_, device_handles.data(),
            static_cast<uint32_t>(device_handles.size()),
            &neuron_model_->compilation_),
        "createForDevices");
  } else {
    NEURON_RETURN_STATUS_ON_ERROR_WITH_NOTE(
        neuron_.NeuronCompilation_create(neuron_model_->model_, &neuron_model_->compilation_),
        "NeuronCompilation_create");
  }

  NEURON_RETURN_STATUS_ON_ERROR_WITH_NOTE(
      neuron_.NeuronCompilation_setPreference(
          neuron_model_->compilation_, static_cast<int32_t>(exe_pref_)),
      "setPreference");

  // The DLA cache is always written with --dla-file, on every runtime version.
  // It is restored through the com.mediatek.compiled_network RESTORE extension,
  // which reads the bytes in place and lets us free them after
  // NeuronCompilation_finish.  The compiled-network format
  // (storeCompiledNetwork / restoreFromCompiledNetwork) makes Neuron keep its
  // own host copy of the whole network for the session's lifetime, on top of
  // the copy the APU runs from (+1.1 GB for Nemotron on Genio 720).
  // One setOptimizationString call: the user's options plus --dla-file.
  std::string opt = neuron_optimization_string_;
  if (store_dla_) {
    if (!opt.empty()) opt += ' ';
    opt += "--dla-file " + dla_path_.string();
  }
  if (!opt.empty()) {
    NEURON_RETURN_STATUS_ON_ERROR_WITH_NOTE(
        neuron_.NeuronCompilation_setOptimizationString(
            neuron_model_->compilation_, opt.c_str()),
        "setting optimization string");
  }

  NEURON_RETURN_STATUS_ON_ERROR_WITH_NOTE(
      neuron_.NeuronCompilation_finish(neuron_model_->compilation_),
      "NeuronCompilation_finish");

  LOGS_NEURON(VERBOSE) << "Compilation finished.";

  // NeuronModel_setOperandValue only needs these buffers to outlive
  // NeuronCompilation_finish (see its docs in ___NeuronAdapter.h); the compiled
  // network holds its own copy.  model_ and compilation_ stay: the model must
  // outlive the compilation.
  neuron_model_->mem_initializers_.reset();
  neuron_model_->mem_persist_buffers_.clear();
  neuron_model_->mem_persist_buffers_.shrink_to_fit();
  // The RESTORE operand is read in place (NO_COPY) while the network is
  // compiled; finish has copied it to where the APU runs it, so the raw DLA
  // bytes are no longer needed.  Keeping them doubled the cached model's memory.
  neuron_model_->raw_dla_payloads_.clear();
  neuron_model_->raw_dla_payloads_.shrink_to_fit();

  model.reset(neuron_model_.release());
  return NeuronStatus::OK();
}

// ---------------------------------------------------------------------------
// RestoredFromAdapterFormattedDla
// ---------------------------------------------------------------------------
NeuronStatus ModelBuilder::RestoredFromAdapterFormattedDla(
    std::unique_ptr<wrapper::Model>& model) {
  NEURON_RETURN_IF_NOT(ctx_.graph.node_size() == 1,
                       "RestoredFromAdapterFormattedDla: expected exactly one node");
  const auto& node = ctx_.graph.node(0);
  NEURON_RETURN_IF_NOT(IsAdapterFormattedDlaNode(node),
                       "RestoredFromAdapterFormattedDla: node is not adapter DLA");

  std::string dla_buffer;
  NEURON_RETURN_IF_ERROR(GetDlaPayload(node, ep_context_dir_, dla_buffer));
  auto& neuron_model = neuron_model_->model_;
  auto& neuron_comp  = neuron_model_->compilation_;
  NEURON_RETURN_IF_NOT(!neuron_model && !neuron_comp,
                       "model/compilation should not exist before restore");
  NEURON_RETURN_STATUS_ON_ERROR_WITH_NOTE(
      neuron_.NeuronModel_restoreFromCompiledNetwork(
          &neuron_model, &neuron_comp,
          dla_buffer.data(), dla_buffer.size()),
      "restoring adapter DLA");

  // Register inputs / outputs for the restored model
  PreprocessActivations();
  NEURON_RETURN_IF_ERROR(RegisterModelInputs(/*add_new_operand*/ false));

  // Register outputs from node outputs
  for (const auto& out_name : node.output()) {
    int32_t elem_type = ctx_.GetElementType(out_name);
    if (elem_type == 0) elem_type = onnx::TensorProto::FLOAT;
    wrapper::OnnxDataTypeInfo type_info;
    type_info.onnx_data_type = elem_type;
    Shape shape = shaper_[out_name];
    OperandType op_type(type_info, shape);
    neuron_model_->AddOutput(out_name, out_name, op_type);

    // Outputs squeezed, must be reported to ORT at their
    // original ONNX rank, we record that rank here.
    const auto onnx_shape = ctx_.GetShape(out_name);
    if (!onnx_shape.empty())
      neuron_model_->SetOrtOutputRank(out_name, onnx_shape.size());
  }

  model.reset(neuron_model_.release());
  return NeuronStatus::OK();
}

// ---------------------------------------------------------------------------
// Misc accessors
// ---------------------------------------------------------------------------
NeuronRuntimeVersion ModelBuilder::GetNeuronVersion() const {
  return neuron_version_;
}

const onnx::TensorProto* ModelBuilder::GetConstantInitializer(const std::string& name) const {
  return ctx_.GetInitializer(name);
}

bool ModelBuilder::HasDevice(const std::string& device_name) const {
  return ContainsDevice(neuron_target_devices_, device_name);
}

std::string ModelBuilder::GetUniqueName(const std::string& base_name) {
  std::string unique_name;
  do {
    std::ostringstream os;
    os << base_name << "_token_" << name_token_++;
    unique_name = os.str();
  } while (Contains(unique_names_, unique_name));
  unique_names_.insert(unique_name);
  return unique_name;
}

}  // namespace neuron
}  // namespace onnxruntime
