// Copyright (c) 2026 CamThink. All rights reserved.
// Licensed under the CamThink NeoMind RKNN3 Runtime License (see LICENSE).
// Commercial use on non-CamThink hardware requires written authorization from CamThink.
#pragma once

#include <cstddef>
#include <cstdint>
#include <nlohmann/json.hpp>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace neomind_rkllm {

inline constexpr int kD1BucketLen = 512;
inline constexpr int kD1MaxSlots = 32;
inline constexpr int kD1SlidingWindow = 256;
inline constexpr int kD1HiddenDim = 2048;
inline constexpr int kD1VocabSize = 128000;
inline constexpr int kD1ImageTokens = 144;
inline constexpr int kD1VisionSize = 384;
inline constexpr int kD1VisionPatches = 576;   // (384/16)^2 = 24*24
inline constexpr int kD1VisionPatchDim = 1536; // 3 * 2 * 16 * 16
inline constexpr int32_t kD1BosTokenId = 124894;
inline constexpr int32_t kD1ImageTokenId = 125030;
inline constexpr float kD1MaskNeg = -10000.0f;
inline constexpr float kD1DefaultTemp = 1.337398453966105f;
inline constexpr int kD1MaxImages = 8;
inline constexpr int kD1DefaultBoxesMax = 5;
inline constexpr int kD1MaxBoxesForS512 = 6;  // 6 * 5 = 30 <= 32 slots

// Standalone IEEE-754 half-precision conversion (no RKNN3 header dependency).
uint16_t d1_fp16_from_f32(float v);
float d1_f32_from_fp16(uint16_t h);

// Minimal tokenizer interface used by prompt rendering, packing, and readout.
class D1TokenizerView {
 public:
  virtual ~D1TokenizerView() = default;
  // Encode text with add_special_tokens=false.
  virtual std::vector<int32_t> encode(const std::string& text) const = 0;
  // Decode a single token id with skip_special_tokens=false.
  virtual std::string decode_one(int32_t id) const = 0;
  // Return token id or -1 if missing.
  virtual int32_t token_to_id(const std::string& tok) const = 0;
  // Special tokens sorted longest-first (length > 1) for plain() escaping.
  virtual const std::vector<std::string>& special_tokens() const = 0;
};

struct D1Calibration {
  float default_temp = kD1DefaultTemp;
  std::unordered_map<std::string, float> temperatures;
  std::unordered_map<std::string, std::vector<std::pair<double, double>>> tables;

  float temperature_for(const std::string& kind, size_t cardinality) const;
  double through(const std::string& table_name, double value) const;
  double level(const std::string& table_name, double share) const;
};

bool load_d1_calibration_json(const nlohmann::json& j, D1Calibration& out, std::string& err);
bool load_d1_calibration_file(const std::string& path, D1Calibration& out, std::string& err);

struct D1Grid {
  double low = 0.0;
  double high = 1.0;
  size_t size = 128;

  double step() const { return (high - low) / static_cast<double>(size - 1); }
  double value_at(size_t i) const {
    return (i + 1 == size) ? high : (low + static_cast<double>(i) * step());
  }
  std::vector<double> values() const;
};

struct D1QuestionSpec {
  std::string key;
  std::string type;  // "noul" | "choice" | "score" | "number" | "box" | "boxes"
  std::string instructions;
  // For noul: optional criteria["true"] / criteria["false"] descriptions.
  bool has_noul_criteria = false;
  std::string noul_yes_desc;
  std::string noul_no_desc;
  // For choice (insertion order preserved).
  std::vector<std::pair<std::string, std::string>> choice_options;
  bool multiple = false;
  // For score (ordered lowest first).
  std::vector<std::string> score_criteria;
  // For number.
  double low = 0.0;
  double high = 1.0;
  bool has_step = false;
  double step = 0.0;
  bool has_unit = false;
  std::string unit;
  D1Grid grid{};
  // For boxes.
  int boxes_max = kD1DefaultBoxesMax;
  // Exact readout metadata used at answer time (matches prompt construction).
  size_t cardinality() const;
};

struct ParsedD1Request {
  nlohmann::ordered_json state;
  std::vector<D1QuestionSpec> questions;
  std::vector<std::string> image_data_urls;
  std::string score_readout = "median";  // "median" | "mean" | "argmax"
  float abstain_below = 0.0f;
  int set_size = 16;
  bool has_temperature_override = false;
  float temperature_override = kD1DefaultTemp;
};

bool parse_d1_systemone_request(
    const nlohmann::ordered_json& body,
    ParsedD1Request& out,
    std::string& err);

// Escapes special tokens by inserting U+200B after their first byte.
std::string d1_plain(const D1TokenizerView& tok, const std::string& text);

// json_only state rendering matching prompt.py::state_block.
std::string d1_state_block(const nlohmann::ordered_json& state);

// Select smallest bucket >= seq_len from a sorted ascending list, or -1 if none fits.
int d1_select_bucket(const std::vector<int>& sorted_buckets, int seq_len);

// Build shared prefix markup for a request (with `<|vision_start|><|image|>...<|vision_end|>`).
std::string d1_prefix_text(
    const D1TokenizerView& tok,
    const nlohmann::ordered_json& state,
    size_t n_images,
    int image_tokens = kD1ImageTokens);

std::vector<std::string> d1_option_codes(const std::vector<std::string>& labels, int scheme = 2);

struct D1SlotSpec {
  size_t question_index = 0;
  size_t sub_index = 0;
  bool tempered = true;
  std::string cal_kind;   // "noul" | "choice" | "score"
  size_t cal_card = 2;
  // Token IDs per option group (max-pooled across forms within each group).
  std::vector<std::vector<int32_t>> candidate_groups;
  // Unique token IDs for sparse dot-product optimization.
  std::vector<int32_t> unique_tokens;
  // For each group: indices into unique_tokens.
  std::vector<std::vector<size_t>> group_indices;
};

struct D1Pass {
  std::vector<int32_t> token_ids;
  int state_len = 0;
  std::vector<int32_t> question_ids;  // -1 for state, 1..M for questions in this pass
  std::vector<int32_t> slot_positions;
  std::vector<D1SlotSpec> slots;
  size_t total_questions = 0;
};

bool d1_build_question_block_and_suffix(
    const D1TokenizerView& tok,
    const D1QuestionSpec& q,
    std::string& out_suffix,
    std::vector<int>& out_offsets,
    std::vector<D1SlotSpec>& out_slots,
    std::string& err);

bool pack_d1_passes(
    const D1TokenizerView& tok,
    const ParsedD1Request& req,
    std::vector<D1Pass>& out_passes,
    std::string& err,
    int max_bucket_len = kD1BucketLen,
    int image_tokens = kD1ImageTokens);

// Build [bucket_len, bucket_len] FP16 full_attn_mask and sliding_attn_mask (row-major).
// When transposed=false: [1, 1, S, S] layout (row=qi, col=ki).
// When transposed=true:  [1, S, 1, S] layout (row=ki, col=qi) to avoid NPU C=1 padding bloat.
void build_d1_masks(
    const D1Pass& pass,
    uint16_t* full_mask_fp16,
    uint16_t* sliding_mask_fp16,
    int bucket_len = kD1BucketLen,
    bool transposed = false);

// Sparse dot-product readout over ONLY slot.unique_tokens (mathematically identical
// to full-vocabulary log-softmax followed by restricted softmax).
bool compute_d1_slot_probs(
    const float* slot_hidden_f32,
    const uint16_t* embed_fp16_table,
    size_t vocab_size,
    size_t hidden_dim,
    const D1SlotSpec& slot,
    float temperature,
    std::vector<double>& out_probs,
    std::string& err);

// Gather selected sequence positions [slot_positions.size(), hidden_dim] FP16
// from a full sequence hidden_states [seq_len, row_stride] FP16 output buffer.
bool d1_gather_slot_hidden_fp16(
    const uint16_t* full_hidden_fp16,
    int seq_len,
    size_t row_stride,
    size_t hidden_dim,
    const std::vector<int32_t>& slot_positions,
    std::vector<uint16_t>& out_slot_hidden_fp16,
    std::string& err);

// Batched sparse readout over all slots in a pass: groups slots sharing the exact
// same candidate unique_tokens (e.g. box/boxes edges), converts each embedding row
// FP16->FP32 once with ARMv8.0-A NEON, and uses 2 threads when n_uniq >= 256.
bool compute_d1_batch_slot_probs(
    const uint16_t* slot_hidden_fp16,
    const uint16_t* embed_fp16_table,
    size_t vocab_size,
    size_t hidden_dim,
    const std::vector<D1SlotSpec>& slots,
    const std::vector<float>& temperatures,
    std::vector<std::vector<double>>& out_slot_probs,
    std::string& err);

bool build_d1_answer(
    const D1QuestionSpec& q,
    const std::vector<std::vector<double>>& per_slot_probs,
    const D1Calibration& cal,
    const std::string& score_readout,
    float abstain_below,
    nlohmann::ordered_json& out_answer,
    std::string& err);

// Preprocess RGB image (w x h x 3 uint8) -> target_size x target_size bicubic ->
// [-1, 1] -> patchify [(target_size/16)^2, 1536] FP16. target_size must be a positive
// multiple of 32 (e.g. 256 for 16x16 patches / 64 tokens, 384 for 24x24 / 144 tokens).
bool d1_preprocess_image_fp16(
    const uint8_t* rgb,
    int src_w,
    int src_h,
    int target_size,
    uint16_t* out_fp16);

// Preprocess RGB image (w x h x 3 uint8) -> 384x384 bicubic -> [-1, 1] ->
// patchify [576, 1536] FP16 (884,736 uint16_t = 1,769,472 bytes).
bool d1_preprocess_image_384_fp16(
    const uint8_t* rgb,
    int src_w,
    int src_h,
    uint16_t* out_fp16);

}  // namespace neomind_rkllm
