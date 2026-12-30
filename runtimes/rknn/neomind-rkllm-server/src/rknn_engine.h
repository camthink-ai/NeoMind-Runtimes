// Copyright (c) 2026 CamThink. All rights reserved.
// Licensed under the CamThink NeoMind RKNN3 Runtime License (see LICENSE).
// Commercial use on non-CamThink hardware requires written authorization from CamThink.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <nlohmann/json.hpp>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "Tokenizer.h"
#include "config.h"
#include "d1_decision.h"
#include "dmc_boost.h"
#include "float16.h"
#include "kv_planner.h"
#include "npu_lock.h"
#include "reasoning_cache.h"
#include "rknn3_api.h"
#include "sampler.h"
#include "stream_parser.h"
#include "vision_cache.h"

namespace neomind_rkllm {

struct RopeTensorSlice {
  int dtype = 0;
  int shape[5] = {0, 0, 0, 0, 0};
  const uint8_t* data = nullptr;
};

struct RecurrentState {
  int input_idx = -1;
  int output_idx = -1;
  std::string in_name;
  std::string out_name;
  bool transpose_nchw_to_nc1hwc2 = false;
  size_t c1 = 0;
  size_t c2 = 0;
  size_t hw = 0;
  size_t elem_bytes = 2;
  std::vector<uint8_t> buf;
};

struct GenerateRequest {
  std::string prompt_text;
  std::vector<std::string> images;
  bool enable_thinking = true;
  bool parse_tools = false;
  bool start_in_thinking = true;
  std::string prefilled_prefix;
  bool cache_prompt = true;
  std::string reasoning_format = "deepseek";  // deepseek | auto | none

  int max_new_tokens = 0;
  int thinking_budget = 0;
  float temperature = 0.6f;
  float top_p = 0.85f;
  int top_k = 20;
  float repeat_penalty = 1.0f;
  float freq_penalty = 0.0f;
  float pres_penalty = 0.0f;
  uint64_t seed = 0;
  uint64_t turn_prefix_hash = 0;
  std::vector<ReasoningTurnEntry> applied_reasoning_entries;
  std::vector<std::string> stops;
};

struct GenerateStats {
  int ret = 0;
  std::string error;
  std::string finish_reason = "stop";
  KvMatchKind kv_kind = KvMatchKind::Cold;
  int prompt_tokens = 0;
  int reused_tokens = 0;
  int prefill_tokens = 0;
  int completion_tokens = 0;
  int thinking_tokens = 0;
  bool forced_answer_close = false;
  int veto_hits = 0;
  bool guard_triggered = false;
  double tokenize_ms = 0.0;
  double clear_kv_ms = 0.0;
  double prefill_ms = 0.0;
  double decode_ms = 0.0;
};

struct PreparedImage {
  int orig_w = 0;
  int orig_h = 0;
  std::vector<uint8_t> rgb;
  ImageCacheKey cache_key{};
  std::vector<uint16_t> cached_embeds;
};

struct PreparedRequest {
  GenerateRequest req;
  std::string effective_prompt;
  std::vector<int32_t> prompt_tokens;
  std::vector<PreparedImage> images;
  double tokenize_ms = 0.0;
  int overflow_prompt_tokens = 0;
  int overflow_max_ctx = 0;
  std::vector<ReasoningTurnEntry> applied_reasoning_entries;
};

struct DecisionRunResult {
  int http_status = 200;
  std::string error;
  nlohmann::ordered_json body;
};

struct EngineCallbacks {
  StreamCallbacks stream;
  std::function<void()> on_start;
  std::function<void(int fed_tokens, int total_tokens)> on_prefill_progress;
  std::function<bool()> is_aborted;
};

// Thread-safe RKNN3 engine owning model context, embedding/RoPE mmaps,
// single NPU session, and token-level KV prefix state.
class RknnEngine {
 public:
  RknnEngine() = default;
  ~RknnEngine();

  RknnEngine(const RknnEngine&) = delete;
  RknnEngine& operator=(const RknnEngine&) = delete;

  int init(const ServerConfig& cfg);
  void shutdown();

  int max_context_len() const { return max_ctx_; }
  int model_max_context_len() const { return static_cast<int>(llm_cfg_.max_ctx_len); }
  int vocab_size() const { return vocab_size_; }
  int embed_dim() const { return embedding_dim_; }
  const std::string& model_path() const { return cfg_.model_path; }
  bool has_vision() const { return has_vision_; }
  uint64_t vision_cache_hits() const { return vision_cache_.hits(); }
  size_t vision_cache_entries() const { return vision_cache_.size(); }
  bool dmc_boost_enabled() const { return dmc_booster_.enabled(); }
  int dmc_boost_target_mhz() const { return dmc_booster_.target_mhz(); }
  uint64_t dmc_boost_activations() const { return dmc_booster_.activations(); }
  bool has_audio() const { return false; }
  bool is_decision_mode() const { return cfg_.mode == "decision"; }
  bool is_d1_decision() const { return d1_decision_mode_; }
  std::vector<int> d1_buckets() const;
  int d1_vision_size() const { return d1_vis_size_; }
  int d1_image_tokens() const { return d1_image_tokens_; }
  float decision_temp() const { return cfg_.decision_temp; }
  bool has_think_tags() const { return has_think_tags_; }
  bool uses_chatml() const { return uses_chatml_; }
  bool is_busy() const { return is_busy_flag_.load(std::memory_order_relaxed); }
  int queue_depth() const { return queue_depth_.load(std::memory_order_relaxed); }
  void request_shutdown();

  std::vector<int32_t> tokenize_for_api(const std::string& text, bool add_special) const;
  std::string detokenize_for_api(std::vector<int32_t> tokens) const;
  std::unordered_map<size_t, std::string> build_reasoning_overrides(
      bool enable_thinking,
      const std::string& effort,
      bool json_mode,
      const std::string& json_schema,
      const nlohmann::json& tools,
      const nlohmann::json& messages,
      std::vector<ReasoningTurnEntry>* matched_entries = nullptr) const;

  int prepare_request(const GenerateRequest& req, PreparedRequest& out, std::string& err) const;
  GenerateStats generate(const PreparedRequest& prep, const EngineCallbacks& cb);
  GenerateStats generate(const GenerateRequest& req, const EngineCallbacks& cb);
  DecisionRunResult run_decision(
      const nlohmann::ordered_json& req_body,
      const std::function<bool()>& is_aborted);

 private:
  static int cb_result(void* ud, RKLLMResult* result, LLMCallState state);
  static int cb_sampling(void* ud, float16* logits, char* logits_name);
  static int cb_tokenizer(void* ud, const char* text, int32_t text_len, int32_t* tokens, int32_t max_tokens);
  static int cb_embed(void* ud, int32_t* tokens, uint64_t num_tokens, void* embed, uint64_t len);
  static int cb_output(void* ud, rknn3_tensor* out_tensors, uint32_t n_out, LLMOutputCallbackState state);
  static int cb_input(void* ud, rknn3_tensor* in_tensors, uint32_t n_in, LLMInputCallbackParam param);
  static int cb_decision_output(void* ud, rknn3_tensor* out_tensors, uint32_t n_out, LLMOutputCallbackState state);
  static int cb_decision_result(void* ud, RKLLMResult* result, LLMCallState state);

  int load_embedding(const std::string& path);
  int lookup_embed_row(int32_t tid, void* dst) const;
  int load_rope_safetensors(const std::string& path);
  int init_vision_model(const ServerConfig& cfg, bool use_native, const char* device_id);
  int init_vision_io();
  int init_internal_share();
  int init_decision_mode();
  int init_d1_decision_mode();
  int load_d1_rope_safetensors(const std::string& path);
  int load_d1_vision_on_demand();
  void release_d1_vision();
  DecisionRunResult run_d1_decision(
      const nlohmann::ordered_json& req_body,
      const std::function<bool()>& is_aborted);
  int load_decision_vision();
  void release_decision_vision();
  int apply_callbacks(bool device_sampling);
  int encode_prepared_image(const PreparedImage& img, std::vector<float16>& out_embeds);
  std::vector<int32_t> tokenize_text_locked(const std::string& text) const;
  std::vector<int32_t> tokenize_piece_locked(const std::string& text, bool strip_bos) const;
  std::vector<int32_t> tokenize_text(const std::string& text) const;
  std::vector<int32_t> tokenize_piece(const std::string& text, bool strip_bos) const;

  ServerConfig cfg_;
  bool use_native_device_ = false;
  bool uses_chatml_ = false;
  bool has_vision_ = false;
  bool has_image_id_tag_ = false;
  bool has_think_tags_ = false;
  std::string resolved_device_id_;
  std::string detected_logits_name_;

  rknn3_context ctx_ = 0;
  rknn3_session* sess_ = nullptr;
  rknn3_llm_config llm_cfg_{};
  rknn3_llm_param base_llm_params_{};
  rknn3_sampling_params last_dev_sampling_{};
  bool has_last_dev_sampling_ = false;
  bool cur_device_sampling_ = false;
  Tokenizer* tokenizer_ = nullptr;
  VocabInfo vocab_{};

  rknn3_context vision_ctx_ = 0;
  rknn3_tensor* vision_inputs_ = nullptr;
  int n_vision_inputs_ = 0;
  rknn3_tensor* vision_outputs_ = nullptr;
  int n_vision_outputs_ = 0;
  int vision_w_ = 0;
  int vision_h_ = 0;
  int vision_c_ = 0;
  rknn3_tensor_layout vision_layout_ = RKNN3_TENSOR_NHWC;
  rknn3_tensor_type vision_input_dtype_ = RKNN3_TENSOR_UINT8;
  uint64_t vision_n_tokens_ = 0;
  uint64_t vision_embed_dim_ = 0;
  size_t vision_output_elems_ = 0;
  uint32_t vision_core_mask_ = 0x1u;
  uint32_t llm_core_mask_ = 0x1u;
  std::vector<rknn3_tensor_mem*> shared_internal_mems_;

  int max_ctx_ = 0;
  int vocab_size_ = 0;
  int embedding_dim_ = 0;
  int think_close_id_ = -1;
  int effective_ckpt_interval_ = 0;
  size_t effective_ckpt_count_ = 0;
  size_t direct_rewind_align_ = 0;
  std::vector<int32_t> think_close_seq_;
  std::string think_close_text_;
  std::vector<int> eos_ids_;

  int embed_fd_ = -1;
  void* embed_map_ = nullptr;
  size_t embed_size_ = 0;

  int rope_fd_ = -1;
  void* rope_map_ = nullptr;
  size_t rope_size_ = 0;
  std::vector<std::string> rope_names_;
  std::vector<RopeTensorSlice> rope_slices_;

  rknn3_tensor* input_tensors_ = nullptr;
  int n_input_tensors_ = 0;
  int pos_ids_input_idx_ = -1;
  int prefill_chunk_len_ = 8;
  std::vector<int32_t> ext_input_idx_;
  std::vector<int> rope_idx_by_tensor_;
  std::vector<int> state_idx_by_input_;
  std::vector<int> state_idx_by_output_;
  std::vector<RecurrentState> recurrent_states_;
  std::vector<rknn3_tensor> all_output_tensors_;
  bool has_output_tensor_ = false;

  // FIFO gate serializing NPU access while maintaining fair request ordering.
  std::mutex gate_mu_;
  std::condition_variable gate_cv_;
  std::deque<uint64_t> wait_queue_;
  uint64_t next_ticket_ = 0;
  bool engine_busy_ = false;
  std::atomic<bool> is_busy_flag_{false};
  std::atomic<int> queue_depth_{0};
  std::atomic<bool> shutting_down_{false};
  mutable std::mutex tok_mu_;
  bool inc_tok_verified_ = false;
  bool inc_tok_strip_first_bos_ = false;
  std::string inc_tok_delim_;
  mutable std::string tok_cache_text_;
  mutable std::vector<int32_t> tok_cache_tokens_;
  mutable std::vector<std::pair<size_t, size_t>> tok_cache_bounds_;
  TokenSampler sampler_;

  // Resident NPU KV cache state (guarded by NPU gate).
  std::vector<int32_t> resident_tokens_;
  size_t ckpt_hi_ = 0;
  bool resident_valid_ = false;
  std::atomic<bool> resident_valid_atomic_{false};
  int req_seq_ = 0;
  uint64_t decision_seq_ = 0;
  int32_t decision_token_id_ = -1;
  rknn3_tensor decision_output_tensor_{};
  bool has_decision_output_tensor_ = false;
  float decision_logits_[62]{};
  bool decision_received_ = false;
  bool decision_callback_error_ = false;
  bool decision_vision_loaded_ = false;
  bool d1_decision_mode_ = false;
  bool d1_vis_io_aliased_ = false;
  void* d1_hf_tok_handle_ = nullptr;
  std::vector<std::string> d1_special_tokens_;
  mutable std::unordered_map<std::string, std::vector<int32_t>> d1_short_tok_cache_;
  D1Calibration d1_cal_;
  struct D1TextBucket {
    int32_t shape_id = -1;
    int seq_len = 0;
    std::vector<rknn3_tensor_attr> in_attrs;
    std::vector<rknn3_tensor_attr> out_attrs;
  };
  std::vector<D1TextBucket> d1_text_buckets_;
  int32_t d1_active_shape_id_ = -1;
  bool d1_text_is_dynamic_ = false;
  uint32_t d1_text_num_inputs_ = 8;
  bool d1_text_has_slot_gather_ = true;
  bool d1_rope_prefix_compatible_ = true;
  bool d1_mask_transposed_ = false;
  int d1_max_bucket_len_ = kD1BucketLen;
  int d1_vis_size_ = kD1VisionSize;
  int d1_vis_patches_ = kD1VisionPatches;
  int d1_image_tokens_ = kD1ImageTokens;
  std::vector<rknn3_tensor_attr> d1_text_in_attrs_;
  std::vector<rknn3_tensor_attr> d1_text_out_attrs_;
  std::vector<rknn3_tensor> d1_text_ins_;
  std::vector<rknn3_tensor> d1_text_outs_;
  std::vector<rknn3_tensor_attr> d1_vis_in_attrs_;
  std::vector<rknn3_tensor_attr> d1_vis_out_attrs_;
  std::vector<rknn3_tensor> d1_vis_ins_;
  std::vector<rknn3_tensor> d1_vis_outs_;
  std::vector<std::vector<uint8_t>> d1_rope_bufs_;
  mutable VisionEmbedCache vision_cache_;
  int native_npu_lock_fd_ = -1;
  DmcBooster dmc_booster_;
  ActiveReasoningCache reasoning_cache_;
  mutable std::mutex reasoning_mu_;

  // Per-request active callback state.
  struct ActiveRun {
    RknnEngine* self = nullptr;
    TokenSampler* sampler = nullptr;
    SparkStreamParser* parser = nullptr;
    std::function<bool()> is_aborted;
    int64_t start_us = 0;
    int64_t first_token_us = 0;
    bool first_token_seen = false;
    bool prefill_only_chunk = false;
    bool stop_requested = false;
    bool run_error = false;
    uint32_t abort_poll_tick = 0;
    bool device_sampling = false;
    int gen_tokens = 0;
    int thinking_tokens = 0;
    int thinking_budget = 0;
    bool in_thinking = false;
    bool thinking_budget_hit = false;
    bool forced_close_active = false;
    bool rep_guard_hit = false;
    size_t channel_start_idx = 0;
    std::vector<int32_t> gen_token_ids;
    std::string raw_gen_text;
  };
  ActiveRun* active_ = nullptr;
};

}  // namespace neomind_rkllm
