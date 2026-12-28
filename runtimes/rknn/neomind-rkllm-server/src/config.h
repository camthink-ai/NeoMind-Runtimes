// Copyright (c) 2026 CamThink. All rights reserved.
// Licensed under the CamThink NeoMind RKNN3 Runtime License (see LICENSE).
// Commercial use on non-CamThink hardware requires written authorization from CamThink.
#pragma once

#include <cstdint>
#include <string>

namespace neomind_rkllm {

inline constexpr const char* kServerVersion = "0.5.9";

struct ServerConfig {
  std::string model_path;
  std::string weight_path;
  std::string tokenizer_path;
  std::string embed_path;
  std::string rope_safetensors_path;
  std::string vision_path;
  std::string vision_weight_path;
  std::string audio_path;

  std::string mode = "chat";  // chat | decision
  std::string decision_arch = "auto";  // auto | intern | d1
  std::string calibration_path;        // optional calibration.json for d1-2B
  float decision_temp = 2.74776055f;   // official Intern-Decision-0.8B NLL calibration
  bool decision_temp_explicit = false;
  bool decision_incremental = true;    // single persistent session + keep_history=1 slice prefill
  bool keep_vision = false;

  std::string device_id = "0001:11:00.0";
  uint32_t core_mask = 0xff;
  bool core_mask_explicit = false;
  uint32_t vision_core_mask = 0;  // 0 = auto (0x1 on native, else core_mask)
  std::string vision_start = "<image>";
  std::string vision_end = "</image>";
  std::string vision_content = "<unk>";
  std::string chat_format = "auto";  // auto | spark | chatml
  std::string sampling_mode = "auto";  // auto | device | host

  std::string host = "0.0.0.0";
  int port = 8086;
  std::string model_alias = "Spark-X2.6-1.7B";
  std::string logits_name;  // empty = auto-detect from model output tensors

  int max_context_len = 65536;
  int max_new_tokens = 65536;
  int default_max_new_tokens = 4096;

  bool default_thinking = true;
  int default_thinking_budget = 0;  // 0 = unlimited
  std::string default_effort = "high";
  std::string default_reasoning_format = "deepseek";  // deepseek | auto | none
  std::string api_key;

  float default_temp = 0.6f;
  float default_top_p = 0.85f;
  int default_top_k = 20;
  float default_repeat_penalty = 1.0f;
  float default_freq_penalty = 0.0f;
  float default_pres_penalty = 0.0f;

  bool kv_enable = true;
  int ckpt_start = 0;
  int ckpt_interval = 2048;
  bool ckpt_interval_explicit = false;
  int ckpt_count = 0;  // 0 = auto max
  bool ckpt_count_explicit = false;
  int min_rewind_tokens = 0;
  bool ckpt_tail_overwrite = false;
  bool kv_direct_rewind = true;
  bool kv_replay_reasoning = true;
  std::string cpu_affinity = "auto";
  int prefill_chunk_size = 4096;  // 0 = disable chunked prefill
  int request_timeout_sec = 1800;
  int max_connections = 32;
  int max_queue = 8;
  int max_image_pixels = 16777216;  // 4096x4096 safety ceiling
  int vision_cache_mb = 16;         // 0 = disable vision embedding cache
  bool npu_lock = true;             // cross-process flock for native /dev/rknpu3 only
  std::string dmc_boost = "auto";   // auto|max|balanced|off|MHz (native /dev/rknpu3 only)
  bool dmc_boost_explicit = false;
  int dmc_boost_hold_ms = 3000;     // idle hold window before restoring baseline min_freq
  bool dmc_boost_hold_explicit = false;
  bool verbose = false;
};

}  // namespace neomind_rkllm
