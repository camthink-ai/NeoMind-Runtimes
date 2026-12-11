// Copyright (c) 2026 CamThink. All rights reserved.
// Licensed under the CamThink NeoMind RKNN3 Runtime License (see LICENSE).
// Commercial use on non-CamThink hardware requires written authorization from CamThink.
#pragma once

#include <cstdint>
#include <nlohmann/json.hpp>
#include <string>
#include <unordered_map>
#include <vector>

namespace neomind_rkllm {

struct SparkPromptOptions {
  bool enable_thinking = true;
  std::string reasoning_effort = "high";
  std::string tool_choice = "auto";
  std::string forced_tool_name;
  bool require_tool = false;
  std::string image_placeholder = "<image>";
  bool json_mode = false;
  std::string json_schema_hint;
  const std::unordered_map<size_t, std::string>* assistant_body_overrides = nullptr;
};

struct SparkPromptResult {
  bool ok = true;
  std::string error;
  std::string text;
  std::vector<std::string> images;
  std::vector<std::string> audios;
  bool start_in_thinking = false;
  bool parse_tools = false;
  std::string prefilled_prefix;
};

// Apply llama-server's native `image_data: [{"id": <int>, "data": "<b64>"}]`
// entries by substituting `[img-<id>]` placeholders in `res.text` and appending
// image payloads in order of appearance.
bool apply_llama_image_data(
    const nlohmann::json& image_data,
    SparkPromptResult& res,
    const std::string& placeholder);

// Format OpenAI Chat Completions `messages` + `tools` into Spark-X2.6's native
// token-level prompt string.
SparkPromptResult format_spark_prompt(
    const nlohmann::json& messages,
    const nlohmann::json& tools,
    const SparkPromptOptions& opts);

// Format OpenAI Chat Completions `messages` + `tools` into ChatML
// (<|im_start|>role\n...<|im_end|>) for MiniCPM-V / Qwen-family models,
// collecting any `image_url` payloads in order.
SparkPromptResult format_chatml_prompt(
    const nlohmann::json& messages,
    const nlohmann::json& tools,
    const SparkPromptOptions& opts);

// Clean-room base64 decoder (ignores ASCII whitespace and optional data URI prefix).
bool base64_decode(const std::string& input, std::vector<uint8_t>& out);

// Bilinear RGB888 resize helper (3 bytes/pixel).
void resize_rgb_bilinear(
    const uint8_t* src,
    int sw,
    int sh,
    uint8_t* dst,
    int dw,
    int dh);

}  // namespace neomind_rkllm
