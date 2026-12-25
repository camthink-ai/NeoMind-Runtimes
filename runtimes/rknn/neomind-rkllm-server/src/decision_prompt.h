// Copyright (c) 2026 CamThink. All rights reserved.
// Licensed under the CamThink NeoMind RKNN3 Runtime License (see LICENSE).
// Commercial use on non-CamThink hardware requires written authorization from CamThink.
#pragma once

#include <cstdint>
#include <nlohmann/json.hpp>
#include <string>
#include <utility>
#include <vector>

namespace neomind_rkllm {

inline constexpr const char* kDecisionSymbols =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
inline constexpr size_t kMaxDecisionOptions = 62;
inline constexpr size_t kMaxDecisionQuestions = 16;
inline constexpr size_t kMaxDecisionImages = 8;

inline constexpr const char* kDecisionSystemPrompt =
    "You are a careful decision assistant. Use the state and decision schema in "
    "the user message to make the requested decisions. For every field, choose "
    "exactly one answer symbol (e.g. A, B, C, ...) from its listed options and "
    "return one valid JSON object mapping each field name to its chosen symbol. "
    "Use the field names and symbols exactly as given. Do not include "
    "explanations, Markdown, or extra text.";

inline constexpr float kDefaultDecisionTemp = 2.74776055f;

struct DecisionPrefillSlice {
  int offset = 0;
  int count = 0;
  bool is_first = false;
};

struct DecisionFieldSpec {
  std::string key;
  std::string type;  // "noul" | "choice" | "score"
  std::string instructions;
  // Option pairs (label, description) preserving JSON declaration order for A, B, C...
  std::vector<std::pair<std::string, std::string>> options;
  // Numeric values parallel to `options` when type == "score".
  std::vector<float> score_values;
};

struct DecisionAnswerOptions {
  std::string score_readout = "mean";  // "mean" | "median" | "argmax"
  float abstain_below = 0.0f;          // optional share in (0, 1] for choice abstention
};

struct ParsedDecisionRequest {
  nlohmann::ordered_json state;
  std::vector<DecisionFieldSpec> fields;
  std::vector<std::string> image_data_urls;
  float temperature = kDefaultDecisionTemp;
  std::string score_readout = "mean";
  float abstain_below = 0.0f;
  int set_size = 0;
};

bool plan_decision_slices(
    const std::vector<int>& positions,
    int total_tokens,
    std::vector<DecisionPrefillSlice>& out,
    std::string& err);

bool parse_systemone_request(
    const nlohmann::ordered_json& body,
    float default_temp,
    ParsedDecisionRequest& out,
    std::string& err);

bool build_intern_decision_prompt(
    const ParsedDecisionRequest& req,
    uint32_t image_tokens,
    std::string& out_prompt,
    std::string& err);

bool calibrate_decision_probabilities(
    const float* logits,
    int count,
    float temperature,
    std::vector<float>& probs);

bool build_systemone_answer(
    const DecisionFieldSpec& field,
    const float* logits,
    float temperature,
    nlohmann::ordered_json& out_answer,
    std::string& err,
    const DecisionAnswerOptions& opts = DecisionAnswerOptions{});

}  // namespace neomind_rkllm
