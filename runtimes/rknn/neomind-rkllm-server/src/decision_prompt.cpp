// Copyright (c) 2026 CamThink. All rights reserved.
// Licensed under the CamThink NeoMind RKNN3 Runtime License (see LICENSE).
// Commercial use on non-CamThink hardware requires written authorization from CamThink.
#include "decision_prompt.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <strings.h>

namespace neomind_rkllm {

namespace {

double round4(double v) {
  return std::round(v * 10000.0) / 10000.0;
}

bool is_data_url(const std::string& url) {
  return url.rfind("data:", 0) == 0;
}

bool is_remote_or_file_url(const std::string& url) {
  return url.rfind("http://", 0) == 0 || url.rfind("https://", 0) == 0 ||
         url.rfind("file://", 0) == 0;
}

bool append_image_url(
    const std::string& url,
    std::vector<std::string>& out,
    std::string& err) {
  if (url.empty()) {
    err = "empty image URL";
    return false;
  }
  if (is_remote_or_file_url(url) || !is_data_url(url)) {
    err = "only data: URLs are supported for decision images";
    return false;
  }
  if (out.size() >= kMaxDecisionImages) {
    err = "too many images in decision request (max 8)";
    return false;
  }
  out.push_back(url);
  return true;
}

bool extract_image_entry(
    const nlohmann::ordered_json& item,
    std::vector<std::string>& out,
    std::string& err) {
  if (item.is_string()) {
    return append_image_url(item.get<std::string>(), out, err);
  }
  if (item.is_object()) {
    if (item.contains("url") && item["url"].is_string()) {
      return append_image_url(item["url"].get<std::string>(), out, err);
    }
    if (item.contains("data") && item["data"].is_string()) {
      std::string data = item["data"].get<std::string>();
      if (!is_data_url(data) && !is_remote_or_file_url(data)) {
        std::string mime = (item.contains("mime_type") && item["mime_type"].is_string())
                               ? item["mime_type"].get<std::string>()
                               : "image/jpeg";
        data = "data:" + mime + ";base64," + data;
      }
      return append_image_url(data, out, err);
    }
  }
  err = "invalid image entry in files/images array";
  return false;
}

bool extract_state_message_images(
    nlohmann::ordered_json& state,
    std::vector<std::string>& out,
    std::string& err) {
  if (!state.is_array()) {
    return true;
  }
  for (auto& msg : state) {
    if (!msg.is_object() || !msg.contains("content") || !msg["content"].is_array()) {
      continue;
    }
    for (auto& part : msg["content"]) {
      if (!part.is_object() || !part.contains("type") || !part["type"].is_string()) {
        continue;
      }
      if (part["type"].get<std::string>() != "image_url") {
        continue;
      }
      if (!part.contains("image_url")) {
        err = "image_url content part missing image_url field";
        return false;
      }
      const auto& iu = part["image_url"];
      if (iu.is_string()) {
        if (!append_image_url(iu.get<std::string>(), out, err)) return false;
      } else if (iu.is_object() && iu.contains("url") && iu["url"].is_string()) {
        if (!append_image_url(iu["url"].get<std::string>(), out, err)) return false;
      } else {
        err = "invalid image_url object in state message";
        return false;
      }
      // Strip raw base64 payload from state so it never bloats text tokenization.
      part = nlohmann::ordered_json{
          {"type", "text"},
          {"text", "[Picture " + std::to_string(out.size()) + "]"},
      };
    }
  }
  return true;
}

bool parse_finite_float(const std::string& s, float& out) {
  char* end = nullptr;
  errno = 0;
  float v = std::strtof(s.c_str(), &end);
  if (end == s.c_str() || *end != '\0' || errno == ERANGE || !std::isfinite(v)) {
    return false;
  }
  out = v;
  return true;
}

bool parse_field(
    const std::string& key,
    const nlohmann::ordered_json& q,
    DecisionFieldSpec& field,
    std::string& err) {
  if (!q.is_object() || !q.contains("type") || !q["type"].is_string()) {
    err = "question '" + key + "' missing string 'type'";
    return false;
  }
  field.key = key;
  field.type = q["type"].get<std::string>();
  if (field.type == "predicate") {
    field.type = "noul";
  }
  if (q.contains("instructions")) {
    if (!q["instructions"].is_string()) {
      err = "question '" + key + "' 'instructions' must be a string";
      return false;
    }
    field.instructions = q["instructions"].get<std::string>();
  }

  const bool has_criteria = q.contains("criteria") && !q["criteria"].is_null();
  const nlohmann::ordered_json empty_json;
  const nlohmann::ordered_json* criteria_ptr = has_criteria ? &q["criteria"] : &empty_json;
  bool effective_has_criteria = has_criteria;
  if (!effective_has_criteria && field.type == "choice") {
    if (q.contains("options") && !q["options"].is_null()) {
      criteria_ptr = &q["options"];
      effective_has_criteria = true;
    } else if (q.contains("choices") && !q["choices"].is_null()) {
      criteria_ptr = &q["choices"];
      effective_has_criteria = true;
    }
  } else if (!effective_has_criteria && field.type == "score") {
    if (q.contains("levels") && !q["levels"].is_null()) {
      criteria_ptr = &q["levels"];
      effective_has_criteria = true;
    }
  }
  const nlohmann::ordered_json& criteria = *criteria_ptr;

  if (q.contains("multiple") && !q["multiple"].is_null()) {
    if (!q["multiple"].is_boolean()) {
      err = "question '" + key + "' 'multiple' must be a boolean";
      return false;
    }
    if (q["multiple"].get<bool>()) {
      err = "question '" + key +
            "': 'multiple' is not supported by this model (supported primitives: noul, choice, score)";
      return false;
    }
  }

  if (field.type == "noul") {
    std::string no_desc = "The answer is no (negative, or disagree with the claim).";
    std::string yes_desc = "The answer is yes (affirmative, or align with the claim).";
    if (effective_has_criteria) {
      if (!criteria.is_object() || criteria.empty() || criteria.size() > 2) {
        err = "noul question '" + key + "' criteria must be a 1- or 2-key object";
        return false;
      }
      bool no_set = false;
      bool yes_set = false;
      for (auto it = criteria.begin(); it != criteria.end(); ++it) {
        if (!it.value().is_string()) {
          err = "noul question '" + key + "' criteria values must be strings";
          return false;
        }
        const std::string k = it.key();
        if (!no_set && (strcasecmp(k.c_str(), "no") == 0 ||
                        strcasecmp(k.c_str(), "false") == 0 || k == "0")) {
          no_desc = it.value().get<std::string>();
          no_set = true;
        } else if (!yes_set && (strcasecmp(k.c_str(), "yes") == 0 ||
                                strcasecmp(k.c_str(), "true") == 0 || k == "1")) {
          yes_desc = it.value().get<std::string>();
          yes_set = true;
        } else {
          err = "noul question '" + key + "' criteria keys must match no/false/0 and yes/true/1";
          return false;
        }
      }
    }
    field.options.push_back({"no", no_desc});
    field.options.push_back({"yes", yes_desc});
  } else if (field.type == "choice") {
    if (!effective_has_criteria) {
      err = "choice question '" + key + "' requires 'criteria'";
      return false;
    }
    if (criteria.is_object()) {
      for (auto it = criteria.begin(); it != criteria.end(); ++it) {
        if (!it.value().is_string()) {
          err = "choice question '" + key + "' criteria values must be strings";
          return false;
        }
        field.options.push_back({it.key(), it.value().get<std::string>()});
      }
    } else if (criteria.is_array()) {
      for (const auto& item : criteria) {
        if (item.is_string()) {
          std::string s = item.get<std::string>();
          field.options.push_back({s, s});
        } else if (item.is_object()) {
          std::string label;
          if (item.contains("value") && item["value"].is_string()) {
            label = item["value"].get<std::string>();
          } else if (item.contains("label") && item["label"].is_string()) {
            label = item["label"].get<std::string>();
          } else {
            err = "choice question '" + key + "' criteria object elements require string 'value' or 'label'";
            return false;
          }
          std::string desc = label;
          if (item.contains("description") && item["description"].is_string()) {
            desc = item["description"].get<std::string>();
          }
          field.options.push_back({std::move(label), std::move(desc)});
        } else {
          err = "choice question '" + key + "' criteria array elements must be strings or objects";
          return false;
        }
      }
    } else {
      err = "choice question '" + key + "' criteria must be an object or array";
      return false;
    }
  } else if (field.type == "score") {
    if (!effective_has_criteria) {
      err = "score question '" + key + "' requires 'criteria'";
      return false;
    }
    if (criteria.is_array()) {
      for (size_t i = 0; i < criteria.size(); ++i) {
        const auto& item = criteria[i];
        std::string desc;
        if (item.is_string()) {
          desc = item.get<std::string>();
        } else if (item.is_object()) {
          if (item.contains("description") && item["description"].is_string()) {
            desc = item["description"].get<std::string>();
          } else if (item.contains("label") && item["label"].is_string()) {
            desc = item["label"].get<std::string>();
          } else {
            err = "score question '" + key + "' criteria object elements require string 'description' or 'label'";
            return false;
          }
        } else {
          err = "score question '" + key + "' criteria array elements must be strings or objects";
          return false;
        }
        field.options.push_back({std::to_string(i), std::move(desc)});
        field.score_values.push_back(static_cast<float>(i));
      }
    } else if (criteria.is_object()) {
      for (auto it = criteria.begin(); it != criteria.end(); ++it) {
        if (!it.value().is_string()) {
          err = "score question '" + key + "' criteria values must be strings";
          return false;
        }
        float v = 0.0f;
        if (!parse_finite_float(it.key(), v)) {
          err = "score question '" + key + "' criteria key '" + it.key() + "' is not a finite number";
          return false;
        }
        field.options.push_back({it.key(), it.value().get<std::string>()});
        field.score_values.push_back(v);
      }
    } else {
      err = "score question '" + key + "' criteria must be an array or object";
      return false;
    }
  } else {
    err = "unsupported question type '" + field.type + "' for '" + key +
          "' (supported primitives: noul, choice, score)";
    return false;
  }

  if (field.options.size() < 2 || field.options.size() > kMaxDecisionOptions) {
    err = "question '" + key + "' must have between 2 and 62 options";
    return false;
  }
  return true;
}

float normalized_confidence(const std::vector<float>& probs) {
  const size_t n = probs.size();
  if (n <= 1) return 1.0f;
  float pmax = 0.0f;
  for (float p : probs) {
    if (std::isfinite(p) && p > pmax) pmax = p;
  }
  const float nf = static_cast<float>(n);
  const float c = (nf * pmax - 1.0f) / (nf - 1.0f);
  return std::max(0.0f, std::min(1.0f, c));
}

int find_abstain_option_index(const DecisionFieldSpec& field) {
  for (size_t i = 0; i < field.options.size(); ++i) {
    std::string text = field.options[i].second.empty() ? field.options[i].first
                                                       : field.options[i].second;
    const size_t start = text.find_first_not_of(" \t\r\n");
    if (start == std::string::npos) continue;
    const size_t end = text.find_last_not_of(" \t\r\n");
    text = text.substr(start, end - start + 1);
    for (char& ch : text) {
      ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    // Normalize curly apostrophe (UTF-8 E2 80 99) to ASCII apostrophe.
    for (size_t pos = text.find("\xE2\x80\x99"); pos != std::string::npos;
         pos = text.find("\xE2\x80\x99", pos + 1)) {
      text.replace(pos, 3, "'");
    }
    while (!text.empty() && (text.back() == '.' || text.back() == '!')) {
      text.pop_back();
    }
    if (text == "i don't know" || text == "i do not know" ||
        text == "i don't know the answer" || text == "i do not know the answer") {
      return static_cast<int>(i);
    }
  }
  return -1;
}

}  // namespace

bool plan_decision_slices(
    const std::vector<int>& positions,
    int total_tokens,
    std::vector<DecisionPrefillSlice>& out,
    std::string& err) {
  out.clear();
  if (positions.empty()) {
    err = "decision positions must not be empty";
    return false;
  }
  if (total_tokens <= 0) {
    err = "total_tokens must be positive";
    return false;
  }
  if (positions[0] <= 0 || positions[0] >= total_tokens) {
    err = "first decision position out of bounds";
    return false;
  }
  out.reserve(positions.size());
  out.push_back({0, positions[0], true});
  for (size_t i = 1; i < positions.size(); ++i) {
    if (positions[i] <= positions[i - 1] || positions[i] >= total_tokens) {
      err = "decision positions must be strictly increasing and within token bounds";
      return false;
    }
    out.push_back({positions[i - 1], positions[i] - positions[i - 1], false});
  }
  return true;
}

bool parse_systemone_request(
    const nlohmann::ordered_json& body,
    float default_temp,
    ParsedDecisionRequest& out,
    std::string& err) {
  out = ParsedDecisionRequest{};
  if (!body.is_object()) {
    err = "request body must be a JSON object";
    return false;
  }
  if (!body.contains("questions") || !body["questions"].is_object() ||
      body["questions"].empty()) {
    err = "'questions' must be a non-empty JSON object";
    return false;
  }
  if (body["questions"].size() > kMaxDecisionQuestions) {
    err = "too many questions (max 16)";
    return false;
  }

  if (body.contains("state")) {
    out.state = body["state"];
  } else {
    out.state = nlohmann::ordered_json(nullptr);
  }

  out.temperature =
      (std::isfinite(default_temp) && default_temp > 0.0f) ? default_temp : kDefaultDecisionTemp;
  if (body.contains("temperature") && !body["temperature"].is_null()) {
    if (!body["temperature"].is_number()) {
      err = "'temperature' must be a positive number";
      return false;
    }
    float t = body["temperature"].get<float>();
    if (!std::isfinite(t) || t <= 0.0f) {
      err = "'temperature' must be a finite positive number";
      return false;
    }
    out.temperature = t;
  }

  if (body.contains("score_readout") && !body["score_readout"].is_null()) {
    if (!body["score_readout"].is_string()) {
      err = "'score_readout' must be one of: mean, median, argmax";
      return false;
    }
    const std::string readout = body["score_readout"].get<std::string>();
    if (readout != "mean" && readout != "median" && readout != "argmax") {
      err = "'score_readout' must be one of: mean, median, argmax";
      return false;
    }
    out.score_readout = readout;
  }
  if (body.contains("abstain_below") && !body["abstain_below"].is_null()) {
    if (!body["abstain_below"].is_number()) {
      err = "'abstain_below' must be a number in (0, 1]";
      return false;
    }
    const float share = body["abstain_below"].get<float>();
    if (!std::isfinite(share) || !(share > 0.0f && share <= 1.0f)) {
      err = "'abstain_below' must be a finite number in (0, 1]";
      return false;
    }
    out.abstain_below = share;
  }
  if (body.contains("set_size") && !body["set_size"].is_null()) {
    if (!body["set_size"].is_number_integer()) {
      err = "'set_size' must be an integer >= 1";
      return false;
    }
    const int64_t sz = body["set_size"].get<int64_t>();
    if (sz < 1) {
      err = "'set_size' must be >= 1";
      return false;
    }
    out.set_size = static_cast<int>(sz);
  }

  for (auto it = body["questions"].begin(); it != body["questions"].end(); ++it) {
    DecisionFieldSpec field;
    if (!parse_field(it.key(), it.value(), field, err)) {
      return false;
    }
    out.fields.push_back(std::move(field));
  }

  if (body.contains("files") && !body["files"].is_null()) {
    if (!body["files"].is_array()) {
      err = "'files' must be an array";
      return false;
    }
    for (const auto& item : body["files"]) {
      if (!extract_image_entry(item, out.image_data_urls, err)) return false;
    }
  }
  if (body.contains("images") && !body["images"].is_null()) {
    if (!body["images"].is_array()) {
      err = "'images' must be an array";
      return false;
    }
    for (const auto& item : body["images"]) {
      if (!extract_image_entry(item, out.image_data_urls, err)) return false;
    }
  }
  if (!extract_state_message_images(out.state, out.image_data_urls, err)) {
    return false;
  }
  if (out.state.is_null() && out.image_data_urls.empty()) {
    err = "state must be provided when no images are attached";
    return false;
  }
  return true;
}

bool build_intern_decision_prompt(
    const ParsedDecisionRequest& req,
    uint32_t image_tokens,
    std::string& out_prompt,
    std::string& err) {
  out_prompt.clear();
  nlohmann::ordered_json skeleton = nlohmann::ordered_json::object();
  std::string user =
      "Return one answer for every field using the supplied answer symbols.\n\n## State\n";
  user += req.state.dump(2) + "\n## Decision schema\n";

  bool first = true;
  for (const auto& field : req.fields) {
    if (!first) user += "\n";
    first = false;
    user += field.key + ": " + field.instructions;
    for (size_t i = 0; i < field.options.size(); ++i) {
      user += "\n    ";
      user.push_back(kDecisionSymbols[i]);
      user += " = " + field.options[i].first + ": " + field.options[i].second;
    }
    skeleton[field.key] = "<decision>";
  }

  if (user.find("<decision>") != std::string::npos) {
    err = "input text must not contain literal '<decision>' marker";
    return false;
  }
  if (user.find("<|im_start|>") != std::string::npos ||
      user.find("<|im_end|>") != std::string::npos) {
    err = "input text must not contain ChatML role markers";
    return false;
  }

  std::string prompt = std::string("<|im_start|>system\n") + kDecisionSystemPrompt +
                       "<|im_end|>\n<|im_start|>user\n";
  for (size_t i = 0; i < req.image_data_urls.size(); ++i) {
    prompt += "Picture " + std::to_string(i + 1) + ": <|vision_start|>";
    for (uint32_t j = 0; j < image_tokens; ++j) {
      prompt += "<|image_pad|>";
    }
    prompt += "<|vision_end|>";
  }
  prompt += user + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n" +
            skeleton.dump(4) + "<|im_end|>\n";
  out_prompt = std::move(prompt);
  return true;
}

bool calibrate_decision_probabilities(
    const float* logits,
    int count,
    float temperature,
    std::vector<float>& probs) {
  if (!logits || count <= 0 || static_cast<size_t>(count) > kMaxDecisionOptions ||
      !std::isfinite(temperature) || temperature <= 0.0f) {
    return false;
  }
  probs.assign(static_cast<size_t>(count), 0.0f);
  float maximum = logits[0];
  for (int i = 0; i < count; ++i) {
    if (!std::isfinite(logits[i])) return false;
    if (logits[i] > maximum) maximum = logits[i];
  }

  std::vector<float> raw(static_cast<size_t>(count), 0.0f);
  float total = 0.0f;
  for (int i = 0; i < count; ++i) {
    raw[static_cast<size_t>(i)] = std::exp(logits[i] - maximum);
    total += raw[static_cast<size_t>(i)];
  }
  if (!(total > 0.0f) || !std::isfinite(total)) return false;

  std::vector<float> logs(static_cast<size_t>(count), -std::numeric_limits<float>::infinity());
  float max_log = -std::numeric_limits<float>::infinity();
  for (int i = 0; i < count; ++i) {
    raw[static_cast<size_t>(i)] /= total;
    probs[static_cast<size_t>(i)] = raw[static_cast<size_t>(i)];
    if (raw[static_cast<size_t>(i)] > 0.0f) {
      logs[static_cast<size_t>(i)] = std::log(raw[static_cast<size_t>(i)]);
      if (logs[static_cast<size_t>(i)] > max_log) max_log = logs[static_cast<size_t>(i)];
    }
  }
  if (temperature == 1.0f) {
    return true;
  }

  float sum = 0.0f;
  for (int i = 0; i < count; ++i) {
    float v = std::exp((logs[static_cast<size_t>(i)] - max_log) / temperature);
    probs[static_cast<size_t>(i)] = v;
    sum += v;
  }
  if (!(sum > 0.0f) || !std::isfinite(sum)) return false;
  for (int i = 0; i < count; ++i) {
    probs[static_cast<size_t>(i)] /= sum;
  }
  return true;
}

bool build_systemone_answer(
    const DecisionFieldSpec& field,
    const float* logits,
    float temperature,
    nlohmann::ordered_json& out_answer,
    std::string& err,
    const DecisionAnswerOptions& opts) {
  const int n = static_cast<int>(field.options.size());
  std::vector<float> probs;
  if (!calibrate_decision_probabilities(logits, n, temperature, probs)) {
    err = "failed to calibrate probabilities for question '" + field.key + "'";
    return false;
  }

  out_answer = nlohmann::ordered_json::object();
  out_answer["type"] = field.type;

  if (field.type == "noul") {
    // Match upstream llama.cpp & neomind-core: omit `confidence` on `noul`.
    out_answer["noul"] = round4(probs[1]);
    return true;
  }

  size_t best = 0;
  nlohmann::ordered_json prob_map = nlohmann::ordered_json::object();
  nlohmann::ordered_json legend = nlohmann::ordered_json::object();
  double expected = 0.0;
  for (size_t i = 0; i < field.options.size(); ++i) {
    prob_map[field.options[i].first] = round4(probs[i]);
    if (i > 0 && (probs[i] > probs[best] ||
                  (probs[i] == probs[best] &&
                   field.options[i].first < field.options[best].first))) {
      best = i;
    }
    if (field.type == "score") {
      expected += static_cast<double>(field.score_values[i]) * static_cast<double>(probs[i]);
      legend[field.options[i].first] = field.options[i].second;
    }
  }

  if (field.type == "choice") {
    const int abstain = (opts.abstain_below > 0.0f) ? find_abstain_option_index(field) : -1;
    if (abstain >= 0) {
      double total_other = 0.0;
      double p_max_other = 0.0;
      for (size_t i = 0; i < field.options.size(); ++i) {
        if (static_cast<int>(i) != abstain) {
          total_other += static_cast<double>(probs[i]);
          if (static_cast<double>(probs[i]) > p_max_other) {
            p_max_other = static_cast<double>(probs[i]);
          }
        }
      }
      if (total_other <= 0.0 || p_max_other < static_cast<double>(opts.abstain_below) * total_other) {
        best = static_cast<size_t>(abstain);
      }
    }
    const double conf = (abstain >= 0) ? round4(probs[best]) : round4(normalized_confidence(probs));
    out_answer["choice"] = field.options[best].first;
    out_answer["probabilities"] = std::move(prob_map);
    out_answer["confidence"] = conf;
    return true;
  }

  if (field.type == "score") {
    double score_val = expected;
    if (opts.score_readout == "median") {
      double mass = 0.0;
      size_t level = field.options.size() - 1;
      for (size_t i = 0; i < field.options.size() && mass < 0.5; ++i) {
        mass += static_cast<double>(probs[i]);
        level = i;
      }
      score_val = static_cast<double>(field.score_values[level]);
    } else if (opts.score_readout == "argmax") {
      score_val = static_cast<double>(field.score_values[best]);
    }
    if (!std::isfinite(score_val)) {
      err = "score exceeds finite range for question '" + field.key + "'";
      return false;
    }
    out_answer["score"] = round4(score_val);
    out_answer["probabilities"] = std::move(prob_map);
    out_answer["legend"] = std::move(legend);
    out_answer["confidence"] = round4(normalized_confidence(probs));
    return true;
  }

  err = "unsupported field type '" + field.type + "'";
  return false;
}

}  // namespace neomind_rkllm
