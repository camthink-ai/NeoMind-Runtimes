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

namespace detail {

inline void fnv1a_mix(uint64_t& h, const void* data, size_t len) {
  const auto* p = static_cast<const uint8_t*>(data);
  for (size_t i = 0; i < len; ++i) {
    h ^= static_cast<uint64_t>(p[i]);
    h *= 1099511628211ULL;
  }
}

inline void fnv1a_str(uint64_t& h, const std::string& s) {
  uint64_t sz = static_cast<uint64_t>(s.size());
  fnv1a_mix(h, &sz, sizeof(sz));
  if (!s.empty()) {
    fnv1a_mix(h, s.data(), s.size());
  }
}

inline std::string trim_ascii_ws(const std::string& s) {
  size_t b = 0;
  while (b < s.size() &&
         (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) {
    ++b;
  }
  size_t e = s.size();
  while (e > b &&
         (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' || s[e - 1] == '\n')) {
    --e;
  }
  return s.substr(b, e - b);
}

inline std::string extract_visible_message_text(const nlohmann::json& content) {
  if (content.is_string()) {
    return content.get<std::string>();
  }
  if (!content.is_array()) {
    return "";
  }
  std::string out;
  for (const auto& item : content) {
    if (item.is_string()) {
      out += item.get<std::string>();
    } else if (item.is_object()) {
      const std::string type =
          (item.contains("type") && item["type"].is_string()) ? item["type"].get<std::string>() : "";
      if (type == "text" || type == "input_text" || type.empty()) {
        if (item.contains("text") && item["text"].is_string()) {
          out += item["text"].get<std::string>();
        } else if (item.contains("content") && item["content"].is_string()) {
          out += item["content"].get<std::string>();
        }
      } else if (item.contains("text") && item["text"].is_string()) {
        out += item["text"].get<std::string>();
      }
    }
  }
  return out;
}

inline std::string canonical_tool_calls_key(const nlohmann::json& tool_calls) {
  if (!tool_calls.is_array() || tool_calls.empty()) {
    return "";
  }
  std::string out;
  for (const auto& tc : tool_calls) {
    if (!tc.is_object() || !tc.contains("function") || !tc["function"].is_object()) {
      continue;
    }
    const auto& fn = tc["function"];
    std::string name;
    if (fn.contains("name") && fn["name"].is_string()) {
      name = fn["name"].get<std::string>();
    }
    out += "<tool_call>" + name;
    if (fn.contains("arguments")) {
      nlohmann::json args = fn["arguments"];
      if (args.is_string()) {
        try {
          args = nlohmann::json::parse(args.get<std::string>());
        } catch (...) {
          args = nlohmann::json::object();
        }
      }
      if (args.is_object()) {
        // nlohmann::json iterates keys in sorted order, giving canonical representation.
        for (auto it = args.begin(); it != args.end(); ++it) {
          std::string val = it.value().is_string() ? it.value().get<std::string>() : it.value().dump();
          out += "<arg_key>" + it.key() + "</arg_key><arg_value>" + val + "</arg_value>";
        }
      }
    }
    out += "</tool_call>";
  }
  return out;
}

}  // namespace detail

// Build a canonical visible assistant turn key combining text content and normalized tool calls,
// so `content: null` and `content: ""`, client-trimmed whitespace, or differently formatted JSON
// argument strings match identically.
inline std::string canonical_assistant_visible(
    const std::string& content,
    const nlohmann::json& tool_calls) {
  return detail::trim_ascii_ws(content) + "\x1f" + detail::canonical_tool_calls_key(tool_calls);
}

// Compute a 64-bit FNV-1a hash of the conversation prefix `[0, prefix_len)` ignoring
// `reasoning_content`, so prefix keys stay stable when clients omit prior reasoning.
// Note: `enable_thinking` alters the leading `default_system` prompt ONLY on Spark
// (`!uses_chatml`); ChatML keeps `[0, prefix_len)` byte-identical across thinking toggles.
inline uint64_t hash_reasoning_prefix(
    bool uses_chatml,
    bool enable_thinking,
    const std::string& effort,
    bool json_mode,
    const std::string& json_schema,
    const nlohmann::json& tools,
    const nlohmann::json& messages,
    size_t prefix_len) {
  uint64_t h = 14695981039346656037ULL;
  const bool prefix_uses_thinking = !uses_chatml && enable_thinking;
  uint8_t flags = static_cast<uint8_t>((uses_chatml ? 1u : 0u) |
                                       (prefix_uses_thinking ? 2u : 0u) |
                                       (json_mode ? 4u : 0u));
  detail::fnv1a_mix(h, &flags, sizeof(flags));
  detail::fnv1a_str(h, effort);
  detail::fnv1a_str(h, json_schema);
  detail::fnv1a_str(h, tools.is_array() ? tools.dump() : "");

  if (!messages.is_array()) {
    return h;
  }
  const size_t n = std::min(prefix_len, messages.size());
  for (size_t i = 0; i < n; ++i) {
    const auto& m = messages[i];
    if (!m.is_object()) continue;
    const std::string raw_role =
        (m.contains("role") && m["role"].is_string()) ? m["role"].get<std::string>() : "user";
    char norm_role = 'U';
    if (raw_role == "system" || raw_role == "developer") {
      norm_role = 'S';
    } else if (raw_role == "assistant") {
      norm_role = 'A';
    } else if (raw_role == "tool" || raw_role == "function") {
      norm_role = 'T';
    }
    detail::fnv1a_mix(h, &norm_role, 1);

    const std::string content =
        m.contains("content") ? detail::extract_visible_message_text(m["content"]) : "";
    if (norm_role == 'A') {
      const nlohmann::json empty_arr = nlohmann::json::array();
      const nlohmann::json& tcs =
          (m.contains("tool_calls") && m["tool_calls"].is_array()) ? m["tool_calls"] : empty_arr;
      detail::fnv1a_str(h, canonical_assistant_visible(content, tcs));
    } else {
      detail::fnv1a_str(h, content);
    }
  }
  return h;
}

struct ReasoningTurnEntry {
  uint64_t prefix_hash = 0;
  std::string visible_key;
  std::string raw_body;
  size_t approx_tokens = 0;
};

// Bounded server-side cache of full assistant turns (`<think>...</think>...`) aligned with
// active resident NPU KV state so clients that strip `reasoning_content` can still hit KV reuse.
class ActiveReasoningCache {
 public:
  static constexpr size_t kMaxEntries = 64;

  void clear() { entries_.clear(); }

  size_t size() const { return entries_.size(); }

  void record(
      uint64_t prefix_hash,
      std::string visible_key,
      std::string raw_body,
      size_t approx_tokens) {
    if (prefix_hash == 0 || visible_key.empty() || raw_body.empty()) {
      return;
    }
    for (auto& e : entries_) {
      if (e.prefix_hash == prefix_hash) {
        e.visible_key = std::move(visible_key);
        e.raw_body = std::move(raw_body);
        e.approx_tokens = approx_tokens;
        return;
      }
    }
    if (entries_.size() >= kMaxEntries) {
      entries_.erase(entries_.begin());
    }
    entries_.push_back({prefix_hash, std::move(visible_key), std::move(raw_body), approx_tokens});
  }

  void seed(const std::vector<ReasoningTurnEntry>& entries) {
    for (const auto& e : entries) {
      record(e.prefix_hash, e.visible_key, e.raw_body, e.approx_tokens);
    }
  }

  std::unordered_map<size_t, std::string> build_overrides(
      bool uses_chatml,
      bool enable_thinking,
      const std::string& effort,
      bool json_mode,
      const std::string& json_schema,
      const nlohmann::json& tools,
      const nlohmann::json& messages,
      size_t max_replay_tokens,
      std::vector<ReasoningTurnEntry>* matched_entries = nullptr) const {
    if (matched_entries) {
      matched_entries->clear();
    }
    std::unordered_map<size_t, std::string> overrides;
    if (entries_.empty() || !messages.is_array()) {
      return overrides;
    }
    size_t injected_tokens = 0;
    const nlohmann::json empty_arr = nlohmann::json::array();

    for (size_t i = 0; i < messages.size(); ++i) {
      const auto& m = messages[i];
      if (!m.is_object()) continue;
      if (!m.contains("role") || !m["role"].is_string() ||
          m["role"].get<std::string>() != "assistant") {
        continue;
      }
      if (m.contains("reasoning_content") && m["reasoning_content"].is_string() &&
          !m["reasoning_content"].get<std::string>().empty()) {
        continue;
      }

      const uint64_t ph = hash_reasoning_prefix(
          uses_chatml, enable_thinking, effort, json_mode, json_schema, tools, messages, i);
      const std::string content =
          m.contains("content") ? detail::extract_visible_message_text(m["content"]) : "";
      const nlohmann::json& tcs =
          (m.contains("tool_calls") && m["tool_calls"].is_array()) ? m["tool_calls"] : empty_arr;
      const std::string vis = canonical_assistant_visible(content, tcs);

      for (auto it = entries_.rbegin(); it != entries_.rend(); ++it) {
        if (it->prefix_hash == ph && it->visible_key == vis) {
          if (injected_tokens + it->approx_tokens > max_replay_tokens) {
            if (matched_entries) {
              matched_entries->clear();
            }
            return {};
          }
          overrides.emplace(i, it->raw_body);
          if (matched_entries) {
            matched_entries->push_back(*it);
          }
          injected_tokens += it->approx_tokens;
          break;
        }
      }
    }
    return overrides;
  }

 private:
  std::vector<ReasoningTurnEntry> entries_;
};

}  // namespace neomind_rkllm
