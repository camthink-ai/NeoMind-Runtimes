// Copyright (c) 2026 CamThink. All rights reserved.
// Licensed under the CamThink NeoMind RKNN3 Runtime License (see LICENSE).
// Commercial use on non-CamThink hardware requires written authorization from CamThink.
#include "chat_prompt.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <thread>
#include <vector>

namespace neomind_rkllm {

namespace {

constexpr const char* kBos = "<\xEF\xBD\x9Cstart\xE2\x96\x81of\xE2\x96\x81sentence\xEF\xBD\x9C>";
constexpr const char* kEos = "<\xEF\xBD\x9C" "end\xE2\x96\x81of\xE2\x96\x81sentence\xEF\xBD\x9C>";
constexpr const char* kRoleSys = "<|System|>";
constexpr const char* kRoleUser = "<|User|>";
constexpr const char* kRoleBot = "<|Bot|>";
constexpr const char* kRoleTool = "<|Tool|>";

bool is_system_role(const std::string& role) {
  return role == "system" || role == "developer";
}

bool is_tool_role(const std::string& role) {
  return role == "tool" || role == "function";
}

bool is_disallowed_remote_url(const std::string& url) {
  auto starts_ci = [&](const char* prefix) {
    size_t n = std::strlen(prefix);
    if (url.size() < n) return false;
    for (size_t i = 0; i < n; ++i) {
      char a = url[i];
      if (a >= 'A' && a <= 'Z') a = static_cast<char>(a - 'A' + 'a');
      if (a != prefix[i]) return false;
    }
    return true;
  };
  return starts_ci("http://") || starts_ci("https://") || starts_ci("file://");
}

std::string build_json_mode_instruction(const SparkPromptOptions& opts) {
  if (!opts.json_mode) {
    return "";
  }
  std::string out = "\nRespond with a valid JSON object only. Do not wrap in markdown code fences.";
  if (!opts.json_schema_hint.empty()) {
    out += "\nJSON Schema: " + opts.json_schema_hint;
  }
  return out;
}

std::string extract_text_content(
    const nlohmann::json& content,
    const std::string& image_placeholder,
    std::vector<std::string>& images,
    std::vector<std::string>& audios,
    bool& ok,
    std::string& err) {
  if (content.is_string()) {
    return content.get<std::string>();
  }
  if (content.is_null()) {
    return "";
  }
  if (content.is_array()) {
    std::string out;
    auto push_image = [&](std::string url) -> bool {
      if (url.empty()) {
        ok = false;
        err = "image block missing non-empty image payload";
        return false;
      }
      if (is_disallowed_remote_url(url)) {
        ok = false;
        err = "remote or file:// image URLs are not supported; pass a base64 data URI";
        return false;
      }
      images.push_back(std::move(url));
      out += image_placeholder;
      return true;
    };

    for (const auto& item : content) {
      if (item.is_string()) {
        out += item.get<std::string>();
      } else if (item.is_object()) {
        const std::string type =
            (item.contains("type") && item["type"].is_string()) ? item["type"].get<std::string>() : "";
        if (type == "image_url" && item.contains("image_url")) {
          std::string url;
          if (item["image_url"].is_string()) {
            url = item["image_url"].get<std::string>();
          } else if (item["image_url"].is_object() && item["image_url"].contains("url") &&
                     item["image_url"]["url"].is_string()) {
            url = item["image_url"]["url"].get<std::string>();
          }
          if (!push_image(std::move(url))) return "";
        } else if (type == "input_image") {
          std::string url;
          if (item.contains("image_url")) {
            if (item["image_url"].is_string()) {
              url = item["image_url"].get<std::string>();
            } else if (item["image_url"].is_object() && item["image_url"].contains("url") &&
                       item["image_url"]["url"].is_string()) {
              url = item["image_url"]["url"].get<std::string>();
            }
          } else if (item.contains("image") && item["image"].is_string()) {
            url = item["image"].get<std::string>();
          } else if (item.contains("url") && item["url"].is_string()) {
            url = item["url"].get<std::string>();
          }
          if (!push_image(std::move(url))) return "";
        } else if (type == "image") {
          std::string url;
          if (item.contains("source") && item["source"].is_object()) {
            const auto& src = item["source"];
            const std::string stype =
                (src.contains("type") && src["type"].is_string()) ? src["type"].get<std::string>() : "";
            if (stype == "base64" && src.contains("data") && src["data"].is_string()) {
              std::string data = src["data"].get<std::string>();
              if (!data.empty() && data.rfind("data:", 0) != 0 &&
                  src.contains("media_type") && src["media_type"].is_string()) {
                url = "data:" + src["media_type"].get<std::string>() + ";base64," + data;
              } else {
                url = std::move(data);
              }
            } else if (src.contains("url") && src["url"].is_string()) {
              url = src["url"].get<std::string>();
            }
          } else if (item.contains("image") && item["image"].is_string()) {
            url = item["image"].get<std::string>();
          } else if (item.contains("url") && item["url"].is_string()) {
            url = item["url"].get<std::string>();
          }
          if (!push_image(std::move(url))) return "";
        } else if (type == "input_audio") {
          std::string data;
          if (item.contains("input_audio") && item["input_audio"].is_object() &&
              item["input_audio"].contains("data") && item["input_audio"]["data"].is_string()) {
            data = item["input_audio"]["data"].get<std::string>();
          } else if (item.contains("data") && item["data"].is_string()) {
            data = item["data"].get<std::string>();
          }
          if (data.empty()) {
            ok = false;
            err = "input_audio block missing non-empty data";
            return "";
          }
          audios.push_back(std::move(data));
        } else if (type == "text" || type == "input_text" || type.empty()) {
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
  ok = false;
  err = "message content must be a string, null, or array of content blocks";
  return "";
}

std::string format_assistant_tool_calls(const nlohmann::json& msg) {
  if (!msg.contains("tool_calls") || !msg["tool_calls"].is_array()) {
    return "";
  }
  std::string out;
  for (const auto& tc : msg["tool_calls"]) {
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

std::string format_tools_section(const nlohmann::json& tools, const SparkPromptOptions& opts) {
  if (!tools.is_array() || tools.empty() || opts.tool_choice == "none") {
    return "";
  }
  std::string out = "\n\n## Tools\nYou have access to the following functions:\n<tools>";
  bool any = false;
  for (const auto& t : tools) {
    if (t.is_object() && t.contains("function") && t["function"].is_object()) {
      out += "\n" + t["function"].dump();
      any = true;
    }
  }
  if (!any) {
    return "";
  }
  out += "\n</tools>";
  // Note: tool_choice=required / named tool forcing is applied solely via assistant tail
  // prefilling (<tool_call>...) in format_spark_prompt / format_chatml_prompt so the
  // system+tools KV prefix stays byte-identical across auto and required tool rounds.
  return out;
}

}  // namespace

SparkPromptResult format_spark_prompt(
    const nlohmann::json& messages,
    const nlohmann::json& tools,
    const SparkPromptOptions& opts) {
  SparkPromptResult res;
  if (!messages.is_array() || messages.empty()) {
    res.ok = false;
    res.error = "'messages' must be a non-empty array";
    return res;
  }

  const std::string effort = (opts.reasoning_effort == "low") ? "low" : "high";
  std::string default_system = "you are a helpful assistant.";
  if (opts.enable_thinking) {
    default_system +=
        "\n`thinking_effort` guides on how much to think in your thinking channel "
        "(not including the response channel), supported values include `low` and `high`.\n"
        "Now the system is invoked with `thinking_effort=" + effort + "`.";
  }

  std::string initial_system;
  if (messages[0].is_object() && messages[0].contains("role") && messages[0]["role"].is_string() &&
      is_system_role(messages[0]["role"].get<std::string>()) && messages[0].contains("content")) {
    bool content_ok = true;
    std::string content_err;
    initial_system = extract_text_content(
        messages[0]["content"], opts.image_placeholder, res.images, res.audios, content_ok, content_err);
    if (!content_ok) {
      res.ok = false;
      res.error = content_err;
      return res;
    }
  }

  const std::string tools_block = format_tools_section(tools, opts);
  res.parse_tools = !tools_block.empty();

  std::string prompt;
  prompt.reserve(4096);
  prompt += kBos;
  prompt += kRoleSys;
  prompt += "\n";
  prompt += default_system;
  prompt += build_json_mode_instruction(opts);
  prompt += tools_block;
  if (!initial_system.empty()) {
    prompt += "\n\n";
    prompt += initial_system;
  }
  prompt += kEos;

  struct Segment {
    std::string role_marker;
    std::string body;
  };
  std::vector<Segment> turns;
  turns.reserve(messages.size());

  for (size_t i = 0; i < messages.size(); ++i) {
    const auto& m = messages[i];
    if (!m.is_object()) {
      res.ok = false;
      res.error = "each message must be a JSON object";
      return res;
    }
    const std::string role =
        (m.contains("role") && m["role"].is_string()) ? m["role"].get<std::string>() : "user";
    if (is_system_role(role) && i == 0) {
      continue;
    }

    bool content_ok = true;
    std::string content_err;
    std::string content =
        m.contains("content")
            ? extract_text_content(
                  m["content"], opts.image_placeholder, res.images, res.audios, content_ok, content_err)
            : "";
    if (!content_ok) {
      res.ok = false;
      res.error = content_err;
      return res;
    }

    if (is_system_role(role)) {
      turns.push_back({kRoleSys, "\n" + content});
    } else if (role == "assistant") {
      if (opts.assistant_body_overrides) {
        auto oit = opts.assistant_body_overrides->find(i);
        if (oit != opts.assistant_body_overrides->end()) {
          turns.push_back({kRoleBot, oit->second});
          continue;
        }
      }
      std::string rc;
      if (m.contains("reasoning_content") && m["reasoning_content"].is_string()) {
        rc = m["reasoning_content"].get<std::string>();
      }
      std::string body;
      if (!rc.empty()) {
        body = "<think>" + rc + "</think>" + content + format_assistant_tool_calls(m);
      } else {
        body = "</think>" + content + format_assistant_tool_calls(m);
      }
      turns.push_back({kRoleBot, std::move(body)});
    } else if (is_tool_role(role)) {
      std::string wrapped = "<tool_response>" + content + "</tool_response>";
      if (!turns.empty() && turns.back().role_marker == kRoleTool) {
        turns.back().body += wrapped;
      } else {
        turns.push_back({kRoleTool, std::move(wrapped)});
      }
    } else {
      turns.push_back({kRoleUser, std::move(content)});
    }
  }

  if (turns.empty()) {
    res.ok = false;
    res.error = "no non-system messages provided";
    return res;
  }

  for (const auto& t : turns) {
    prompt += kBos;
    prompt += t.role_marker;
    prompt += t.body;
    prompt += kEos;
  }

  if (turns.back().role_marker != kRoleBot) {
    prompt += kBos;
    prompt += kRoleBot;
    if (opts.require_tool && res.parse_tools) {
      prompt += "</think>";
      res.start_in_thinking = false;
      res.prefilled_prefix = "<tool_call>" + opts.forced_tool_name;
      prompt += res.prefilled_prefix;
    } else if (opts.enable_thinking) {
      prompt += "<think>";
      res.start_in_thinking = true;
    } else {
      prompt += "</think>";
      res.start_in_thinking = false;
    }
  }

  res.text = std::move(prompt);
  return res;
}

SparkPromptResult format_chatml_prompt(
    const nlohmann::json& messages,
    const nlohmann::json& tools,
    const SparkPromptOptions& opts) {
  SparkPromptResult res;
  if (!messages.is_array() || messages.empty()) {
    res.ok = false;
    res.error = "'messages' must be a non-empty array";
    return res;
  }

  const std::string tools_block = format_tools_section(tools, opts);
  res.parse_tools = !tools_block.empty();

  std::string initial_system;
  if (messages[0].is_object() && messages[0].contains("role") && messages[0]["role"].is_string() &&
      is_system_role(messages[0]["role"].get<std::string>()) && messages[0].contains("content")) {
    bool ok = true;
    std::string err;
    initial_system = extract_text_content(
        messages[0]["content"], opts.image_placeholder, res.images, res.audios, ok, err);
    if (!ok) {
      res.ok = false;
      res.error = err;
      return res;
    }
  }

  std::string prompt;
  prompt.reserve(4096);
  std::string sys_body = initial_system.empty() ? "You are a helpful assistant." : initial_system;
  sys_body += build_json_mode_instruction(opts);
  if (!tools_block.empty()) {
    sys_body += tools_block;
  }
  prompt += "<|im_start|>system\n" + sys_body + "<|im_end|>\n";

  bool ended_with_assistant = false;
  bool any_non_system = false;
  for (size_t i = 0; i < messages.size(); ++i) {
    const auto& m = messages[i];
    if (!m.is_object()) {
      res.ok = false;
      res.error = "each message must be a JSON object";
      return res;
    }
    const std::string role =
        (m.contains("role") && m["role"].is_string()) ? m["role"].get<std::string>() : "user";
    if (is_system_role(role) && i == 0) {
      continue;
    }
    any_non_system = true;

    bool ok = true;
    std::string err;
    std::string content =
        m.contains("content")
            ? extract_text_content(
                  m["content"], opts.image_placeholder, res.images, res.audios, ok, err)
            : "";
    if (!ok) {
      res.ok = false;
      res.error = err;
      return res;
    }

    if (is_system_role(role)) {
      prompt += "<|im_start|>system\n" + content + "<|im_end|>\n";
      ended_with_assistant = false;
    } else if (role == "assistant") {
      if (opts.assistant_body_overrides) {
        auto oit = opts.assistant_body_overrides->find(i);
        if (oit != opts.assistant_body_overrides->end()) {
          prompt += "<|im_start|>assistant\n" + oit->second + "<|im_end|>\n";
          ended_with_assistant = true;
          continue;
        }
      }
      std::string rc;
      if (m.contains("reasoning_content") && m["reasoning_content"].is_string()) {
        rc = m["reasoning_content"].get<std::string>();
      }
      std::string body = (!rc.empty() ? ("<think>" + rc + "</think>") : "") + content +
                         format_assistant_tool_calls(m);
      prompt += "<|im_start|>assistant\n" + body + "<|im_end|>\n";
      ended_with_assistant = true;
    } else if (is_tool_role(role)) {
      prompt += "<|im_start|>user\n<tool_response>" + content + "</tool_response><|im_end|>\n";
      ended_with_assistant = false;
    } else {
      prompt += "<|im_start|>user\n" + content + "<|im_end|>\n";
      ended_with_assistant = false;
    }
  }

  if (!any_non_system) {
    res.ok = false;
    res.error = "no non-system messages provided";
    return res;
  }

  if (!ended_with_assistant) {
    prompt += "<|im_start|>assistant\n";
    if (opts.require_tool && res.parse_tools) {
      if (opts.enable_thinking) {
        prompt += "<think>\n</think>\n";
      }
      res.start_in_thinking = false;
      if (!opts.forced_tool_name.empty()) {
        res.prefilled_prefix =
            "<tool_call>\n{\"name\": \"" + opts.forced_tool_name + "\", \"arguments\": ";
      } else {
        res.prefilled_prefix = "<tool_call>\n{\"name\": \"";
      }
      prompt += res.prefilled_prefix;
    } else if (opts.enable_thinking) {
      prompt += "<think>\n";
      res.start_in_thinking = true;
    } else {
      res.start_in_thinking = false;
    }
  }

  res.text = std::move(prompt);
  return res;
}

bool apply_llama_image_data(
    const nlohmann::json& image_data,
    SparkPromptResult& res,
    const std::string& placeholder) {
  if (image_data.is_null()) {
    return true;
  }
  if (!image_data.is_array()) {
    res.ok = false;
    res.error = "'image_data' must be an array";
    return false;
  }
  if (image_data.empty()) {
    return true;
  }

  struct Entry {
    std::string tag;
    std::string data;
  };
  std::vector<Entry> entries;
  entries.reserve(image_data.size());
  for (const auto& item : image_data) {
    if (!item.is_object() || !item.contains("id") || !item["id"].is_number_integer() ||
        !item.contains("data") || !item["data"].is_string()) {
      res.ok = false;
      res.error = "each image_data entry must have integer 'id' and string 'data'";
      return false;
    }
    int64_t id = item["id"].get<int64_t>();
    std::string data = item["data"].get<std::string>();
    if (data.empty()) {
      res.ok = false;
      res.error = "image_data entry has empty 'data'";
      return false;
    }
    if (is_disallowed_remote_url(data)) {
      res.ok = false;
      res.error = "remote or file:// image URLs are not supported; pass a base64 data URI";
      return false;
    }
    entries.push_back({"[img-" + std::to_string(id) + "]", std::move(data)});
  }

  std::string out;
  out.reserve(res.text.size());
  size_t pos = 0;
  while (pos < res.text.size()) {
    size_t best_pos = std::string::npos;
    size_t best_idx = 0;
    for (size_t idx = 0; idx < entries.size(); ++idx) {
      size_t found = res.text.find(entries[idx].tag, pos);
      if (found != std::string::npos && (best_pos == std::string::npos || found < best_pos)) {
        best_pos = found;
        best_idx = idx;
      }
    }
    if (best_pos == std::string::npos) {
      out.append(res.text, pos, res.text.size() - pos);
      break;
    }
    out.append(res.text, pos, best_pos - pos);
    out += placeholder;
    res.images.push_back(entries[best_idx].data);
    pos = best_pos + entries[best_idx].tag.size();
  }
  res.text = std::move(out);
  return true;
}

bool base64_decode(const std::string& input, std::vector<uint8_t>& out) {
  static const std::array<int8_t, 256> kDec = []() {
    std::array<int8_t, 256> t;
    t.fill(-1);
    for (int i = 0; i < 26; ++i) t[static_cast<size_t>('A' + i)] = static_cast<int8_t>(i);
    for (int i = 0; i < 26; ++i) t[static_cast<size_t>('a' + i)] = static_cast<int8_t>(26 + i);
    for (int i = 0; i < 10; ++i) t[static_cast<size_t>('0' + i)] = static_cast<int8_t>(52 + i);
    t[static_cast<size_t>('+')] = 62;
    t[static_cast<size_t>('-')] = 62;  // url-safe variant
    t[static_cast<size_t>('/')] = 63;
    t[static_cast<size_t>('_')] = 63;  // url-safe variant
    return t;
  }();

  size_t start = 0;
  if (input.rfind("data:", 0) == 0) {
    size_t comma = input.find(',');
    if (comma == std::string::npos) {
      return false;
    }
    start = comma + 1;
  }

  out.clear();
  out.reserve((input.size() - start) * 3 / 4);
  uint32_t buf = 0;
  int bits = 0;
  for (size_t i = start; i < input.size(); ++i) {
    unsigned char c = static_cast<unsigned char>(input[i]);
    if (c == '=') {
      break;
    }
    if (c == ' ' || c == '\n' || c == '\r' || c == '\t') {
      continue;
    }
    int8_t v = kDec[c];
    if (v < 0) {
      out.clear();
      return false;
    }
    buf = (buf << 6) | static_cast<uint32_t>(v);
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      out.push_back(static_cast<uint8_t>((buf >> bits) & 0xFFu));
    }
  }
  return !out.empty();
}

void resize_rgb_bilinear(
    const uint8_t* src,
    int sw,
    int sh,
    uint8_t* dst,
    int dw,
    int dh) {
  if (!src || !dst || sw <= 0 || sh <= 0 || dw <= 0 || dh <= 0) {
    return;
  }
  if (sw == dw && sh == dh) {
    std::memcpy(dst, src, static_cast<size_t>(dw) * static_cast<size_t>(dh) * 3u);
    return;
  }
  const float sx_scale = static_cast<float>(sw) / static_cast<float>(dw);
  const float sy_scale = static_cast<float>(sh) / static_cast<float>(dh);
  const float max_sx = static_cast<float>(sw - 1);
  const float max_sy = static_cast<float>(sh - 1);

  std::vector<int> x0_tbl(static_cast<size_t>(dw));
  std::vector<int> x1_tbl(static_cast<size_t>(dw));
  std::vector<int> wx_tbl(static_cast<size_t>(dw));
  for (int dx = 0; dx < dw; ++dx) {
    float fx = (static_cast<float>(dx) + 0.5f) * sx_scale - 0.5f;
    fx = std::clamp(fx, 0.0f, max_sx);
    int x0 = static_cast<int>(fx);
    int x1 = (x0 + 1 < sw) ? (x0 + 1) : (sw - 1);
    int wx = static_cast<int>((fx - static_cast<float>(x0)) * 2048.0f + 0.5f);
    x0_tbl[static_cast<size_t>(dx)] = x0 * 3;
    x1_tbl[static_cast<size_t>(dx)] = x1 * 3;
    wx_tbl[static_cast<size_t>(dx)] = std::clamp(wx, 0, 2048);
  }

  std::vector<int> y0_tbl(static_cast<size_t>(dh));
  std::vector<int> y1_tbl(static_cast<size_t>(dh));
  std::vector<int> wy_tbl(static_cast<size_t>(dh));
  for (int dy = 0; dy < dh; ++dy) {
    float fy = (static_cast<float>(dy) + 0.5f) * sy_scale - 0.5f;
    fy = std::clamp(fy, 0.0f, max_sy);
    int y0 = static_cast<int>(fy);
    int y1 = (y0 + 1 < sh) ? (y0 + 1) : (sh - 1);
    int wy = std::clamp(static_cast<int>((fy - static_cast<float>(y0)) * 2048.0f + 0.5f), 0, 2048);
    y0_tbl[static_cast<size_t>(dy)] = y0;
    y1_tbl[static_cast<size_t>(dy)] = y1;
    wy_tbl[static_cast<size_t>(dy)] = wy;
  }

  const size_t src_row_stride = static_cast<size_t>(sw) * 3u;
  auto render_rows = [&](int y_begin, int y_end) {
    for (int dy = y_begin; dy < y_end; ++dy) {
      const int y0 = y0_tbl[static_cast<size_t>(dy)];
      const int y1 = y1_tbl[static_cast<size_t>(dy)];
      const int wy = wy_tbl[static_cast<size_t>(dy)];
      const int inv_wy = 2048 - wy;

      const uint8_t* row0 = src + static_cast<size_t>(y0) * src_row_stride;
      const uint8_t* row1 = src + static_cast<size_t>(y1) * src_row_stride;
      uint8_t* out_row = dst + static_cast<size_t>(dy) * static_cast<size_t>(dw) * 3u;

      for (int dx = 0; dx < dw; ++dx) {
        const int x0_off = x0_tbl[static_cast<size_t>(dx)];
        const int x1_off = x1_tbl[static_cast<size_t>(dx)];
        const int wx = wx_tbl[static_cast<size_t>(dx)];
        const int inv_wx = 2048 - wx;
        const uint8_t* p00 = row0 + x0_off;
        const uint8_t* p01 = row0 + x1_off;
        const uint8_t* p10 = row1 + x0_off;
        const uint8_t* p11 = row1 + x1_off;
        uint8_t* out = out_row + static_cast<size_t>(dx) * 3u;
        for (int c = 0; c < 3; ++c) {
          const int top = static_cast<int>(p00[c]) * inv_wx + static_cast<int>(p01[c]) * wx;
          const int bot = static_cast<int>(p10[c]) * inv_wx + static_cast<int>(p11[c]) * wx;
          const int val = (top * inv_wy + bot * wy + (1 << 21)) >> 22;
          out[c] = static_cast<uint8_t>(std::clamp(val, 0, 255));
        }
      }
    }
  };

  if (static_cast<int64_t>(dw) * static_cast<int64_t>(dh) >= 65536 && dh >= 64) {
    const int mid = dh / 2;
    std::thread worker(render_rows, 0, mid);
    render_rows(mid, dh);
    worker.join();
  } else {
    render_rows(0, dh);
  }
}

}  // namespace neomind_rkllm
