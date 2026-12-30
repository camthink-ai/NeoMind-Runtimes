// Copyright (c) 2026 CamThink. All rights reserved.
// Licensed under the CamThink NeoMind RKNN3 Runtime License (see LICENSE).
// Commercial use on non-CamThink hardware requires written authorization from CamThink.
#include "d1_decision.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <set>
#include <sstream>
#include <strings.h>
#include <thread>
#include <unordered_set>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace neomind_rkllm {

namespace {

constexpr const char* kD1Break = "\xE2\x80\x8B";  // U+200B zero-width space
constexpr const char* kD1ImStart = "<|im_start|>";
constexpr const char* kD1ImEnd = "<|im_end|>";
constexpr const char* kD1Bos = "<|startoftext|>";
constexpr const char* kD1VisionStart = "<|vision_start|>";
constexpr const char* kD1VisionEnd = "<|vision_end|>";
constexpr const char* kD1ImageTok = "<|image|>";
constexpr const char* kD1Lead = "<think></think>";
constexpr size_t kHaltonDraws = 512;

double round4(double v) {
  return std::round(v * 10000.0) / 10000.0;
}

double round3(double v) {
  return std::round(v * 1000.0) / 1000.0;
}

std::string rstrip_ws(const std::string& s) {
  size_t end = s.size();
  while (end > 0 && std::isspace(static_cast<unsigned char>(s[end - 1]))) {
    --end;
  }
  return s.substr(0, end);
}

std::string trim_ws(const std::string& s) {
  size_t start = 0;
  while (start < s.size() && std::isspace(static_cast<unsigned char>(s[start]))) {
    ++start;
  }
  size_t end = s.size();
  while (end > start && std::isspace(static_cast<unsigned char>(s[end - 1]))) {
    --end;
  }
  return s.substr(start, end - start);
}

std::string format_g(double v) {
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.12g", v);
  return std::string(buf);
}

bool is_data_url(const std::string& url) {
  return url.rfind("data:", 0) == 0;
}

bool is_remote_or_file_url(const std::string& url) {
  return url.rfind("http://", 0) == 0 || url.rfind("https://", 0) == 0 ||
         url.rfind("file://", 0) == 0;
}

bool append_d1_image_url(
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
  if (out.size() >= static_cast<size_t>(kD1MaxImages)) {
    err = "too many images in decision request (max 8)";
    return false;
  }
  out.push_back(url);
  return true;
}

bool extract_d1_image_entry(
    const nlohmann::ordered_json& item,
    std::vector<std::string>& out,
    std::string& err) {
  if (item.is_string()) {
    return append_d1_image_url(item.get<std::string>(), out, err);
  }
  if (item.is_object()) {
    if (item.contains("type") && item["type"].is_string() &&
        item["type"].get<std::string>() == "image_url" &&
        item.contains("image_url")) {
      const auto& iu = item["image_url"];
      if (iu.is_string()) {
        return append_d1_image_url(iu.get<std::string>(), out, err);
      }
      if (iu.is_object() && iu.contains("url") && iu["url"].is_string()) {
        return append_d1_image_url(iu["url"].get<std::string>(), out, err);
      }
      err = "invalid image_url entry in media/files/images";
      return false;
    }
    if (item.contains("url") && item["url"].is_string()) {
      return append_d1_image_url(item["url"].get<std::string>(), out, err);
    }
    if (item.contains("data") && item["data"].is_string()) {
      std::string data = item["data"].get<std::string>();
      if (!is_data_url(data) && !is_remote_or_file_url(data)) {
        std::string mime = (item.contains("mime_type") && item["mime_type"].is_string())
                               ? item["mime_type"].get<std::string>()
                               : "image/jpeg";
        data = "data:" + mime + ";base64," + data;
      }
      return append_d1_image_url(data, out, err);
    }
  }
  err = "invalid image entry in files/images/media array";
  return false;
}

bool extract_state_message_images(
    nlohmann::ordered_json& state,
    std::vector<std::string>& out,
    std::string& err) {
  if (!state.is_array()) return true;
  for (auto& msg : state) {
    if (!msg.is_object() || !msg.contains("content") || !msg["content"].is_array()) continue;
    for (auto& part : msg["content"]) {
      if (!part.is_object() || !part.contains("type") || !part["type"].is_string()) continue;
      if (part["type"].get<std::string>() != "image_url") continue;
      if (!extract_d1_image_entry(part, out, err)) return false;
      part = nlohmann::ordered_json{
          {"type", "text"},
          {"text", "[Picture " + std::to_string(out.size()) + "]"},
      };
    }
  }
  return true;
}

std::string d1_cal_bucket(const std::string& kind, size_t k) {
  if (kind == "noul") return "noul";
  if (kind == "score") return "score:" + std::to_string(k);
  if (k <= 3) return "choice:small";
  if (k <= 8) return "choice:mid";
  if (k <= 26) return "choice:large";
  return "choice:inventory";
}

double interp_knots(const std::vector<std::pair<double, double>>& knots, double value, bool invert) {
  if (knots.empty()) return value;
  auto get_x = [&](size_t i) { return invert ? knots[i].second : knots[i].first; };
  auto get_y = [&](size_t i) { return invert ? knots[i].first : knots[i].second; };
  if (value <= get_x(0)) return get_y(0);
  const size_t last = knots.size() - 1;
  if (value >= get_x(last)) return get_y(last);
  size_t lo = 0;
  size_t hi = last;
  while (lo + 1 < hi) {
    size_t mid = lo + (hi - lo) / 2;
    if (get_x(mid) < value) lo = mid;
    else hi = mid;
  }
  const double a = get_x(lo), b = get_x(hi);
  const double pa = get_y(lo), pb = get_y(hi);
  if (b == a) return pa;
  return pa + (value - a) * (pb - pa) / (b - a);
}

std::vector<int32_t> single_token_ids(const D1TokenizerView& tok, const std::vector<std::string>& forms) {
  std::vector<int32_t> out;
  std::unordered_set<int32_t> seen;
  for (const auto& f : forms) {
    auto ids = tok.encode(f);
    if (ids.size() == 1 && seen.insert(ids[0]).second) {
      out.push_back(ids[0]);
    }
  }
  return out;
}

std::vector<std::string> build_fallback_pool() {
  std::vector<std::string> pool;
  pool.reserve(26 + 100 + 26 + 200 + 26 * 26);
  for (char c = 'A'; c <= 'Z'; ++c) pool.emplace_back(1, c);
  for (int i = 0; i < 100; ++i) {
    char b[8];
    std::snprintf(b, sizeof(b), "%02d", i);
    pool.emplace_back(b);
  }
  for (char c = 'a'; c <= 'z'; ++c) pool.emplace_back(1, c);
  for (int i = 0; i < 200; ++i) {
    char b[16];
    std::snprintf(b, sizeof(b), "#%d", i);
    pool.emplace_back(b);
  }
  for (char a = 'A'; a <= 'Z'; ++a) {
    for (char b = 'A'; b <= 'Z'; ++b) {
      std::string s;
      s.push_back(a);
      s.push_back(b);
      pool.push_back(std::move(s));
    }
  }
  return pool;
}

bool d1_aliases(
    const D1TokenizerView& tok,
    const std::vector<std::string>& labels,
    std::vector<std::pair<std::string, int32_t>>& out,
    std::string& err) {
  out.clear();
  const auto codes = d1_option_codes(labels, 2);
  std::unordered_set<int32_t> used;
  auto try_take = [&](const std::string& raw) -> bool {
    auto enc = tok.encode(raw);
    if (enc.size() != 1 || used.count(enc[0]) > 0) return false;
    used.insert(enc[0]);
    out.emplace_back(raw, enc[0]);
    return true;
  };
  static const std::vector<std::string> kFallback = build_fallback_pool();
  for (const auto& code : codes) {
    if (try_take(code)) continue;
    bool ok = false;
    for (const auto& raw : kFallback) {
      if (try_take(raw)) {
        ok = true;
        break;
      }
    }
    if (!ok) {
      err = "no single-token alias left for " + std::to_string(codes.size()) + " options";
      return false;
    }
  }
  return true;
}

bool try_build_number_groups(
    const D1TokenizerView& tok,
    const D1Grid& grid,
    int scale,
    std::vector<std::vector<int32_t>>& out_groups) {
  out_groups.clear();
  out_groups.reserve(grid.size);
  for (size_t i = 0; i < grid.size; ++i) {
    double scaled = grid.value_at(i) * static_cast<double>(scale);
    long long n = std::llround(scaled);
    if (std::fabs(static_cast<double>(n) - scaled) > 1e-6) return false;
    std::string s = std::to_string(n);
    auto base = tok.encode(s);
    if (base.size() != 1) return false;
    auto group = single_token_ids(tok, {s, " " + s});
    if (group.empty()) return false;
    out_groups.push_back(std::move(group));
  }
  return true;
}

void finalize_slot_unique(D1SlotSpec& slot) {
  slot.unique_tokens.clear();
  slot.group_indices.clear();
  std::unordered_map<int32_t, size_t> pos;
  slot.group_indices.reserve(slot.candidate_groups.size());
  for (const auto& g : slot.candidate_groups) {
    std::vector<size_t> idxs;
    idxs.reserve(g.size());
    for (int32_t tid : g) {
      auto it = pos.find(tid);
      if (it == pos.end()) {
        size_t idx = slot.unique_tokens.size();
        pos[tid] = idx;
        slot.unique_tokens.push_back(tid);
        idxs.push_back(idx);
      } else {
        idxs.push_back(it->second);
      }
    }
    slot.group_indices.push_back(std::move(idxs));
  }
}

bool build_grid_fallback_block(
    const D1TokenizerView& tok,
    const D1Grid& grid,
    std::vector<std::string>& out_codes,
    std::vector<std::vector<int32_t>>& out_groups,
    std::string& out_kind,
    std::string& err) {
  out_codes.clear();
  out_groups.clear();
  if (grid.size <= 10) {
    out_kind = "score";
    for (size_t i = 0; i < grid.size; ++i) {
      std::string d = std::to_string(i);
      auto ids = single_token_ids(tok, {d});
      if (ids.empty()) {
        err = "tokenizer missing single-token digit " + d;
        return false;
      }
      out_codes.push_back(d);
      out_groups.push_back(std::move(ids));
    }
    return true;
  }
  out_kind = "choice";
  std::vector<std::string> labels;
  labels.reserve(grid.size);
  for (size_t i = 0; i < grid.size; ++i) labels.push_back(std::to_string(i));
  std::vector<std::pair<std::string, int32_t>> al;
  if (!d1_aliases(tok, labels, al, err)) return false;
  for (const auto& [code, tid] : al) {
    out_codes.push_back(code);
    std::vector<int32_t> g = {tid};
    for (int32_t ex : single_token_ids(tok, {" " + code})) {
      if (ex != tid) g.push_back(ex);
    }
    out_groups.push_back(std::move(g));
  }
  return true;
}

bool is_placeholder_opt(const std::string& label) {
  if (label.size() < 4 || label.rfind("opt", 0) != 0) return false;
  for (size_t i = 3; i < label.size(); ++i) {
    if (!std::isdigit(static_cast<unsigned char>(label[i]))) return false;
  }
  return true;
}

bool build_marked_suffix(
    const D1TokenizerView& tok,
    const std::string& body,
    const std::vector<std::string>& names,
    const std::string& after,
    std::string& out_text,
    std::vector<int>& out_offsets,
    std::string& err) {
  if (names.empty()) {
    err = "slot names must not be empty";
    return false;
  }
  std::string text = d1_plain(tok, body) + kD1ImEnd + "\n" + kD1ImStart + "assistant\n" + kD1Lead;
  std::vector<std::string> prefixes;
  prefixes.reserve(names.size());
  for (size_t i = 0; i < names.size(); ++i) {
    if (i > 0) text.push_back('\n');
    text += d1_plain(tok, names[i]) + ":";
    prefixes.push_back(text);
  }
  if (!after.empty()) {
    auto test_ids = tok.encode(text + after);
    if (!test_ids.empty()) {
      std::string last = rstrip_ws(tok.decode_one(test_ids.back()));
      if (!last.empty() && last.back() == ':') {
        text += after;
      }
    }
  }
  auto ids = tok.encode(text);
  if (ids.empty()) {
    err = "marked suffix tokenized to empty sequence";
    return false;
  }
  out_offsets.clear();
  out_offsets.reserve(prefixes.size());
  for (size_t i = 0; i < prefixes.size(); ++i) {
    auto p_ids = tok.encode(prefixes[i]);
    if (p_ids.empty()) {
      err = "slot prefix tokenized to empty sequence";
      return false;
    }
    int pos = static_cast<int>(p_ids.size()) - 1;
    // Handle case where colon merged with following newline in the full suffix.
    auto check_pos = [&](int idx) -> bool {
      if (idx < 0 || idx >= static_cast<int>(ids.size())) return false;
      std::string piece = rstrip_ws(tok.decode_one(ids[static_cast<size_t>(idx)]));
      return !piece.empty() && piece.back() == ':';
    };
    if (!check_pos(pos)) {
      if (check_pos(pos + 1)) pos = pos + 1;
      else if (check_pos(pos - 1)) pos = pos - 1;
      else {
        err = "slot marker '" + names[i] + "' did not align to a colon token";
        return false;
      }
    }
    out_offsets.push_back(pos - static_cast<int>(ids.size()) + 1);
  }
  out_text = std::move(text);
  return true;
}

int find_abstain_index(const D1QuestionSpec& q) {
  for (size_t i = 0; i < q.choice_options.size(); ++i) {
    std::string text = q.choice_options[i].second.empty()
                           ? q.choice_options[i].first
                           : q.choice_options[i].second;
    text = trim_ws(text);
    for (char& ch : text) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    for (size_t pos = text.find("\xE2\x80\x99"); pos != std::string::npos;
         pos = text.find("\xE2\x80\x99", pos + 1)) {
      text.replace(pos, 3, "'");
    }
    while (!text.empty() && (text.back() == '.' || text.back() == '!')) text.pop_back();
    if (text == "i don't know" || text == "i do not know" ||
        text == "i don't know the answer" || text == "i do not know the answer") {
      return static_cast<int>(i);
    }
  }
  return -1;
}

struct RectBox {
  double top = 0.0, bottom = 0.0, left = 0.0, right = 0.0;
};

std::pair<double, double> ordered_edges(double a, double b, const D1Grid& grid) {
  if (a < b) return {a, b};
  double half = grid.step() * 0.5;
  double mid = std::min(1.0 - half, std::max(half, (a + b) * 0.5));
  return {mid - half, mid + half};
}

RectBox make_rect(const double edges[4], const D1Grid& grid) {
  auto [t, bo] = ordered_edges(edges[0], edges[1], grid);
  auto [l, r] = ordered_edges(edges[2], edges[3], grid);
  return RectBox{t, bo, l, r};
}

double box_area(const RectBox& b) {
  return (b.bottom - b.top) * (b.right - b.left);
}

double box_iou(const RectBox& a, const RectBox& b) {
  double ov = std::max(0.0, std::min(a.bottom, b.bottom) - std::max(a.top, b.top)) *
              std::max(0.0, std::min(a.right, b.right) - std::max(a.left, b.left));
  double denom = box_area(a) + box_area(b) - ov;
  return (denom <= 0.0) ? 0.0 : (ov / denom);
}

D1Grid box_grid_for(size_t dist_len) {
  if (dist_len == 1000) return D1Grid{0.0, 0.999, 1000};
  return D1Grid{0.0, 1.0, 128};
}

double grid_median(const std::vector<double>& probs, const D1Grid& grid) {
  double total = 0.0;
  for (double p : probs) total += p;
  if (total <= 0.0) total = 1.0;
  double mass = 0.0;
  for (size_t i = 0; i < probs.size() && i < grid.size; ++i) {
    mass += probs[i] / total;
    if (mass >= 0.5) return grid.value_at(i);
  }
  return grid.high;
}

double radical_inverse(size_t i, size_t base) {
  double val = 0.0;
  double scale = 1.0;
  while (i > 0) {
    size_t digit = i % base;
    i /= base;
    scale /= static_cast<double>(base);
    val += static_cast<double>(digit) * scale;
  }
  return val;
}

const std::vector<std::array<double, 4>>& halton_samples() {
  static const std::vector<std::array<double, 4>> kSamples = []() {
    std::vector<std::array<double, 4>> out;
    out.reserve(kHaltonDraws);
    for (size_t i = 1; i <= kHaltonDraws; ++i) {
      out.push_back({
          radical_inverse(i, 2),
          radical_inverse(i, 3),
          radical_inverse(i, 5),
          radical_inverse(i, 7),
      });
    }
    return out;
  }();
  return kSamples;
}

double compute_box_confidence(const std::vector<std::vector<double>>& edge_probs, const RectBox& box) {
  if (edge_probs.size() != 4 || edge_probs[0].empty()) return 0.0;
  D1Grid grid = box_grid_for(edge_probs[0].size());
  std::vector<std::vector<double>> cdfs(4);
  for (size_t e = 0; e < 4; ++e) {
    double total = 0.0;
    for (double p : edge_probs[e]) total += p;
    if (total <= 0.0) total = 1.0;
    cdfs[e].resize(edge_probs[e].size());
    double acc = 0.0;
    for (size_t i = 0; i < edge_probs[e].size(); ++i) {
      acc += edge_probs[e][i] / total;
      cdfs[e][i] = acc;
    }
  }
  const auto& pts = halton_samples();
  size_t hits = 0;
  for (const auto& pt : pts) {
    double drawn[4];
    for (size_t e = 0; e < 4; ++e) {
      auto it = std::lower_bound(cdfs[e].begin(), cdfs[e].end(), pt[e]);
      size_t idx = static_cast<size_t>(it - cdfs[e].begin());
      if (idx >= grid.size) idx = grid.size - 1;
      drawn[e] = grid.value_at(idx);
    }
    if (box_iou(make_rect(drawn, grid), box) >= 0.5) ++hits;
  }
  return static_cast<double>(hits) / static_cast<double>(kHaltonDraws);
}

// Catmull-Rom cubic kernel matching PIL Image.BICUBIC (a = -0.5).
double bicubic_weight(double x) {
  x = std::fabs(x);
  if (x >= 2.0) return 0.0;
  const double a = -0.5;
  if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
  return (((a * x - 5.0 * a) * x) + 8.0 * a) * x - 4.0 * a;
}

struct ResizeCoeff {
  int start = 0;
  std::vector<float> weights;
};

std::vector<ResizeCoeff> build_bicubic_coeffs(int src_size, int dst_size) {
  std::vector<ResizeCoeff> coeffs(static_cast<size_t>(dst_size));
  const double ratio = static_cast<double>(src_size) / static_cast<double>(dst_size);
  const double scale = (ratio > 1.0) ? ratio : 1.0;
  const double support = 2.0 * scale;
  for (int i = 0; i < dst_size; ++i) {
    double center = (static_cast<double>(i) + 0.5) * ratio;
    int xmin = std::max(0, static_cast<int>(center - support + 0.5));
    int xmax = std::min(src_size, static_cast<int>(center + support + 0.5));
    if (xmax <= xmin) {
      xmin = std::max(0, std::min(src_size - 1, static_cast<int>(std::floor(center))));
      xmax = xmin + 1;
    }
    coeffs[static_cast<size_t>(i)].start = xmin;
    coeffs[static_cast<size_t>(i)].weights.resize(static_cast<size_t>(xmax - xmin));
    double wsum = 0.0;
    for (int x = xmin; x < xmax; ++x) {
      double w = bicubic_weight((static_cast<double>(x) - center + 0.5) / scale);
      coeffs[static_cast<size_t>(i)].weights[static_cast<size_t>(x - xmin)] = static_cast<float>(w);
      wsum += w;
    }
    if (wsum != 0.0) {
      float inv = static_cast<float>(1.0 / wsum);
      for (float& w : coeffs[static_cast<size_t>(i)].weights) w *= inv;
    }
  }
  return coeffs;
}

}  // namespace

uint16_t d1_fp16_from_f32(float v) {
  uint32_t f = 0;
  std::memcpy(&f, &v, sizeof(f));
  uint32_t sign = (f >> 16) & 0x8000u;
  int32_t exp = static_cast<int32_t>((f >> 23) & 0xffu) - 127 + 15;
  uint32_t mant = f & 0x007fffffu;
  if (exp <= 0) {
    if (exp < -10) return static_cast<uint16_t>(sign);
    mant |= 0x00800000u;
    uint32_t shift = static_cast<uint32_t>(14 - exp);
    uint32_t round_bit = 1u << (shift - 1);
    uint32_t hmant = (mant + round_bit) >> shift;
    return static_cast<uint16_t>(sign | hmant);
  }
  if (exp >= 31) {
    if ((f & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>(sign | 0x7e00u);  // NaN
    return static_cast<uint16_t>(sign | 0x7c00u);  // Inf
  }
  uint32_t h = sign | (static_cast<uint32_t>(exp) << 10) | ((mant + 0x00001000u) >> 13);
  return static_cast<uint16_t>(h);
}

float d1_f32_from_fp16(uint16_t h) {
  uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1fu;
  uint32_t mant = h & 0x03ffu;
  uint32_t f = 0;
  if (exp == 0) {
    if (mant == 0) {
      f = sign;
    } else {
      exp = 1;
      while ((mant & 0x0400u) == 0) {
        mant <<= 1;
        --exp;
      }
      mant &= 0x03ffu;
      f = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    f = sign | 0x7f800000u | (mant << 13);
  } else {
    f = sign | ((exp + 127 - 15) << 23) | (mant << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &f, sizeof(out));
  return out;
}

float D1Calibration::temperature_for(const std::string& kind, size_t card) const {
  auto it = temperatures.find(d1_cal_bucket(kind, card));
  if (it != temperatures.end() && std::isfinite(it->second) && it->second > 0.0f) {
    return it->second;
  }
  return (std::isfinite(default_temp) && default_temp > 0.0f) ? default_temp : 1.0f;
}

double D1Calibration::through(const std::string& table_name, double value) const {
  auto it = tables.find(table_name);
  if (it == tables.end()) return value;
  return interp_knots(it->second, value, false);
}

double D1Calibration::level(const std::string& table_name, double share) const {
  auto it = tables.find(table_name);
  if (it == tables.end()) return share;
  return interp_knots(it->second, share, true);
}

bool load_d1_calibration_json(const nlohmann::json& j, D1Calibration& out, std::string& err) {
  out = D1Calibration{};
  if (!j.is_object()) {
    err = "calibration JSON must be an object";
    return false;
  }
  if (j.contains("default") && j["default"].is_number()) {
    float t = j["default"].get<float>();
    if (std::isfinite(t) && t > 0.0f) out.default_temp = t;
  }
  if (j.contains("temperatures") && j["temperatures"].is_object()) {
    for (auto it = j["temperatures"].begin(); it != j["temperatures"].end(); ++it) {
      if (!it.value().is_number()) continue;
      float t = it.value().get<float>();
      if (std::isfinite(t) && t > 0.0f) out.temperatures[it.key()] = t;
    }
  }
  if (j.contains("tables") && j["tables"].is_object()) {
    for (auto it = j["tables"].begin(); it != j["tables"].end(); ++it) {
      if (!it.value().is_array()) continue;
      std::vector<std::pair<double, double>> knots;
      for (const auto& pt : it.value()) {
        if (pt.is_array() && pt.size() == 2 && pt[0].is_number() && pt[1].is_number()) {
          knots.emplace_back(pt[0].get<double>(), pt[1].get<double>());
        }
      }
      if (!knots.empty()) out.tables[it.key()] = std::move(knots);
    }
  }
  return true;
}

bool load_d1_calibration_file(const std::string& path, D1Calibration& out, std::string& err) {
  std::ifstream ifs(path);
  if (!ifs.is_open()) {
    err = "cannot open calibration file: " + path;
    return false;
  }
  try {
    nlohmann::json j;
    ifs >> j;
    return load_d1_calibration_json(j, out, err);
  } catch (const std::exception& e) {
    err = std::string("failed to parse calibration JSON: ") + e.what();
    return false;
  }
}

std::vector<double> D1Grid::values() const {
  std::vector<double> v;
  v.reserve(size);
  for (size_t i = 0; i < size; ++i) v.push_back(value_at(i));
  return v;
}

size_t D1QuestionSpec::cardinality() const {
  if (type == "noul") return 2;
  if (type == "score") return score_criteria.size();
  if (type == "number") return grid.size;
  return choice_options.size();
}

bool parse_d1_systemone_request(
    const nlohmann::ordered_json& body,
    ParsedD1Request& out,
    std::string& err) {
  out = ParsedD1Request{};
  if (!body.is_object()) {
    err = "request body must be a JSON object";
    return false;
  }
  if (!body.contains("questions") || !body["questions"].is_object() ||
      body["questions"].empty()) {
    err = "'questions' must be a non-empty JSON object";
    return false;
  }
  if (body["questions"].size() > 16) {
    err = "too many questions (max 16)";
    return false;
  }
  out.state = body.contains("state") ? body["state"] : nlohmann::ordered_json(nullptr);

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
    out.has_temperature_override = true;
    out.temperature_override = t;
  }
  if (body.contains("score_readout") && !body["score_readout"].is_null()) {
    if (!body["score_readout"].is_string()) {
      err = "'score_readout' must be one of: mean, median, argmax";
      return false;
    }
    const std::string sr = body["score_readout"].get<std::string>();
    if (sr != "mean" && sr != "median" && sr != "argmax") {
      err = "'score_readout' must be one of: mean, median, argmax";
      return false;
    }
    out.score_readout = sr;
  }
  if (body.contains("abstain_below") && !body["abstain_below"].is_null()) {
    if (!body["abstain_below"].is_number()) {
      err = "'abstain_below' must be a number in (0, 1]";
      return false;
    }
    float ab = body["abstain_below"].get<float>();
    if (!std::isfinite(ab) || !(ab > 0.0f && ab <= 1.0f)) {
      err = "'abstain_below' must be a finite number in (0, 1]";
      return false;
    }
    out.abstain_below = ab;
  }
  if (body.contains("set_size") && !body["set_size"].is_null()) {
    if (!body["set_size"].is_number_integer() || body["set_size"].get<int64_t>() < 1) {
      err = "'set_size' must be an integer >= 1";
      return false;
    }
    out.set_size = static_cast<int>(body["set_size"].get<int64_t>());
  }

  // Extract images from files, images, media, and state message image_url parts.
  for (const char* field : {"files", "images", "media"}) {
    if (!body.contains(field) || body[field].is_null()) continue;
    if (!body[field].is_array()) {
      err = std::string("'") + field + "' must be an array";
      return false;
    }
    for (const auto& item : body[field]) {
      if (!extract_d1_image_entry(item, out.image_data_urls, err)) return false;
    }
  }
  if (!extract_state_message_images(out.state, out.image_data_urls, err)) return false;

  for (auto it = body["questions"].begin(); it != body["questions"].end(); ++it) {
    const std::string key = it.key();
    const auto& q = it.value();
    if (!q.is_object() || !q.contains("type") || !q["type"].is_string()) {
      err = "question '" + key + "' missing string 'type'";
      return false;
    }
    D1QuestionSpec spec;
    spec.key = key;
    spec.type = q["type"].get<std::string>();
    if (spec.type == "predicate") spec.type = "noul";

    if (!q.contains("instructions") || !q["instructions"].is_string() ||
        trim_ws(q["instructions"].get<std::string>()).empty()) {
      err = "question '" + key + "' requires non-empty string 'instructions'";
      return false;
    }
    spec.instructions = q["instructions"].get<std::string>();

    const bool has_multiple = q.contains("multiple") && !q["multiple"].is_null();
    if (has_multiple) {
      if (!q["multiple"].is_boolean()) {
        err = "question '" + key + "' 'multiple' must be a boolean";
        return false;
      }
      if (q["multiple"].get<bool>() && spec.type != "choice") {
        err = "question '" + key + "': 'multiple' belongs to type 'choice'";
        return false;
      }
      spec.multiple = q["multiple"].get<bool>();
    }

    if (spec.type == "noul") {
      if (q.contains("criteria") && !q["criteria"].is_null()) {
        if (!q["criteria"].is_object()) {
          err = "noul question '" + key + "' criteria must be an object";
          return false;
        }
        spec.has_noul_criteria = true;
        for (auto ci = q["criteria"].begin(); ci != q["criteria"].end(); ++ci) {
          if (!ci.value().is_string()) {
            err = "noul question '" + key + "' criteria values must be strings";
            return false;
          }
          const std::string ck = ci.key();
          if (strcasecmp(ck.c_str(), "true") == 0 || strcasecmp(ck.c_str(), "yes") == 0 || ck == "1") {
            spec.noul_yes_desc = ci.value().get<std::string>();
          } else if (strcasecmp(ck.c_str(), "false") == 0 || strcasecmp(ck.c_str(), "no") == 0 || ck == "0") {
            spec.noul_no_desc = ci.value().get<std::string>();
          }
        }
      }
    } else if (spec.type == "choice") {
      const nlohmann::ordered_json* cptr = nullptr;
      for (const char* cname : {"criteria", "options", "choices"}) {
        if (q.contains(cname) && !q[cname].is_null()) {
          cptr = &q[cname];
          break;
        }
      }
      if (!cptr) {
        err = "choice question '" + key + "' requires 'criteria'";
        return false;
      }
      if (cptr->is_object()) {
        for (auto ci = cptr->begin(); ci != cptr->end(); ++ci) {
          std::string desc = ci.value().is_null() ? "" : (ci.value().is_string() ? ci.value().get<std::string>() : "");
          if (!ci.value().is_null() && !ci.value().is_string()) {
            err = "choice question '" + key + "' criteria values must be strings or null";
            return false;
          }
          spec.choice_options.emplace_back(ci.key(), std::move(desc));
        }
      } else if (cptr->is_array()) {
        for (const auto& item : *cptr) {
          if (item.is_string()) {
            std::string s = item.get<std::string>();
            spec.choice_options.emplace_back(s, s);
          } else if (item.is_object()) {
            std::string label;
            if (item.contains("value") && item["value"].is_string()) label = item["value"].get<std::string>();
            else if (item.contains("label") && item["label"].is_string()) label = item["label"].get<std::string>();
            else {
              err = "choice question '" + key + "' criteria object elements require string 'value' or 'label'";
              return false;
            }
            std::string desc = (item.contains("description") && item["description"].is_string())
                                   ? item["description"].get<std::string>()
                                   : label;
            spec.choice_options.emplace_back(std::move(label), std::move(desc));
          } else {
            err = "choice question '" + key + "' criteria array elements must be strings or objects";
            return false;
          }
        }
      } else {
        err = "choice question '" + key + "' criteria must be an object or array";
        return false;
      }
      if (spec.choice_options.empty()) {
        err = "choice question '" + key + "' must have at least 1 option";
        return false;
      }
      if (!spec.multiple && spec.choice_options.size() < 2) {
        err = "choice question '" + key + "' must have at least 2 options";
        return false;
      }
      if (spec.multiple && static_cast<int>(spec.choice_options.size()) > kD1MaxSlots) {
        err = "multiple choice question '" + key + "' exceeds RKNN3 S=512 max slots (32)";
        return false;
      }
    } else if (spec.type == "score") {
      const nlohmann::ordered_json* cptr = nullptr;
      for (const char* cname : {"criteria", "levels"}) {
        if (q.contains(cname) && !q[cname].is_null()) {
          cptr = &q[cname];
          break;
        }
      }
      if (!cptr) {
        err = "score question '" + key + "' requires 'criteria'";
        return false;
      }
      if (cptr->is_array()) {
        for (const auto& item : *cptr) {
          if (item.is_string()) spec.score_criteria.push_back(item.get<std::string>());
          else if (item.is_object() && item.contains("description") && item["description"].is_string())
            spec.score_criteria.push_back(item["description"].get<std::string>());
          else if (item.is_object() && item.contains("label") && item["label"].is_string())
            spec.score_criteria.push_back(item["label"].get<std::string>());
          else {
            err = "score question '" + key + "' criteria array elements must be strings or objects";
            return false;
          }
        }
      } else if (cptr->is_object()) {
        for (auto ci = cptr->begin(); ci != cptr->end(); ++ci) {
          if (!ci.value().is_string()) {
            err = "score question '" + key + "' criteria values must be strings";
            return false;
          }
          spec.score_criteria.push_back(ci.value().get<std::string>());
        }
      } else {
        err = "score question '" + key + "' criteria must be an array or object";
        return false;
      }
      if (spec.score_criteria.size() < 2 || spec.score_criteria.size() > 10) {
        err = "score question '" + key + "' criteria must have 2 to 10 levels";
        return false;
      }
    } else if (spec.type == "number") {
      if (!q.contains("range") || !q["range"].is_array() || q["range"].size() != 2 ||
          !q["range"][0].is_number() || !q["range"][1].is_number()) {
        err = "number question '" + key + "' requires 'range': [low, high]";
        return false;
      }
      spec.low = q["range"][0].get<double>();
      spec.high = q["range"][1].get<double>();
      if (!std::isfinite(spec.low) || !std::isfinite(spec.high) || !(spec.low < spec.high)) {
        err = "number question '" + key + "' range must satisfy low < high";
        return false;
      }
      if (q.contains("step") && !q["step"].is_null()) {
        if (!q["step"].is_number()) {
          err = "number question '" + key + "' 'step' must be a positive number";
          return false;
        }
        spec.has_step = true;
        spec.step = q["step"].get<double>();
        double ratio = (spec.high - spec.low) / spec.step;
        if (!std::isfinite(spec.step) || spec.step <= 0.0 ||
            std::fabs(ratio - std::round(ratio)) > 1e-6) {
          err = "number question '" + key + "' 'step' must be > 0 and divide range";
          return false;
        }
        size_t n = static_cast<size_t>(std::llround(ratio)) + 1;
        spec.grid = D1Grid{spec.low, spec.high, std::min<size_t>(128, std::max<size_t>(2, n))};
      } else {
        spec.grid = D1Grid{spec.low, spec.high, 128};
      }
      if (q.contains("unit") && q["unit"].is_string()) {
        spec.has_unit = true;
        spec.unit = q["unit"].get<std::string>();
      }
    } else if (spec.type == "box") {
      if (out.image_data_urls.size() != 1) {
        err = "box question '" + key + "' requires exactly one image";
        return false;
      }
    } else if (spec.type == "boxes") {
      if (out.image_data_urls.size() != 1) {
        err = "boxes question '" + key + "' requires exactly one image";
        return false;
      }
      if (q.contains("max") && !q["max"].is_null()) {
        if (!q["max"].is_number_integer()) {
          err = "boxes question '" + key + "' 'max' must be an integer";
          return false;
        }
        int64_t m = q["max"].get<int64_t>();
        if (m < 1 || m > 16) {
          err = "boxes question '" + key + "' 'max' must be in 1..16";
          return false;
        }
        if (m > kD1MaxBoxesForS512) {
          err = "boxes question '" + key + "': RKNN3 S=512 supports boxes max <= 6 (5 slots each, max 32 slots)";
          return false;
        }
        spec.boxes_max = static_cast<int>(m);
      } else {
        spec.boxes_max = kD1DefaultBoxesMax;
      }
    } else {
      err = "unsupported question type '" + spec.type + "' for '" + key +
            "' (supported: noul, choice, score, number, box, boxes)";
      return false;
    }

    out.questions.push_back(std::move(spec));
  }

  if (out.state.is_null() && out.image_data_urls.empty()) {
    err = "state must be provided when no images are attached";
    return false;
  }
  return true;
}

std::string d1_plain(const D1TokenizerView& tok, const std::string& text) {
  const auto& specials = tok.special_tokens();
  if (specials.empty() || text.empty()) return text;
  std::string cur = text;
  // Repeat so overlapping special tokens are also broken.
  for (int pass = 0; pass < 8; ++pass) {
    std::string out;
    out.reserve(cur.size());
    bool changed = false;
    size_t i = 0;
    while (i < cur.size()) {
      size_t match_len = 0;
      for (const auto& sp : specials) {
        if (sp.size() <= 1 || i + sp.size() > cur.size()) continue;
        if (cur.compare(i, sp.size(), sp) == 0) {
          match_len = sp.size();
          break;
        }
      }
      if (match_len > 0) {
        out.push_back(cur[i]);
        out += kD1Break;
        out.append(cur, i + 1, match_len - 1);
        i += match_len;
        changed = true;
      } else {
        out.push_back(cur[i]);
        ++i;
      }
    }
    cur = std::move(out);
    if (!changed) break;
  }
  return cur;
}

std::string d1_state_block(const nlohmann::ordered_json& state) {
  if (state.is_string()) {
    return state.get<std::string>() + "\n\n";
  }
  return state.dump(2) + "\n\n";
}

int d1_select_bucket(const std::vector<int>& sorted_buckets, int seq_len) {
  if (seq_len <= 0 || sorted_buckets.empty()) return -1;
  for (int b : sorted_buckets) {
    if (b >= seq_len) return b;
  }
  return -1;
}

std::string d1_prefix_text(
    const D1TokenizerView& tok,
    const nlohmann::ordered_json& state,
    size_t n_images,
    int image_tokens) {
  if (image_tokens <= 0) image_tokens = kD1ImageTokens;
  std::string media;
  if (n_images > 0) {
    media.reserve(n_images * (static_cast<size_t>(image_tokens) * 9u + 40u));
    for (size_t i = 0; i < n_images; ++i) {
      media += kD1VisionStart;
      for (int j = 0; j < image_tokens; ++j) media += kD1ImageTok;
      media += kD1VisionEnd;
    }
  }
  std::string body;
  if (!state.is_null()) {
    body = d1_plain(tok, d1_state_block(state)) + "\nQUESTION:\n";
  }
  return std::string(kD1Bos) + kD1ImStart + "user\n" + media + body;
}

std::vector<std::string> d1_option_codes(const std::vector<std::string>& labels, int scheme) {
  bool all_alpha_char = !labels.empty();
  for (const auto& raw : labels) {
    std::string s = trim_ws(raw);
    if (s.size() != 1 || !std::isalpha(static_cast<unsigned char>(s[0]))) {
      all_alpha_char = false;
      break;
    }
  }
  if (all_alpha_char) {
    std::vector<std::string> out;
    out.reserve(labels.size());
    for (const auto& raw : labels) out.push_back(trim_ws(raw));
    return out;
  }
  std::vector<std::string> out;
  out.reserve(labels.size());
  if (labels.size() <= 26) {
    for (size_t i = 0; i < labels.size(); ++i) out.emplace_back(1, static_cast<char>('A' + i));
    return out;
  }
  if (scheme == 2) {
    for (char c = 'A'; c <= 'Z' && out.size() < labels.size(); ++c) out.emplace_back(1, c);
    for (char a = 'A'; a <= 'Z' && out.size() < labels.size(); ++a) {
      for (char b = 'A'; b <= 'Z' && out.size() < labels.size(); ++b) {
        std::string s;
        s.push_back(a);
        s.push_back(b);
        out.push_back(std::move(s));
      }
    }
    return out;
  }
  for (size_t i = 0; i < labels.size(); ++i) {
    char b[32];
    std::snprintf(b, sizeof(b), "%02zu", i);
    out.emplace_back(b);
  }
  return out;
}

bool d1_build_question_block_and_suffix(
    const D1TokenizerView& tok,
    const D1QuestionSpec& q,
    std::string& out_suffix,
    std::vector<int>& out_offsets,
    std::vector<D1SlotSpec>& out_slots,
    std::string& err) {
  out_suffix.clear();
  out_offsets.clear();
  out_slots.clear();

  const auto make_noul_slot = [&](size_t sub_idx, bool tempered) -> bool {
    auto yes_ids = single_token_ids(tok, {"yes", "Yes", "YES"});
    auto no_ids = single_token_ids(tok, {"no", "No", "NO"});
    if (yes_ids.empty() || no_ids.empty()) {
      err = "tokenizer missing single-token yes/no";
      return false;
    }
    D1SlotSpec sl;
    sl.sub_index = sub_idx;
    sl.tempered = tempered;
    sl.cal_kind = "noul";
    sl.cal_card = 2;
    sl.candidate_groups = {std::move(yes_ids), std::move(no_ids)};
    finalize_slot_unique(sl);
    out_slots.push_back(std::move(sl));
    return true;
  };

  if (q.type == "noul") {
    std::string body = q.instructions;
    if (q.has_noul_criteria) {
      body += "\nYes: " + (q.noul_yes_desc.empty() ? "None" : q.noul_yes_desc);
      body += "\nNo: " + (q.noul_no_desc.empty() ? "None" : q.noul_no_desc);
    }
    body += "\n\nReply with yes or no only.";
    out_suffix = d1_plain(tok, body) + kD1ImEnd + "\n" + kD1ImStart + "assistant\n" + kD1Lead;
    out_offsets = {0};
    return make_noul_slot(0, true);
  }

  if (q.type == "choice") {
    std::vector<std::string> labels;
    labels.reserve(q.choice_options.size());
    for (const auto& [k, _] : q.choice_options) labels.push_back(k);

    if (q.multiple) {
      std::string lines;
      std::vector<std::string> names;
      names.reserve(q.choice_options.size());
      for (size_t i = 0; i < q.choice_options.size(); ++i) {
        if (i > 0) lines.push_back('\n');
        std::string jname = nlohmann::json(q.choice_options[i].first).dump();
        std::string desc = q.choice_options[i].second.empty()
                               ? q.choice_options[i].first
                               : q.choice_options[i].second;
        lines += jname + ": " + desc;
        names.push_back(std::move(jname));
      }
      std::string body = q.instructions + "\n\nOptions:\n" + lines +
                         "\n\nReply with yes or no for each option.";
      if (!build_marked_suffix(tok, body, names, "", out_suffix, out_offsets, err)) return false;
      for (size_t i = 0; i < q.choice_options.size(); ++i) {
        if (!make_noul_slot(i, false)) return false;
      }
      return true;
    }

    std::vector<std::pair<std::string, int32_t>> al;
    if (!d1_aliases(tok, labels, al, err)) return false;
    std::string lines;
    D1SlotSpec sl;
    sl.sub_index = 0;
    sl.tempered = true;
    sl.cal_kind = "choice";
    sl.cal_card = q.choice_options.size();
    for (size_t i = 0; i < q.choice_options.size(); ++i) {
      if (i > 0) lines.push_back('\n');
      std::string desc = q.choice_options[i].second;
      if (desc.empty()) {
        desc = q.choice_options[i].first;
        std::replace(desc.begin(), desc.end(), '_', ' ');
      }
      (void)is_placeholder_opt;
      lines += al[i].first + " " + desc;
      std::vector<int32_t> grp = {al[i].second};
      for (int32_t ex : single_token_ids(tok, {" " + al[i].first})) {
        if (ex != al[i].second) grp.push_back(ex);
      }
      sl.candidate_groups.push_back(std::move(grp));
    }
    finalize_slot_unique(sl);
    std::string body = q.instructions + "\n\nOptions:\n" + lines + "\n\nReply with the option code only.";
    out_suffix = d1_plain(tok, body) + kD1ImEnd + "\n" + kD1ImStart + "assistant\n" + kD1Lead;
    out_offsets = {0};
    out_slots.push_back(std::move(sl));
    return true;
  }

  if (q.type == "score") {
    std::string legend;
    D1SlotSpec sl;
    sl.sub_index = 0;
    sl.tempered = true;
    sl.cal_kind = "score";
    sl.cal_card = q.score_criteria.size();
    for (size_t i = 0; i < q.score_criteria.size(); ++i) {
      if (i > 0) legend.push_back('\n');
      std::string d = std::to_string(i);
      legend += d + " " + q.score_criteria[i];
      auto ids = single_token_ids(tok, {d});
      if (ids.empty()) {
        err = "tokenizer missing single-token digit " + d;
        return false;
      }
      sl.candidate_groups.push_back(std::move(ids));
    }
    finalize_slot_unique(sl);
    std::string body = q.instructions + "\n\n" + legend +
                       "\n\nReply with a single digit 0-" +
                       std::to_string(q.score_criteria.size() - 1) + " only.";
    out_suffix = d1_plain(tok, body) + kD1ImEnd + "\n" + kD1ImStart + "assistant\n" + kD1Lead;
    out_offsets = {0};
    out_slots.push_back(std::move(sl));
    return true;
  }

  if (q.type == "number") {
    std::vector<std::vector<int32_t>> num_groups;
    std::string unit_str = q.has_unit ? (" " + q.unit) : "";
    if (try_build_number_groups(tok, q.grid, 1, num_groups)) {
      std::string body = q.instructions + "\n\nEstimate from " + format_g(q.grid.low) +
                         " to " + format_g(q.grid.high) + unit_str + ", in steps of " +
                         format_g(q.grid.step()) + ". Reply with the number only.";
      out_suffix = d1_plain(tok, body) + kD1ImEnd + "\n" + kD1ImStart + "assistant\n" + kD1Lead;
      out_offsets = {0};
      D1SlotSpec sl;
      sl.sub_index = 0;
      sl.tempered = false;
      sl.cal_kind = "number";
      sl.cal_card = q.grid.size;
      sl.candidate_groups = std::move(num_groups);
      finalize_slot_unique(sl);
      out_slots.push_back(std::move(sl));
      return true;
    }
    std::vector<std::string> codes;
    std::string fb_kind;
    if (!build_grid_fallback_block(tok, q.grid, codes, num_groups, fb_kind, err)) return false;
    std::string body = q.instructions + "\n\nEstimate from " + format_g(q.grid.low) +
                       " to " + format_g(q.grid.high) + unit_str + " on " +
                       std::to_string(q.grid.size) + " equally spaced values, step " +
                       format_g(q.grid.step()) + ": " + codes.front() + " is " +
                       format_g(q.grid.low) + ", " + codes.back() + " is " +
                       format_g(q.grid.high) + ". Reply with the code only.";
    out_suffix = d1_plain(tok, body) + kD1ImEnd + "\n" + kD1ImStart + "assistant\n" + kD1Lead;
    out_offsets = {0};
    D1SlotSpec sl;
    sl.sub_index = 0;
    sl.tempered = false;
    sl.cal_kind = fb_kind;
    sl.cal_card = q.grid.size;
    sl.candidate_groups = std::move(num_groups);
    finalize_slot_unique(sl);
    out_slots.push_back(std::move(sl));
    return true;
  }

  if (q.type == "box" || q.type == "boxes") {
    D1Grid thousandths{0.0, 0.999, 1000};
    std::vector<std::vector<int32_t>> edge_groups;
    bool use_numbers = try_build_number_groups(tok, thousandths, 1000, edge_groups);
    std::string legend;
    if (use_numbers) {
      legend = "Each edge is a number from 0 to 999, in thousandths of the picture: "
               "top and bottom from its top edge, left and right from its left edge.";
    } else {
      D1Grid code_grid{0.0, 1.0, 128};
      std::vector<std::string> codes;
      std::string fb_kind;
      if (!build_grid_fallback_block(tok, code_grid, codes, edge_groups, fb_kind, err)) return false;
      legend = "Each edge is a code on a 128-value scale: " + codes.front() +
               " is 0 (top or left), " + codes.back() +
               " is 1 (bottom or right). Values are equally spaced.";
    }
    const bool multi = (q.type == "boxes");
    const int blocks = multi ? q.boxes_max : 1;
    std::string body;
    std::vector<std::string> names;
    std::string after;
    if (!multi) {
      std::string one = use_numbers ? "one number" : "one code";
      body = q.instructions + "\n\nPresence is yes or no. " + legend +
             " Reply with yes or no at present, then " + one + " at top, bottom, left and right.";
      names = {"present", "top", "bottom", "left", "right"};
    } else {
      body = q.instructions +
             "\n\nEvery one of them, 16 at most, in reading order (left edge, then top). "
             "Present k is yes when there are at least k. " + legend +
             " Reply with yes or no at each present, then its top, bottom, left and right.";
      for (int k = 1; k <= blocks; ++k) {
        std::string ks = std::to_string(k);
        names.push_back("present " + ks);
        names.push_back("top " + ks);
        names.push_back("bottom " + ks);
        names.push_back("left " + ks);
        names.push_back("right " + ks);
      }
      if (blocks < 16) after = "\n";
    }
    if (!build_marked_suffix(tok, body, names, after, out_suffix, out_offsets, err)) return false;

    D1SlotSpec edge_proto;
    edge_proto.tempered = false;
    edge_proto.cal_kind = "edge";
    edge_proto.cal_card = edge_groups.size();
    edge_proto.candidate_groups = std::move(edge_groups);
    finalize_slot_unique(edge_proto);

    for (int k = 0; k < blocks; ++k) {
      if (!make_noul_slot(static_cast<size_t>(k * 5), false)) return false;
      for (int e = 0; e < 4; ++e) {
        D1SlotSpec es = edge_proto;
        es.sub_index = static_cast<size_t>(k * 5 + 1 + e);
        out_slots.push_back(std::move(es));
      }
    }
    return true;
  }

  err = "unsupported d1 question type: " + q.type;
  return false;
}

bool pack_d1_passes(
    const D1TokenizerView& tok,
    const ParsedD1Request& req,
    std::vector<D1Pass>& out_passes,
    std::string& err,
    int max_bucket_len,
    int image_tokens) {
  out_passes.clear();
  if (req.questions.empty()) {
    err = "questions must not be empty";
    return false;
  }
  if (max_bucket_len <= 0) max_bucket_len = kD1BucketLen;
  if (image_tokens <= 0) image_tokens = kD1ImageTokens;
  const std::string prefix = d1_prefix_text(tok, req.state, req.image_data_urls.size(), image_tokens);
  const std::string header = req.state.is_null() ? "" : "QUESTION:\n";

  struct BuiltQ {
    std::string suffix;
    std::vector<int> offsets;
    std::vector<D1SlotSpec> slots;
    std::vector<int32_t> suffix_ids;
    std::vector<int32_t> header_suffix_ids;
  };
  std::vector<BuiltQ> built(req.questions.size());
  for (size_t i = 0; i < req.questions.size(); ++i) {
    if (!d1_build_question_block_and_suffix(
            tok, req.questions[i], built[i].suffix, built[i].offsets, built[i].slots, err)) {
      return false;
    }
    for (auto& sl : built[i].slots) sl.question_index = i;
    built[i].suffix_ids = tok.encode(built[i].suffix);
    built[i].header_suffix_ids = header.empty() ? built[i].suffix_ids : tok.encode(header + built[i].suffix);
  }

  size_t q_idx = 0;
  const int max_per_pass = std::max(1, req.set_size);
  while (q_idx < built.size()) {
    D1Pass pass;
    const auto& first = built[q_idx];
    auto first_ids = tok.encode(prefix + first.suffix);
    if (first_ids.size() <= first.suffix_ids.size()) {
      err = "invalid prefix/suffix tokenization for question '" + req.questions[q_idx].key + "'";
      return false;
    }
    if (static_cast<int>(first_ids.size()) > max_bucket_len) {
      err = "question '" + req.questions[q_idx].key + "' + state (" +
            std::to_string(first_ids.size()) + " tokens) exceeds RKNN3 S=" +
            std::to_string(max_bucket_len) + " limit";
      return false;
    }
    if (static_cast<int>(first.slots.size()) > kD1MaxSlots) {
      err = "question '" + req.questions[q_idx].key + "' requires " +
            std::to_string(first.slots.size()) + " slots (max 32)";
      return false;
    }
    pass.state_len = static_cast<int>(first_ids.size() - first.suffix_ids.size());
    pass.token_ids = std::move(first_ids);
    pass.question_ids.assign(pass.token_ids.size(), 1);
    for (int s = 0; s < pass.state_len; ++s) pass.question_ids[static_cast<size_t>(s)] = -1;
    int end_idx = static_cast<int>(pass.token_ids.size()) - 1;
    for (size_t si = 0; si < first.slots.size(); ++si) {
      pass.slot_positions.push_back(end_idx + first.offsets[si]);
      pass.slots.push_back(first.slots[si]);
    }
    pass.total_questions = 1;
    ++q_idx;

    // Pack subsequent questions as long as they fit in max_bucket_len, MAX_SLOTS=32, and set_size.
    while (q_idx < built.size() && static_cast<int>(pass.total_questions) < max_per_pass) {
      const auto& next = built[q_idx];
      if (static_cast<int>(pass.token_ids.size() + next.header_suffix_ids.size()) > max_bucket_len) break;
      if (static_cast<int>(pass.slots.size() + next.slots.size()) > kD1MaxSlots) break;
      int32_t qnum = static_cast<int32_t>(pass.total_questions + 1);
      pass.token_ids.insert(pass.token_ids.end(),
                            next.header_suffix_ids.begin(),
                            next.header_suffix_ids.end());
      pass.question_ids.insert(pass.question_ids.end(),
                               next.header_suffix_ids.size(),
                               qnum);
      int next_end = static_cast<int>(pass.token_ids.size()) - 1;
      for (size_t si = 0; si < next.slots.size(); ++si) {
        pass.slot_positions.push_back(next_end + next.offsets[si]);
        pass.slots.push_back(next.slots[si]);
      }
      pass.total_questions++;
      ++q_idx;
    }
    out_passes.push_back(std::move(pass));
  }
  return true;
}

void fp16_row_to_f32(const uint16_t* src, float* dst, size_t dim) {
  size_t d = 0;
#if defined(__aarch64__)
  for (; d + 8 <= dim; d += 8) {
    uint16x8_t h = vld1q_u16(src + d);
    float32x4_t lo = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(h)));
    float32x4_t hi = vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(h)));
    vst1q_f32(dst + d, lo);
    vst1q_f32(dst + d + 4, hi);
  }
#endif
  for (; d < dim; ++d) dst[d] = d1_f32_from_fp16(src[d]);
}

double dot_f32_fp16(const float* h, const uint16_t* row, size_t dim) {
  size_t d = 0;
#if defined(__aarch64__)
  float32x4_t acc0 = vdupq_n_f32(0.0f);
  float32x4_t acc1 = vdupq_n_f32(0.0f);
  for (; d + 8 <= dim; d += 8) {
    uint16x8_t hv = vld1q_u16(row + d);
    float32x4_t r0 = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(hv)));
    float32x4_t r1 = vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(hv)));
    acc0 = vfmaq_f32(acc0, vld1q_f32(h + d), r0);
    acc1 = vfmaq_f32(acc1, vld1q_f32(h + d + 4), r1);
  }
  double acc = static_cast<double>(vaddvq_f32(vaddq_f32(acc0, acc1)));
#else
  double acc = 0.0;
#endif
  for (; d < dim; ++d) {
    acc += static_cast<double>(h[d]) * static_cast<double>(d1_f32_from_fp16(row[d]));
  }
  return acc;
}

double dot_f32_f32(const float* a, const float* b, size_t dim) {
  size_t d = 0;
#if defined(__aarch64__)
  float32x4_t acc0 = vdupq_n_f32(0.0f);
  float32x4_t acc1 = vdupq_n_f32(0.0f);
  for (; d + 8 <= dim; d += 8) {
    acc0 = vfmaq_f32(acc0, vld1q_f32(a + d), vld1q_f32(b + d));
    acc1 = vfmaq_f32(acc1, vld1q_f32(a + d + 4), vld1q_f32(b + d + 4));
  }
  double acc = static_cast<double>(vaddvq_f32(vaddq_f32(acc0, acc1)));
#else
  double acc = 0.0;
#endif
  for (; d < dim; ++d) {
    acc += static_cast<double>(a[d]) * static_cast<double>(b[d]);
  }
  return acc;
}

bool finalize_slot_softmax(
    const std::vector<double>& dot_vals,
    const D1SlotSpec& slot,
    float temperature,
    std::vector<double>& out_probs,
    std::string& err) {
  const double temp = slot.tempered ? static_cast<double>(temperature) : 1.0;
  std::vector<double> scores(slot.group_indices.size(), -std::numeric_limits<double>::infinity());
  double max_score = -std::numeric_limits<double>::infinity();
  for (size_t g = 0; g < slot.group_indices.size(); ++g) {
    double best = -std::numeric_limits<double>::infinity();
    for (size_t idx : slot.group_indices[g]) {
      if (dot_vals[idx] > best) best = dot_vals[idx];
    }
    best /= temp;
    scores[g] = best;
    if (best > max_score) max_score = best;
  }
  out_probs.resize(scores.size());
  double sum = 0.0;
  for (size_t g = 0; g < scores.size(); ++g) {
    double e = std::exp(scores[g] - max_score);
    out_probs[g] = e;
    sum += e;
  }
  if (!(sum > 0.0) || !std::isfinite(sum)) {
    err = "non-finite softmax sum in d1 readout";
    return false;
  }
  for (double& p : out_probs) p /= sum;
  return true;
}

void build_d1_masks(
    const D1Pass& pass,
    uint16_t* full_mask_fp16,
    uint16_t* sliding_mask_fp16,
    int bucket_len,
    bool transposed) {
  if (bucket_len <= 0) bucket_len = kD1BucketLen;
  const uint16_t zero_h = d1_fp16_from_f32(0.0f);
  const uint16_t neg_h = d1_fp16_from_f32(kD1MaskNeg);
  const int n = std::min(static_cast<int>(pass.token_ids.size()), bucket_len);
  const int slen = std::min(pass.state_len, n);
  std::vector<uint16_t> neg_row(static_cast<size_t>(bucket_len), neg_h);
  std::vector<uint16_t> zero_row(static_cast<size_t>(bucket_len), zero_h);
  const size_t row_bytes = static_cast<size_t>(bucket_len) * sizeof(uint16_t);

  if (transposed) {
    // [1, S, 1, S] layout: row = ki (key index), col = qi (query index).
    for (int ki = 0; ki < bucket_len; ++ki) {
      uint16_t* frow = full_mask_fp16 + static_cast<size_t>(ki) * static_cast<size_t>(bucket_len);
      uint16_t* srow = sliding_mask_fp16 + static_cast<size_t>(ki) * static_cast<size_t>(bucket_len);
      if (ki >= n) {
        std::memcpy(frow, neg_row.data(), row_bytes);
        frow[ki] = zero_h;
        std::memcpy(srow, frow, row_bytes);
        continue;
      }
      // Sliding mask transposed: qi in [ki, min(n - 1, ki + kD1SlidingWindow - 1)].
      std::memcpy(srow, neg_row.data(), row_bytes);
      const int q_end = std::min(n - 1, ki + kD1SlidingWindow - 1);
      std::memcpy(srow + ki, zero_row.data(),
                  static_cast<size_t>(q_end - ki + 1) * sizeof(uint16_t));

      // Full mask transposed (symmetric on [0, n) x [0, n)).
      if (ki < slen) {
        if (n > 0) std::memcpy(frow, zero_row.data(), static_cast<size_t>(n) * sizeof(uint16_t));
      } else {
        if (slen > 0) std::memcpy(frow, zero_row.data(), static_cast<size_t>(slen) * sizeof(uint16_t));
        const int32_t qid_k = pass.question_ids[static_cast<size_t>(ki)];
        for (int qi = slen; qi < n; ++qi) {
          frow[qi] = (qid_k == pass.question_ids[static_cast<size_t>(qi)]) ? zero_h : neg_h;
        }
      }
      if (n < bucket_len) {
        std::memcpy(frow + n, neg_row.data(), static_cast<size_t>(bucket_len - n) * sizeof(uint16_t));
      }
    }
    return;
  }

  // [1, 1, S, S] layout: row = qi (query index), col = ki (key index).
  for (int qi = 0; qi < bucket_len; ++qi) {
    uint16_t* frow = full_mask_fp16 + static_cast<size_t>(qi) * static_cast<size_t>(bucket_len);
    uint16_t* srow = sliding_mask_fp16 + static_cast<size_t>(qi) * static_cast<size_t>(bucket_len);
    if (qi >= n) {
      std::memcpy(frow, neg_row.data(), row_bytes);
      frow[qi] = zero_h;
      std::memcpy(srow, frow, row_bytes);
      continue;
    }
    // Sliding mask: ki in [max(0, qi - kD1SlidingWindow + 1), qi]
    std::memcpy(srow, neg_row.data(), row_bytes);
    const int sld_start = std::max(0, qi - kD1SlidingWindow + 1);
    std::memcpy(srow + sld_start, zero_row.data(),
                static_cast<size_t>(qi - sld_start + 1) * sizeof(uint16_t));

    // Full mask: state sees all [0, n); question sees [0, slen) + same question_id in [slen, n).
    if (qi < slen) {
      if (n > 0) std::memcpy(frow, zero_row.data(), static_cast<size_t>(n) * sizeof(uint16_t));
    } else {
      if (slen > 0) std::memcpy(frow, zero_row.data(), static_cast<size_t>(slen) * sizeof(uint16_t));
      const int32_t qid_q = pass.question_ids[static_cast<size_t>(qi)];
      for (int ki = slen; ki < n; ++ki) {
        frow[ki] = (qid_q == pass.question_ids[static_cast<size_t>(ki)]) ? zero_h : neg_h;
      }
    }
    if (n < bucket_len) {
      std::memcpy(frow + n, neg_row.data(), static_cast<size_t>(bucket_len - n) * sizeof(uint16_t));
    }
  }
}

bool compute_d1_slot_probs(
    const float* slot_hidden_f32,
    const uint16_t* embed_fp16_table,
    size_t vocab_size,
    size_t hidden_dim,
    const D1SlotSpec& slot,
    float temperature,
    std::vector<double>& out_probs,
    std::string& err) {
  out_probs.clear();
  if (!slot_hidden_f32 || !embed_fp16_table || hidden_dim == 0 ||
      slot.group_indices.empty() || !std::isfinite(temperature) || temperature <= 0.0f) {
    err = "invalid inputs to compute_d1_slot_probs";
    return false;
  }
  const size_t n_uniq = slot.unique_tokens.size();
  std::vector<double> dot_vals(n_uniq, 0.0);
  for (size_t u = 0; u < n_uniq; ++u) {
    int32_t tid = slot.unique_tokens[u];
    if (tid < 0 || static_cast<size_t>(tid) >= vocab_size) {
      err = "candidate token id out of embedding range: " + std::to_string(tid);
      return false;
    }
    const uint16_t* row = embed_fp16_table + static_cast<size_t>(tid) * hidden_dim;
    double acc = dot_f32_fp16(slot_hidden_f32, row, hidden_dim);
    if (!std::isfinite(acc)) {
      err = "non-finite logit in d1 readout";
      return false;
    }
    dot_vals[u] = acc;
  }
  return finalize_slot_softmax(dot_vals, slot, temperature, out_probs, err);
}

bool d1_gather_slot_hidden_fp16(
    const uint16_t* full_hidden_fp16,
    int seq_len,
    size_t row_stride,
    size_t hidden_dim,
    const std::vector<int32_t>& slot_positions,
    std::vector<uint16_t>& out_slot_hidden_fp16,
    std::string& err) {
  out_slot_hidden_fp16.clear();
  if (!full_hidden_fp16 || seq_len <= 0 || hidden_dim == 0 || row_stride < hidden_dim) {
    err = "invalid inputs to d1_gather_slot_hidden_fp16";
    return false;
  }
  const size_t n_slots = slot_positions.size();
  out_slot_hidden_fp16.resize(n_slots * hidden_dim);
  const size_t copy_bytes = hidden_dim * sizeof(uint16_t);
  for (size_t i = 0; i < n_slots; ++i) {
    const int32_t pos = slot_positions[i];
    if (pos < 0 || pos >= seq_len) {
      out_slot_hidden_fp16.clear();
      err = "slot position out of bounds for cpu gather: " + std::to_string(pos) +
            " (seq_len=" + std::to_string(seq_len) + ")";
      return false;
    }
    const uint16_t* src = full_hidden_fp16 + static_cast<size_t>(pos) * row_stride;
    uint16_t* dst = out_slot_hidden_fp16.data() + i * hidden_dim;
    std::memcpy(dst, src, copy_bytes);
  }
  return true;
}

bool compute_d1_batch_slot_probs(
    const uint16_t* slot_hidden_fp16,
    const uint16_t* embed_fp16_table,
    size_t vocab_size,
    size_t hidden_dim,
    const std::vector<D1SlotSpec>& slots,
    const std::vector<float>& temperatures,
    std::vector<std::vector<double>>& out_slot_probs,
    std::string& err) {
  out_slot_probs.clear();
  if (slots.empty()) return true;
  if (!slot_hidden_fp16 || !embed_fp16_table || hidden_dim == 0 ||
      temperatures.size() != slots.size()) {
    err = "invalid inputs to compute_d1_batch_slot_probs";
    return false;
  }
  const size_t n_slots = slots.size();
  out_slot_probs.resize(n_slots);

  // Convert all slot hidden states from FP16 -> FP32 once.
  std::vector<float> h_all(n_slots * hidden_dim);
  for (size_t si = 0; si < n_slots; ++si) {
    fp16_row_to_f32(slot_hidden_fp16 + si * hidden_dim, h_all.data() + si * hidden_dim, hidden_dim);
  }

  // Group slots sharing the exact same unique_tokens list.
  std::vector<std::vector<size_t>> groups;
  for (size_t si = 0; si < n_slots; ++si) {
    const auto& u = slots[si].unique_tokens;
    bool placed = false;
    for (auto& g : groups) {
      const auto& ref_u = slots[g[0]].unique_tokens;
      if (ref_u.size() == u.size() && std::equal(ref_u.begin(), ref_u.end(), u.begin())) {
        g.push_back(si);
        placed = true;
        break;
      }
    }
    if (!placed) groups.push_back({si});
  }

  for (const auto& grp : groups) {
    const auto& ref_slot = slots[grp[0]];
    const size_t n_uniq = ref_slot.unique_tokens.size();
    if (grp.size() == 1 && n_uniq < 256) {
      const size_t si = grp[0];
      if (!compute_d1_slot_probs(h_all.data() + si * hidden_dim, embed_fp16_table,
                                 vocab_size, hidden_dim, ref_slot, temperatures[si],
                                 out_slot_probs[si], err)) {
        return false;
      }
      continue;
    }

    for (size_t si : grp) {
      if (slots[si].group_indices.empty() || !std::isfinite(temperatures[si]) || temperatures[si] <= 0.0f) {
        err = "invalid slot/temperature in compute_d1_batch_slot_probs";
        return false;
      }
    }

    const size_t gsz = grp.size();
    std::vector<std::vector<double>> dots(gsz, std::vector<double>(n_uniq, 0.0));
    std::string err0, err1;

    auto worker = [&](size_t u0, size_t u1, std::string& werr) {
      std::vector<float> row_f32(hidden_dim);
      for (size_t u = u0; u < u1; ++u) {
        int32_t tid = ref_slot.unique_tokens[u];
        if (tid < 0 || static_cast<size_t>(tid) >= vocab_size) {
          werr = "candidate token id out of embedding range: " + std::to_string(tid);
          return;
        }
        fp16_row_to_f32(embed_fp16_table + static_cast<size_t>(tid) * hidden_dim,
                        row_f32.data(), hidden_dim);
        for (size_t gi = 0; gi < gsz; ++gi) {
          const float* h_ptr = h_all.data() + grp[gi] * hidden_dim;
          double acc = dot_f32_f32(h_ptr, row_f32.data(), hidden_dim);
          if (!std::isfinite(acc)) {
            werr = "non-finite logit in d1 readout";
            return;
          }
          dots[gi][u] = acc;
        }
      }
    };

    if (n_uniq >= 256) {
      const size_t mid = n_uniq / 2;
      std::thread t2(worker, mid, n_uniq, std::ref(err1));
      worker(0, mid, err0);
      t2.join();
      if (!err0.empty()) { err = std::move(err0); return false; }
      if (!err1.empty()) { err = std::move(err1); return false; }
    } else {
      worker(0, n_uniq, err0);
      if (!err0.empty()) { err = std::move(err0); return false; }
    }

    for (size_t gi = 0; gi < gsz; ++gi) {
      const size_t si = grp[gi];
      if (!finalize_slot_softmax(dots[gi], slots[si], temperatures[si], out_slot_probs[si], err)) {
        return false;
      }
    }
  }
  return true;
}

bool build_d1_answer(
    const D1QuestionSpec& q,
    const std::vector<std::vector<double>>& per_slot_probs,
    const D1Calibration& cal,
    const std::string& score_readout,
    float abstain_below,
    nlohmann::ordered_json& out_answer,
    std::string& err) {
  out_answer = nlohmann::ordered_json::object();
  if (per_slot_probs.empty()) {
    err = "empty slot probabilities for question '" + q.key + "'";
    return false;
  }

  if (q.type == "noul") {
    out_answer["type"] = "noul";
    out_answer["noul"] = round4(per_slot_probs[0][0]);
    return true;
  }

  if (q.type == "choice" && q.multiple) {
    if (per_slot_probs.size() != q.choice_options.size()) {
      err = "slot count mismatch for multiple choice '" + q.key + "'";
      return false;
    }
    nlohmann::ordered_json choices = nlohmann::ordered_json::array();
    nlohmann::ordered_json probs = nlohmann::ordered_json::object();
    for (size_t i = 0; i < q.choice_options.size(); ++i) {
      double p = cal.through("multiple", per_slot_probs[i][0]);
      probs[q.choice_options[i].first] = round4(p);
      if (p >= 0.5) choices.push_back(q.choice_options[i].first);
    }
    out_answer["type"] = "choice";
    out_answer["choices"] = std::move(choices);
    out_answer["probabilities"] = std::move(probs);
    return true;
  }

  if (q.type == "choice") {
    const auto& p = per_slot_probs[0];
    if (p.size() != q.choice_options.size()) {
      err = "option count mismatch for choice '" + q.key + "'";
      return false;
    }
    size_t best = 0;
    nlohmann::ordered_json prob_map = nlohmann::ordered_json::object();
    for (size_t i = 0; i < p.size(); ++i) {
      prob_map[q.choice_options[i].first] = round4(p[i]);
      if (p[i] > p[best]) best = i;
    }
    if (abstain_below > 0.0f) {
      int idk = find_abstain_index(q);
      if (idk >= 0) {
        double total_other = 0.0;
        double max_other = 0.0;
        for (size_t i = 0; i < p.size(); ++i) {
          if (static_cast<int>(i) == idk) continue;
          total_other += p[i];
          if (p[i] > max_other) max_other = p[i];
        }
        if (total_other <= 0.0 || max_other < static_cast<double>(abstain_below) * total_other) {
          best = static_cast<size_t>(idk);
        }
      }
    }
    out_answer["type"] = "choice";
    out_answer["choice"] = q.choice_options[best].first;
    out_answer["confidence"] = round4(p[best]);
    out_answer["probabilities"] = std::move(prob_map);
    return true;
  }

  if (q.type == "score") {
    const auto& p = per_slot_probs[0];
    if (p.size() != q.score_criteria.size()) {
      err = "level count mismatch for score '" + q.key + "'";
      return false;
    }
    size_t best = 0;
    double mean_val = 0.0;
    double mass = 0.0;
    size_t med_idx = p.size() - 1;
    bool med_done = false;
    nlohmann::ordered_json prob_map = nlohmann::ordered_json::object();
    nlohmann::ordered_json legend = nlohmann::ordered_json::object();
    for (size_t i = 0; i < p.size(); ++i) {
      if (p[i] > p[best]) best = i;
      mean_val += static_cast<double>(i) * p[i];
      if (!med_done) {
        mass += p[i];
        if (mass >= 0.5) {
          med_idx = i;
          med_done = true;
        }
      }
      std::string ks = std::to_string(i);
      prob_map[ks] = round4(p[i]);
      legend[ks] = q.score_criteria[i];
    }
    double score_val = (score_readout == "mean")
                           ? mean_val
                           : static_cast<double>(score_readout == "argmax" ? best : med_idx);
    out_answer["type"] = "score";
    out_answer["score"] = round4(score_val);
    out_answer["confidence"] = round4(p[best]);
    out_answer["probabilities"] = std::move(prob_map);
    out_answer["legend"] = std::move(legend);
    return true;
  }

  if (q.type == "number") {
    const auto& p = per_slot_probs[0];
    if (p.size() != q.grid.size) {
      err = "bin count mismatch for number '" + q.key + "'";
      return false;
    }
    double total = 0.0;
    for (double x : p) total += x;
    if (total <= 0.0) total = 1.0;
    const double q10 = cal.level("estimate", 0.1);
    const double q50 = cal.level("estimate", 0.5);
    const double q90 = cal.level("estimate", 0.9);
    double v10 = q.grid.high, v50 = q.grid.high, v90 = q.grid.high;
    bool s10 = false, s50 = false, s90 = false;
    double mass = 0.0;
    for (size_t i = 0; i < p.size(); ++i) {
      mass += p[i] / total;
      double val = q.grid.value_at(i);
      if (!s10 && mass >= q10) { v10 = val; s10 = true; }
      if (!s50 && mass >= q50) { v50 = val; s50 = true; }
      if (!s90 && mass >= q90) { v90 = val; s90 = true; }
    }
    out_answer["type"] = "number";
    out_answer["number"] = round4(v50);
    out_answer["interval"] = nlohmann::ordered_json::array({round4(v10), round4(v90)});
    out_answer["unit"] = q.has_unit ? nlohmann::ordered_json(q.unit) : nlohmann::ordered_json(nullptr);
    return true;
  }

  if (q.type == "box") {
    if (per_slot_probs.size() != 5) {
      err = "box question '" + q.key + "' requires 5 slots";
      return false;
    }
    double found = cal.through("found:box", per_slot_probs[0][0]);
    if (found < 0.5) {
      out_answer["type"] = "box";
      out_answer["box"] = nullptr;
      out_answer["found"] = round4(found);
      out_answer["confidence"] = 0.0;
      return true;
    }
    std::vector<std::vector<double>> edges(per_slot_probs.begin() + 1, per_slot_probs.end());
    D1Grid grid = box_grid_for(edges[0].size());
    double med[4] = {
        grid_median(edges[0], grid),
        grid_median(edges[1], grid),
        grid_median(edges[2], grid),
        grid_median(edges[3], grid),
    };
    RectBox rect = make_rect(med, grid);
    double conf = cal.through("box", compute_box_confidence(edges, rect));
    out_answer["type"] = "box";
    out_answer["box"] = {
        {"top", round3(rect.top)},
        {"bottom", round3(rect.bottom)},
        {"left", round3(rect.left)},
        {"right", round3(rect.right)},
    };
    out_answer["found"] = round4(found);
    out_answer["confidence"] = round4(conf);
    return true;
  }

  if (q.type == "boxes") {
    const size_t expected = static_cast<size_t>(q.boxes_max) * 5;
    if (per_slot_probs.size() != expected) {
      err = "boxes question '" + q.key + "' slot count mismatch";
      return false;
    }
    std::vector<double> presence;
    presence.reserve(static_cast<size_t>(q.boxes_max));
    double below = 1.0;
    for (int k = 0; k < q.boxes_max; ++k) {
      below = std::min(below, cal.through("found:boxes", per_slot_probs[static_cast<size_t>(k * 5)][0]));
      presence.push_back(below);
    }
    struct Det {
      RectBox rect;
      double found;
      double conf;
    };
    std::vector<Det> dets;
    for (int k = 0; k < q.boxes_max; ++k) {
      if (presence[static_cast<size_t>(k)] < 0.5) break;
      std::vector<std::vector<double>> edges(
          per_slot_probs.begin() + static_cast<ptrdiff_t>(k * 5 + 1),
          per_slot_probs.begin() + static_cast<ptrdiff_t>(k * 5 + 5));
      D1Grid grid = box_grid_for(edges[0].size());
      double med[4] = {
          grid_median(edges[0], grid),
          grid_median(edges[1], grid),
          grid_median(edges[2], grid),
          grid_median(edges[3], grid),
      };
      RectBox rect = make_rect(med, grid);
      double conf = cal.through("boxes", compute_box_confidence(edges, rect));
      dets.push_back({rect, presence[static_cast<size_t>(k)], conf});
    }
    std::sort(dets.begin(), dets.end(), [](const Det& a, const Det& b) {
      if (a.rect.left != b.rect.left) return a.rect.left < b.rect.left;
      return a.rect.top < b.rect.top;
    });
    nlohmann::ordered_json arr = nlohmann::ordered_json::array();
    for (const auto& d : dets) {
      arr.push_back({
          {"box",
           {{"top", round3(d.rect.top)},
            {"bottom", round3(d.rect.bottom)},
            {"left", round3(d.rect.left)},
            {"right", round3(d.rect.right)}}},
          {"found", round4(d.found)},
          {"confidence", round4(d.conf)},
      });
    }
    nlohmann::ordered_json pres_arr = nlohmann::ordered_json::array();
    for (double x : presence) pres_arr.push_back(round4(x));
    out_answer["type"] = "boxes";
    out_answer["boxes"] = std::move(arr);
    out_answer["count"] = dets.size();
    out_answer["at_least"] = (!dets.empty() && dets.size() == presence.size());
    out_answer["presence"] = std::move(pres_arr);
    return true;
  }

  err = "unsupported d1 answer type: " + q.type;
  return false;
}

bool d1_preprocess_image_fp16(
    const uint8_t* rgb,
    int src_w,
    int src_h,
    int target_size,
    uint16_t* out_fp16) {
  if (!rgb || src_w <= 0 || src_h <= 0 || !out_fp16 ||
      target_size <= 0 || (target_size % 32) != 0) {
    return false;
  }
  const int D = target_size;
  const size_t d_sz = static_cast<size_t>(D);
  // Separable bicubic resize: horizontal (src_h x D x 3) -> vertical (D x D x 3).
  auto cx = build_bicubic_coeffs(src_w, D);
  auto cy = build_bicubic_coeffs(src_h, D);
  std::vector<float> tmp(static_cast<size_t>(src_h) * d_sz * 3u);

  auto horiz_worker = [&](int y0, int y1) {
    for (int y = y0; y < y1; ++y) {
      const uint8_t* srow = rgb + static_cast<size_t>(y) * static_cast<size_t>(src_w) * 3u;
      float* drow = tmp.data() + static_cast<size_t>(y) * d_sz * 3u;
      for (int x = 0; x < D; ++x) {
        const auto& c = cx[static_cast<size_t>(x)];
        float r = 0.0f, g = 0.0f, b = 0.0f;
        const size_t nw = c.weights.size();
        const uint8_t* p = srow + static_cast<size_t>(c.start) * 3u;
        for (size_t k = 0; k < nw; ++k, p += 3) {
          float w = c.weights[k];
          r += w * static_cast<float>(p[0]);
          g += w * static_cast<float>(p[1]);
          b += w * static_cast<float>(p[2]);
        }
        drow[x * 3 + 0] = r;
        drow[x * 3 + 1] = g;
        drow[x * 3 + 2] = b;
      }
    }
  };
  if (src_h >= 128) {
    const int mid = src_h / 2;
    std::thread th(horiz_worker, mid, src_h);
    horiz_worker(0, mid);
    th.join();
  } else {
    horiz_worker(0, src_h);
  }

  // Vertical pass with contiguous row FMA + normalize to [-1, 1] into CHW [3, D, D].
  const int row_floats = D * 3;
  std::vector<float> chw(3u * d_sz * d_sz);
  std::vector<float> row_rgb(static_cast<size_t>(row_floats));
  for (int y = 0; y < D; ++y) {
    std::fill(row_rgb.begin(), row_rgb.end(), 0.0f);
    const auto& c = cy[static_cast<size_t>(y)];
    const size_t nw = c.weights.size();
    for (size_t k = 0; k < nw; ++k) {
      const float w = c.weights[k];
      const float* srow = tmp.data() + (static_cast<size_t>(c.start) + k) * static_cast<size_t>(row_floats);
      int i = 0;
#if defined(__aarch64__)
      const float32x4_t wv = vdupq_n_f32(w);
      for (; i + 8 <= row_floats; i += 8) {
        vst1q_f32(row_rgb.data() + i,
                  vfmaq_f32(vld1q_f32(row_rgb.data() + i), vld1q_f32(srow + i), wv));
        vst1q_f32(row_rgb.data() + i + 4,
                  vfmaq_f32(vld1q_f32(row_rgb.data() + i + 4), vld1q_f32(srow + i + 4), wv));
      }
#endif
      for (; i < row_floats; ++i) row_rgb[static_cast<size_t>(i)] += w * srow[i];
    }
    float* c0 = chw.data() + static_cast<size_t>(y) * d_sz;
    float* c1 = c0 + d_sz * d_sz;
    float* c2 = c1 + d_sz * d_sz;
    for (int x = 0; x < D; ++x) {
      float r = std::max(0.0f, std::min(255.0f, row_rgb[static_cast<size_t>(x * 3 + 0)])) * (1.0f / 127.5f) - 1.0f;
      float g = std::max(0.0f, std::min(255.0f, row_rgb[static_cast<size_t>(x * 3 + 1)])) * (1.0f / 127.5f) - 1.0f;
      float b = std::max(0.0f, std::min(255.0f, row_rgb[static_cast<size_t>(x * 3 + 2)])) * (1.0f / 127.5f) - 1.0f;
      c0[x] = r;
      c1[x] = g;
      c2[x] = b;
    }
  }

  // Patchify: [C=3, gh/M, M=2, p=16, gw/M, M=2, p=16]
  //   -> permute [gh/M, gw/M, M, M, C, p, p]
  //   -> temporal expand (T=2 duplicating each patch row) -> [(D/16)^2, 1536] FP16.
  constexpr int P = 16;
  constexpr int M = 2;
  const int gh_m = D / (P * M);
  const int gw_m = D / (P * M);
  const size_t expected_patches = static_cast<size_t>((D / P) * (D / P));
  size_t patch_idx = 0;
  for (int bm_y = 0; bm_y < gh_m; ++bm_y) {
    for (int bm_x = 0; bm_x < gw_m; ++bm_x) {
      for (int my = 0; my < M; ++my) {
        for (int mx = 0; mx < M; ++mx) {
          uint16_t* dst = out_fp16 + patch_idx * kD1VisionPatchDim;
          size_t off = 0;
          const int y0 = (bm_y * M + my) * P;
          const int x0 = (bm_x * M + mx) * P;
          for (int ch = 0; ch < 3; ++ch) {
            const float* plane = chw.data() + static_cast<size_t>(ch) * d_sz * d_sz;
            // unsqueeze(6) inserts temporal_patch_size=2 between channel and patch_h:
            // [C, T=2, p_h=16, p_w=16]
            uint16_t* t0_dst = dst + off;
            for (int py = 0; py < P; ++py) {
              const float* row = plane + static_cast<size_t>(y0 + py) * d_sz + x0;
#if defined(__aarch64__)
              for (int px = 0; px < P; px += 4) {
                float16x4_t hv = vcvt_f16_f32(vld1q_f32(row + px));
                vst1_u16(dst + off + px, vreinterpret_u16_f16(hv));
              }
              off += P;
#else
              for (int px = 0; px < P; ++px) {
                dst[off++] = d1_fp16_from_f32(row[px]);
              }
#endif
            }
            // T=1 is an exact copy of T=0 (256 FP16 elements).
            std::memcpy(dst + off, t0_dst, 256u * sizeof(uint16_t));
            off += 256u;
          }
          ++patch_idx;
        }
      }
    }
  }
  return patch_idx == expected_patches;
}

bool d1_preprocess_image_384_fp16(
    const uint8_t* rgb,
    int src_w,
    int src_h,
    uint16_t* out_fp16) {
  return d1_preprocess_image_fp16(rgb, src_w, src_h, kD1VisionSize, out_fp16);
}

}  // namespace neomind_rkllm
