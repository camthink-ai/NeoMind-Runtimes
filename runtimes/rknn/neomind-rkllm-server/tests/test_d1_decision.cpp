// Copyright (c) 2026 CamThink. All rights reserved.
#include <cstdlib>
#include <cmath>
#include <cstdio>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

#include "d1_decision.h"

#define CHECK(expr)                                                                  \
  do {                                                                               \
    if (!(expr)) {                                                                   \
      std::fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #expr); \
      std::abort();                                                                  \
    }                                                                                \
  } while (0)

using namespace neomind_rkllm;

namespace {

// Deterministic mock tokenizer covering words, digits 0..999, option codes, and special markers.
class MockD1Tokenizer final : public D1TokenizerView {
 public:
  MockD1Tokenizer() {
    specials_ = {"<|startoftext|>", "<|vision_start|>", "<|vision_end|>", "<|im_start|>", "<|im_end|>", "<|image|>"};
    add_tok("<|startoftext|>", 124894);
    add_tok("<|im_start|>", 124899);
    add_tok("<|im_end|>", 124900);
    add_tok("<|vision_start|>", 125009);
    add_tok("<|vision_end|>", 125010);
    add_tok("<|image|>", 125030);
    add_tok("yes", 10);
    add_tok("Yes", 11);
    add_tok("YES", 12);
    add_tok("no", 13);
    add_tok("No", 14);
    add_tok("NO", 15);
    add_tok(":", 20);
    add_tok(":\n", 21);
    add_tok("\n", 22);
    int next_id = 100;
    for (int i = 0; i < 1000; ++i) {
      std::string s = std::to_string(i);
      add_tok(s, next_id++);
      add_tok(" " + s, next_id++);
    }
    for (char c = 'A'; c <= 'Z'; ++c) {
      std::string s(1, c);
      add_tok(s, next_id++);
      add_tok(" " + s, next_id++);
    }
    for (char a = 'A'; a <= 'Z'; ++a) {
      for (char b = 'A'; b <= 'Z'; ++b) {
        std::string s;
        s.push_back(a);
        s.push_back(b);
        add_tok(s, next_id++);
      }
    }
  }

  std::vector<int32_t> encode(const std::string& text) const override {
    std::vector<int32_t> ids;
    size_t i = 0;
    while (i < text.size()) {
      // Exact match shortcut for whole-token queries (numbers, option codes, yes/no).
      if (i == 0) {
        auto full = str_to_id_.find(text);
        if (full != str_to_id_.end()) return {full->second};
      }
      // Special token match
      bool matched = false;
      for (const auto& sp : specials_) {
        if (text.compare(i, sp.size(), sp) == 0) {
          ids.push_back(str_to_id_.at(sp));
          i += sp.size();
          matched = true;
          break;
        }
      }
      if (matched) continue;
      if (text.compare(i, 2, ":\n") == 0) {
        ids.push_back(21);
        i += 2;
        continue;
      }
      if (text[i] == ':') {
        ids.push_back(20);
        ++i;
        continue;
      }
      if (text[i] == '\n') {
        ids.push_back(22);
        ++i;
        continue;
      }
      // Group alphanumeric runs into deterministic synthetic ids >= 10000
      if (std::isalnum(static_cast<unsigned char>(text[i]))) {
        size_t j = i;
        while (j < text.size() && std::isalnum(static_cast<unsigned char>(text[j]))) ++j;
        std::string word = text.substr(i, j - i);
        auto it = str_to_id_.find(word);
        if (it != str_to_id_.end()) ids.push_back(it->second);
        else ids.push_back(20000 + static_cast<int32_t>(std::hash<std::string>{}(word) % 50000));
        i = j;
        continue;
      }
      // UTF-8 byte / punctuation fallback
      ids.push_back(30000 + static_cast<unsigned char>(text[i]));
      ++i;
    }
    return ids;
  }

  std::string decode_one(int32_t id) const override {
    auto it = id_to_str_.find(id);
    return (it != id_to_str_.end()) ? it->second : "";
  }

  int32_t token_to_id(const std::string& tok) const override {
    auto it = str_to_id_.find(tok);
    return (it != str_to_id_.end()) ? it->second : -1;
  }

  const std::vector<std::string>& special_tokens() const override {
    return specials_;
  }

 private:
  void add_tok(const std::string& s, int32_t id) {
    str_to_id_[s] = id;
    id_to_str_[id] = s;
  }
  std::vector<std::string> specials_;
  std::unordered_map<std::string, int32_t> str_to_id_;
  std::unordered_map<int32_t, std::string> id_to_str_;
};

void test_fp16_roundtrip() {
  for (float v : {0.0f, 1.0f, -1.0f, 0.5f, -10000.0f, 3.25f, 1e-4f}) {
    uint16_t h = d1_fp16_from_f32(v);
    float back = d1_f32_from_fp16(h);
    CHECK(std::fabs(back - v) <= std::max(1e-3f, std::fabs(v) * 1e-3f));
  }
}

void test_calibration() {
  nlohmann::json j = {
      {"default", 1.3374},
      {"temperatures", {{"noul", 1.5}}},
      {"tables", {
          {"multiple", {{0.0, 0.0}, {0.5, 0.4}, {1.0, 1.0}}},
          {"estimate", {{0.1, 0.15}, {0.5, 0.5}, {0.9, 0.85}}},
      }},
  };
  D1Calibration cal;
  std::string err;
  CHECK(load_d1_calibration_json(j, cal, err));
  CHECK(std::fabs(cal.temperature_for("noul", 2) - 1.5f) < 1e-5f);
  CHECK(std::fabs(cal.temperature_for("choice", 3) - 1.3374f) < 1e-4f);
  CHECK(std::fabs(cal.through("multiple", 0.25) - 0.2) < 1e-6);
  CHECK(std::fabs(cal.through("multiple", -1.0) - 0.0) < 1e-6);
  CHECK(std::fabs(cal.through("multiple", 2.0) - 1.0) < 1e-6);
  CHECK(std::fabs(cal.level("estimate", 0.5) - 0.5) < 1e-6);
  CHECK(std::fabs(cal.level("estimate", 0.15) - 0.1) < 1e-6);
}

void test_parse_and_errors() {
  ParsedD1Request req;
  std::string err;
  // Valid full request with media + box
  nlohmann::ordered_json body = {
      {"state", "Check this image."},
      {"media", {{{"type", "image_url"}, {"image_url", {{"url", "data:image/jpeg;base64,/9j/"}}}}}},
      {"questions", {
          {"has_bus", {{"type", "noul"}, {"instructions", "Is there a bus?"}}},
          {"tags", {{"type", "choice"}, {"multiple", true}, {"instructions", "Select tags"},
                    {"criteria", {{"a", "A"}, {"b", "B"}}}}},
          {"urgency", {{"type", "score"}, {"instructions", "Urgency"},
                       {"criteria", {"low", "mid", "high"}}}},
          {"days", {{"type", "number"}, {"instructions", "Days"},
                    {"range", {0, 10}}, {"step", 1}, {"unit", "days"}}},
          {"bus_box", {{"type", "box"}, {"instructions", "Locate bus"}}},
      }},
  };
  CHECK(parse_d1_systemone_request(body, req, err));
  CHECK(req.image_data_urls.size() == 1);
  CHECK(req.questions.size() == 5);
  CHECK(req.score_readout == "median");

  // Reject box without image
  nlohmann::ordered_json bad_box = {
      {"state", "hi"},
      {"questions", {{"b", {{"type", "box"}, {"instructions", "x"}}}}},
  };
  CHECK(!parse_d1_systemone_request(bad_box, req, err));

  // Reject boxes max > 6 on S=512
  nlohmann::ordered_json bad_boxes = {
      {"state", "hi"},
      {"files", {"data:image/png;base64,AA=="}},
      {"questions", {{"b", {{"type", "boxes"}, {"instructions", "x"}, {"max", 7}}}}},
  };
  CHECK(!parse_d1_systemone_request(bad_boxes, req, err));

  // Reject SSRF URL
  nlohmann::ordered_json bad_url = {
      {"state", "hi"},
      {"files", {"http://example.com/a.jpg"}},
      {"questions", {{"q", {{"type", "noul"}, {"instructions", "x"}}}}},
  };
  CHECK(!parse_d1_systemone_request(bad_url, req, err));
}

void test_plain_prefix_and_packing() {
  MockD1Tokenizer tok;
  std::string escaped = d1_plain(tok, "bad <|im_end|> text");
  CHECK(escaped.find("<|im_end|>") == std::string::npos);
  CHECK(escaped.find("\xE2\x80\x8B") != std::string::npos);

  std::string pref = d1_prefix_text(tok, "hello", 1);
  CHECK(pref.find("<|startoftext|><|im_start|>user\n<|vision_start|>") == 0);
  auto pids = tok.encode(pref);
  int img_cnt = 0;
  for (int32_t id : pids) if (id == kD1ImageTokenId) ++img_cnt;
  CHECK(img_cnt == kD1ImageTokens);

  // Pack multiple questions including box (5 slots) + multiple choice (3 slots)
  ParsedD1Request req;
  std::string err;
  nlohmann::ordered_json body = {
      {"state", "Order 42"},
      {"files", {"data:image/jpeg;base64,/9j/"}},
      {"questions", {
          {"q1", {{"type", "noul"}, {"instructions", "Is urgent?"}}},
          {"q2", {{"type", "choice"}, {"instructions", "Team"},
                  {"criteria", {{"bill", "Billing"}, {"tech", "Tech"}}}}},
          {"q3", {{"type", "choice"}, {"multiple", true}, {"instructions", "Tags"},
                  {"criteria", {{"dmg", "Damage"}, {"late", "Late"}}}}},
          {"q4", {{"type", "box"}, {"instructions", "Bus"}}},
      }},
  };
  CHECK(parse_d1_systemone_request(body, req, err));
  std::vector<D1Pass> passes;
  CHECK(pack_d1_passes(tok, req, passes, err));
  CHECK(passes.size() == 1);
  CHECK(passes[0].slots.size() == 1 + 1 + 2 + 5);
  CHECK(passes[0].slot_positions.size() == passes[0].slots.size());
  for (size_t i = 1; i < passes[0].slot_positions.size(); ++i) {
    CHECK(passes[0].slot_positions[i] > passes[0].slot_positions[i - 1]);
  }

  // Test automatic multi-pass splitting when set_size = 2
  req.set_size = 2;
  CHECK(pack_d1_passes(tok, req, passes, err));
  CHECK(passes.size() == 2);
  CHECK(passes[0].total_questions == 2 && passes[1].total_questions == 2);

  // Verify masks (bidirectional state, isolated questions, diagonal padding)
  std::vector<uint16_t> fm(kD1BucketLen * kD1BucketLen), sm(kD1BucketLen * kD1BucketLen);
  build_d1_masks(passes[0], fm.data(), sm.data());
  const int n = static_cast<int>(passes[0].token_ids.size());
  // State sees state bidirectionally
  CHECK(d1_f32_from_fp16(fm[0 * kD1BucketLen + (passes[0].state_len - 1)]) == 0.0f);
  // First question does not see second question in full mask
  CHECK(d1_f32_from_fp16(fm[passes[0].state_len * kD1BucketLen + (n - 1)]) == kD1MaskNeg);
  // Padding sees only itself
  CHECK(d1_f32_from_fp16(fm[n * kD1BucketLen + n]) == 0.0f);
  CHECK(d1_f32_from_fp16(fm[n * kD1BucketLen + 0]) == kD1MaskNeg);
}

void test_sparse_readout_matches_full_vocab() {
  constexpr size_t V = 64, H = 8;
  std::vector<uint16_t> emb(V * H);
  std::vector<float> h(H);
  for (size_t d = 0; d < H; ++d) h[d] = 0.2f * static_cast<float>(d + 1);
  for (size_t v = 0; v < V; ++v) {
    for (size_t d = 0; d < H; ++d) {
      float val = std::sin(static_cast<float>(v * 7 + d * 3)) * 0.5f;
      emb[v * H + d] = d1_fp16_from_f32(val);
    }
  }
  D1SlotSpec slot;
  slot.tempered = true;
  slot.candidate_groups = {{1, 2}, {3}, {4, 5, 6}};
  slot.unique_tokens = {1, 2, 3, 4, 5, 6};
  slot.group_indices = {{0, 1}, {2}, {3, 4, 5}};
  float temp = 1.35f;

  std::vector<double> sparse_p;
  std::string err;
  CHECK(compute_d1_slot_probs(h.data(), emb.data(), V, H, slot, temp, sparse_p, err));

  // Naive full-vocab log_softmax followed by group max-pool + temp softmax
  std::vector<double> logits(V);
  double m = -1e30;
  for (size_t v = 0; v < V; ++v) {
    double acc = 0.0;
    for (size_t d = 0; d < H; ++d) acc += h[d] * d1_f32_from_fp16(emb[v * H + d]);
    logits[v] = acc;
    if (acc > m) m = acc;
  }
  double zsum = 0.0;
  for (double x : logits) zsum += std::exp(x - m);
  double logz = m + std::log(zsum);
  std::vector<double> scores;
  for (const auto& grp : slot.candidate_groups) {
    double best = -1e30;
    for (int32_t tid : grp) best = std::max(best, logits[tid] - logz);
    scores.push_back(best / temp);
  }
  double smax = *std::max_element(scores.begin(), scores.end());
  double ssum = 0.0;
  for (double& s : scores) { s = std::exp(s - smax); ssum += s; }
  for (size_t i = 0; i < scores.size(); ++i) {
    CHECK(std::fabs(sparse_p[i] - scores[i] / ssum) < 1e-6);
  }
}

void test_answers_and_box_halton() {
  D1Calibration cal;
  std::string err;
  nlohmann::ordered_json ans;

  // Box present
  D1QuestionSpec bq;
  bq.key = "bus_box";
  bq.type = "box";
  std::vector<std::vector<double>> probs(5);
  probs[0] = {0.98, 0.02};
  for (int e = 1; e <= 4; ++e) probs[e].assign(1000, 0.0);
  probs[1][216] = 1.0;  // top
  probs[2][650] = 1.0;  // bottom
  probs[3][128] = 1.0;  // left
  probs[4][880] = 1.0;  // right
  CHECK(build_d1_answer(bq, probs, cal, "median", 0.0f, ans, err));
  CHECK(ans["type"] == "box");
  CHECK(std::fabs(ans["box"]["top"].get<double>() - 0.216) < 1e-4);
  CHECK(std::fabs(ans["confidence"].get<double>() - 1.0) < 1e-4);

  // Box absent
  probs[0] = {0.1, 0.9};
  CHECK(build_d1_answer(bq, probs, cal, "median", 0.0f, ans, err));
  CHECK(ans["box"].is_null());
  CHECK(ans["confidence"].get<double>() == 0.0);

  // Choice with abstain_below
  D1QuestionSpec cq;
  cq.key = "team";
  cq.type = "choice";
  cq.choice_options = {{"a", "Billing"}, {"b", "Tech"}, {"idk", "I don't know"}};
  CHECK(build_d1_answer(cq, {{0.45, 0.45, 0.10}}, cal, "median", 0.6f, ans, err));
  CHECK(ans["choice"] == "idk");
}

void test_image_preprocess() {
  std::vector<uint8_t> img(64 * 48 * 3, 255);  // pure white -> +1.0 everywhere
  std::vector<uint16_t> out(kD1VisionPatches * kD1VisionPatchDim);
  CHECK(d1_preprocess_image_384_fp16(img.data(), 64, 48, out.data()));
  for (uint16_t h : out) {
    float v = d1_f32_from_fp16(h);
    CHECK(std::fabs(v - 1.0f) < 1e-3f);
  }
  // Temporal duplication: channel 0 T=0 matches T=1
  std::vector<uint8_t> grad(32 * 32 * 3);
  for (int y = 0; y < 32; ++y)
    for (int x = 0; x < 32; ++x)
      for (int c = 0; c < 3; ++c)
        grad[(y * 32 + x) * 3 + c] = static_cast<uint8_t>((x * 7 + y * 5 + c * 31) % 256);
  CHECK(d1_preprocess_image_384_fp16(grad.data(), 32, 32, out.data()));
  for (size_t i = 0; i < 256; ++i) {
    CHECK(out[i] == out[256 + i]);  // C=0, T=0 vs T=1
  }
  for (uint16_t h : out) {
    float v = d1_f32_from_fp16(h);
    CHECK(v >= -1.001f && v <= 1.001f);
  }
}

void test_masks_bit_exact() {
  D1Pass pass;
  pass.state_len = 30;
  pass.token_ids.assign(180, 1);
  pass.question_ids.assign(180, -1);
  for (int i = 30; i < 80; ++i) pass.question_ids[static_cast<size_t>(i)] = 1;
  for (int i = 80; i < 130; ++i) pass.question_ids[static_cast<size_t>(i)] = 2;
  for (int i = 130; i < 180; ++i) pass.question_ids[static_cast<size_t>(i)] = 3;

  std::vector<uint16_t> fm(kD1BucketLen * kD1BucketLen), sm(kD1BucketLen * kD1BucketLen);
  build_d1_masks(pass, fm.data(), sm.data());

  const uint16_t zero_h = d1_fp16_from_f32(0.0f);
  const uint16_t neg_h = d1_fp16_from_f32(kD1MaskNeg);
  const int n = static_cast<int>(pass.token_ids.size());
  for (int qi = 0; qi < kD1BucketLen; ++qi) {
    for (int ki = 0; ki < kD1BucketLen; ++ki) {
      uint16_t exp_f, exp_s;
      if (qi >= n) {
        exp_f = exp_s = (ki == qi) ? zero_h : neg_h;
      } else if (ki >= n) {
        exp_f = exp_s = neg_h;
      } else {
        bool full_ok = (qi < pass.state_len) || (ki < pass.state_len) ||
                       (pass.question_ids[static_cast<size_t>(qi)] ==
                        pass.question_ids[static_cast<size_t>(ki)]);
        bool sld_ok = (ki <= qi) && (ki > qi - kD1SlidingWindow);
        exp_f = full_ok ? zero_h : neg_h;
        exp_s = sld_ok ? zero_h : neg_h;
      }
      const size_t idx = static_cast<size_t>(qi) * kD1BucketLen + static_cast<size_t>(ki);
      CHECK(fm[idx] == exp_f);
      CHECK(sm[idx] == exp_s);
    }
  }
}

void test_batch_readout_matches_scalar() {
  constexpr size_t V = 400, H = 64;
  std::vector<uint16_t> emb(V * H);
  for (size_t v = 0; v < V; ++v) {
    for (size_t d = 0; d < H; ++d) {
      float val = std::sin(static_cast<float>(v * 11 + d * 5)) * 0.25f;
      emb[v * H + d] = d1_fp16_from_f32(val);
    }
  }
  std::vector<D1SlotSpec> slots(5);
  std::vector<float> temps = {1.3f, 1.0f, 1.0f, 1.0f, 1.0f};
  // Slot 0: distinct small group
  slots[0].tempered = true;
  slots[0].candidate_groups = {{1, 2}, {3, 4}};
  slots[0].unique_tokens = {1, 2, 3, 4};
  slots[0].group_indices = {{0, 1}, {2, 3}};
  // Slots 1..4: shared 300-token group triggering the 2-thread path
  std::vector<int32_t> uniq300;
  std::vector<std::vector<int32_t>> grp300;
  std::vector<std::vector<size_t>> gidx300;
  for (int i = 0; i < 300; ++i) {
    uniq300.push_back(10 + i);
    grp300.push_back({10 + i});
    gidx300.push_back({static_cast<size_t>(i)});
  }
  for (size_t s = 1; s < 5; ++s) {
    slots[s].tempered = false;
    slots[s].candidate_groups = grp300;
    slots[s].unique_tokens = uniq300;
    slots[s].group_indices = gidx300;
  }

  std::vector<uint16_t> sh_fp16(slots.size() * H);
  for (size_t s = 0; s < slots.size(); ++s) {
    for (size_t d = 0; d < H; ++d) {
      sh_fp16[s * H + d] = d1_fp16_from_f32(std::cos(static_cast<float>(s * 7 + d * 3)) * 0.4f);
    }
  }

  std::vector<std::vector<double>> batch_probs;
  std::string err;
  CHECK(compute_d1_batch_slot_probs(sh_fp16.data(), emb.data(), V, H, slots, temps, batch_probs, err));
  CHECK(batch_probs.size() == slots.size());

  for (size_t s = 0; s < slots.size(); ++s) {
    std::vector<float> h_f32(H);
    for (size_t d = 0; d < H; ++d) h_f32[d] = d1_f32_from_fp16(sh_fp16[s * H + d]);
    std::vector<double> single_probs;
    CHECK(compute_d1_slot_probs(h_f32.data(), emb.data(), V, H, slots[s], temps[s], single_probs, err));
    CHECK(batch_probs[s].size() == single_probs.size());
    for (size_t i = 0; i < single_probs.size(); ++i) {
      CHECK(std::fabs(batch_probs[s][i] - single_probs[i]) < 1e-5);
    }
  }
}

void test_image_preprocess_nonsquare_ref() {
  constexpr int W = 640, H = 480;
  std::vector<uint8_t> img(static_cast<size_t>(W) * H * 3);
  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      size_t p = (static_cast<size_t>(y) * W + x) * 3;
      img[p + 0] = static_cast<uint8_t>((x * 3 + y) % 256);
      img[p + 1] = static_cast<uint8_t>((x + y * 5) % 256);
      img[p + 2] = static_cast<uint8_t>((x * 7 + y * 2) % 256);
    }
  }
  std::vector<uint16_t> out(kD1VisionPatches * kD1VisionPatchDim);
  CHECK(d1_preprocess_image_384_fp16(img.data(), W, H, out.data()));
  // Verify exact temporal duplication across all 576 patches x 3 channels
  for (size_t p = 0; p < kD1VisionPatches; ++p) {
    const uint16_t* base = out.data() + p * kD1VisionPatchDim;
    for (size_t ch = 0; ch < 3; ++ch) {
      const uint16_t* t0 = base + ch * 512;
      const uint16_t* t1 = t0 + 256;
      for (size_t i = 0; i < 256; ++i) CHECK(t0[i] == t1[i]);
    }
  }
  // Check top-left patch center vs expected normalized range
  float mean = 0.0f;
  for (uint16_t h : out) {
    float v = d1_f32_from_fp16(h);
    CHECK(std::isfinite(v) && v >= -1.001f && v <= 1.001f);
    mean += v;
  }
  mean /= static_cast<float>(out.size());
  CHECK(std::fabs(mean) < 0.25f);
}

void test_multibucket_and_16x16_vision() {
  // Bucket selection boundary checks.
  const std::vector<int> buckets = {128, 256, 512};
  CHECK(d1_select_bucket(buckets, 0) == -1);
  CHECK(d1_select_bucket(buckets, 1) == 128);
  CHECK(d1_select_bucket(buckets, 128) == 128);
  CHECK(d1_select_bucket(buckets, 129) == 256);
  CHECK(d1_select_bucket(buckets, 256) == 256);
  CHECK(d1_select_bucket(buckets, 257) == 512);
  CHECK(d1_select_bucket(buckets, 512) == 512);
  CHECK(d1_select_bucket(buckets, 513) == -1);
  CHECK(d1_select_bucket({}, 10) == -1);

  // 16x16 vision prefix token count & packing into <= 256 tokens.
  MockD1Tokenizer tok;
  std::string pref64 = d1_prefix_text(tok, nlohmann::ordered_json(nullptr), 1, 64);
  auto p64 = tok.encode(pref64);
  int img_cnt = 0;
  for (int32_t id : p64) if (id == kD1ImageTokenId) ++img_cnt;
  CHECK(img_cnt == 64);

  ParsedD1Request req;
  std::string err;
  nlohmann::ordered_json body = {
      {"files", {"data:image/jpeg;base64,/9j/"}},
      {"questions", {
          {"has_bus", {{"type", "noul"}, {"instructions", "Is there a bus?"}}},
          {"has_people", {{"type", "noul"}, {"instructions", "Are there people?"}}},
          {"setting", {{"type", "choice"}, {"instructions", "Where?"},
                       {"criteria", {{"street", "Outdoor street"}, {"indoor", "Inside"}}}}},
          {"bus_box", {{"type", "box"}, {"instructions", "Locate the bus."}}},
      }},
  };
  CHECK(parse_d1_systemone_request(body, req, err));
  std::vector<D1Pass> passes;
  CHECK(pack_d1_passes(tok, req, passes, err, 512, 64));
  CHECK(passes.size() == 1);
  // MockD1Tokenizer emits 1 token per space/punctuation byte, so compare exact 64 vs 144 delta
  // instead of assuming BPE compression on the synthetic mock tokenizer.
  std::vector<D1Pass> passes144;
  CHECK(pack_d1_passes(tok, req, passes144, err, 512, 144));
  CHECK(passes144.size() == 1);
  CHECK(passes144[0].token_ids.size() - passes[0].token_ids.size() == 80u);
  CHECK(passes144[0].state_len - passes[0].state_len == 80);

  // Bit-exact mask verification across buckets 128, 256, 512, 1024 (both [1,1,S,S] and [1,S,1,S]).
  const uint16_t zero_h = d1_fp16_from_f32(0.0f);
  const uint16_t neg_h = d1_fp16_from_f32(kD1MaskNeg);
  for (int blen : {128, 256, 512, 1024}) {
    const int n = blen - 10;
    const int slen = 30;
    D1Pass pass;
    pass.state_len = slen;
    pass.token_ids.assign(static_cast<size_t>(n), 1);
    pass.question_ids.assign(static_cast<size_t>(n), -1);
    for (int i = slen; i < n; ++i) {
      pass.question_ids[static_cast<size_t>(i)] = (i < slen + 40) ? 1 : 2;
    }
    std::vector<uint16_t> fm(static_cast<size_t>(blen) * blen);
    std::vector<uint16_t> sm(static_cast<size_t>(blen) * blen);
    std::vector<uint16_t> fm_t(static_cast<size_t>(blen) * blen);
    std::vector<uint16_t> sm_t(static_cast<size_t>(blen) * blen);
    build_d1_masks(pass, fm.data(), sm.data(), blen, false);
    build_d1_masks(pass, fm_t.data(), sm_t.data(), blen, true);
    for (int qi = 0; qi < blen; ++qi) {
      for (int ki = 0; ki < blen; ++ki) {
        uint16_t exp_f, exp_s;
        if (qi >= n) {
          exp_f = exp_s = (ki == qi) ? zero_h : neg_h;
        } else if (ki >= n) {
          exp_f = exp_s = neg_h;
        } else {
          bool full_ok = (qi < slen) || (ki < slen) ||
                         (pass.question_ids[static_cast<size_t>(qi)] ==
                          pass.question_ids[static_cast<size_t>(ki)]);
          bool sld_ok = (ki <= qi) && (ki > qi - kD1SlidingWindow);
          exp_f = full_ok ? zero_h : neg_h;
          exp_s = sld_ok ? zero_h : neg_h;
        }
        const size_t idx = static_cast<size_t>(qi) * blen + static_cast<size_t>(ki);
        const size_t idx_t = static_cast<size_t>(ki) * blen + static_cast<size_t>(qi);
        CHECK(fm[idx] == exp_f);
        CHECK(sm[idx] == exp_s);
        CHECK(fm_t[idx_t] == fm[idx]);
        CHECK(sm_t[idx_t] == sm[idx]);
      }
    }
  }

  // Generalized 256x256 (16x16 = 256 patches) preprocessing.
  std::vector<uint8_t> white(64 * 48 * 3, 255);
  std::vector<uint16_t> out256(256u * kD1VisionPatchDim);
  CHECK(d1_preprocess_image_fp16(white.data(), 64, 48, 256, out256.data()));
  for (uint16_t h : out256) {
    CHECK(std::fabs(d1_f32_from_fp16(h) - 1.0f) < 1e-3f);
  }
  // Reject non-multiple of 32.
  CHECK(!d1_preprocess_image_fp16(white.data(), 64, 48, 250, out256.data()));

  constexpr int W = 640, H = 480;
  std::vector<uint8_t> img(static_cast<size_t>(W) * H * 3);
  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      size_t p = (static_cast<size_t>(y) * W + x) * 3;
      img[p + 0] = static_cast<uint8_t>((x * 3 + y) % 256);
      img[p + 1] = static_cast<uint8_t>((x + y * 5) % 256);
      img[p + 2] = static_cast<uint8_t>((x * 7 + y * 2) % 256);
    }
  }
  CHECK(d1_preprocess_image_fp16(img.data(), W, H, 256, out256.data()));
  for (size_t p = 0; p < 256; ++p) {
    const uint16_t* base = out256.data() + p * kD1VisionPatchDim;
    for (size_t ch = 0; ch < 3; ++ch) {
      const uint16_t* t0 = base + ch * 512;
      const uint16_t* t1 = t0 + 256;
      for (size_t i = 0; i < 256; ++i) CHECK(t0[i] == t1[i]);
    }
  }
  for (uint16_t h : out256) {
    float v = d1_f32_from_fp16(h);
    CHECK(std::isfinite(v) && v >= -1.001f && v <= 1.001f);
  }
}

void test_gather_slot_hidden_and_batch_readout() {
  constexpr int S = 12;
  constexpr size_t H = 64;
  constexpr size_t V = 16;
  constexpr size_t PADDED_STRIDE = 80;
  std::vector<uint16_t> emb(V * H);
  for (size_t v = 0; v < V; ++v) {
    for (size_t d = 0; d < H; ++d) {
      emb[v * H + d] = d1_fp16_from_f32(std::sin(static_cast<float>(v * 7 + d * 3)) * 0.25f);
    }
  }
  std::vector<uint16_t> full_contig(static_cast<size_t>(S) * H);
  std::vector<uint16_t> full_padded(static_cast<size_t>(S) * PADDED_STRIDE, d1_fp16_from_f32(-99.0f));
  for (int s = 0; s < S; ++s) {
    for (size_t d = 0; d < H; ++d) {
      uint16_t val = d1_fp16_from_f32(std::cos(static_cast<float>(s * 5 + d * 2)) * 0.4f);
      full_contig[static_cast<size_t>(s) * H + d] = val;
      full_padded[static_cast<size_t>(s) * PADDED_STRIDE + d] = val;
    }
  }
  const std::vector<int32_t> slot_pos = {0, 5, 11, 5};
  std::vector<uint16_t> g_contig, g_padded;
  std::string err;
  CHECK(d1_gather_slot_hidden_fp16(full_contig.data(), S, H, H, slot_pos, g_contig, err));
  CHECK(d1_gather_slot_hidden_fp16(full_padded.data(), S, PADDED_STRIDE, H, slot_pos, g_padded, err));
  CHECK(g_contig.size() == slot_pos.size() * H);
  CHECK(g_contig == g_padded);

  // Out-of-bounds slot positions must be rejected.
  std::vector<uint16_t> g_bad;
  CHECK(!d1_gather_slot_hidden_fp16(full_contig.data(), S, H, H, {S}, g_bad, err));
  CHECK(!d1_gather_slot_hidden_fp16(full_contig.data(), S, H, H, {-1}, g_bad, err));
  CHECK(!d1_gather_slot_hidden_fp16(full_contig.data(), S, H - 1, H, {0}, g_bad, err));

  // Verify exact numerical match through compute_d1_batch_slot_probs.
  std::vector<D1SlotSpec> slots(slot_pos.size());
  std::vector<float> temps = {1.2f, 1.0f, 1.5f, 1.0f};
  for (size_t i = 0; i < slots.size(); ++i) {
    slots[i].tempered = (i % 2 == 0);
    slots[i].candidate_groups = {{1}, {2}, {3}};
    slots[i].unique_tokens = {1, 2, 3};
    slots[i].group_indices = {{0}, {1}, {2}};
  }
  std::vector<std::vector<double>> probs_g, probs_ref;
  CHECK(compute_d1_batch_slot_probs(g_padded.data(), emb.data(), V, H, slots, temps, probs_g, err));
  CHECK(probs_g.size() == slot_pos.size());
  for (size_t i = 0; i < slot_pos.size(); ++i) {
    std::vector<float> h_f32(H);
    const uint16_t* row = full_contig.data() + static_cast<size_t>(slot_pos[i]) * H;
    for (size_t d = 0; d < H; ++d) h_f32[d] = d1_f32_from_fp16(row[d]);
    std::vector<double> single_p;
    CHECK(compute_d1_slot_probs(h_f32.data(), emb.data(), V, H, slots[i], temps[i], single_p, err));
    for (size_t j = 0; j < single_p.size(); ++j) {
      CHECK(std::fabs(probs_g[i][j] - single_p[j]) < 1e-6);
    }
  }
}

}  // namespace

int main() {
  test_fp16_roundtrip();
  test_calibration();
  test_parse_and_errors();
  test_plain_prefix_and_packing();
  test_masks_bit_exact();
  test_sparse_readout_matches_full_vocab();
  test_batch_readout_matches_scalar();
  test_gather_slot_hidden_and_batch_readout();
  test_answers_and_box_halton();
  test_image_preprocess();
  test_image_preprocess_nonsquare_ref();
  test_multibucket_and_16x16_vision();
  std::printf("[PASS] test_d1_decision: all tests passed\n");
  return 0;
}
