// Copyright (c) 2026 CamThink. All rights reserved.
// Licensed under the CamThink NeoMind RKNN3 Runtime License (see LICENSE).
// Commercial use on non-CamThink hardware requires written authorization from CamThink.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <nlohmann/json.hpp>
#include <string>
#include <thread>
#include <vector>

#define TEST_ASSERT(cond)                                                              \
  do {                                                                                 \
    if (!(cond)) {                                                                     \
      std::fprintf(stderr, "Assertion failed: %s (%s:%d)\n", #cond, __FILE__, __LINE__); \
      std::abort();                                                                    \
    }                                                                                  \
  } while (0)

#include "dmc_boost.h"
#include "kv_planner.h"
#include "npu_lock.h"
#include "reasoning_cache.h"
#include "rep_guard.h"
#include "sampler.h"
#include "chat_prompt.h"
#include "stream_parser.h"
#include "vision_cache.h"

using namespace neomind_rkllm;

static void test_spark_prompt() {
  nlohmann::json msgs = {
      {{"role", "system"}, {"content", "Custom system instructions."}},
      {{"role", "user"}, {"content", "Check device sensor-001"}},
      {
          {"role", "assistant"},
          {"reasoning_content", "Need to inspect sensor-001."},
          {"content", ""},
          {"tool_calls", {{{"id", "c1"}, {"type", "function"}, {"function", {{"name", "shell"}, {"arguments", "{\"command\":\"neomind device get sensor-001\"}"}}}}}},
      },
      {{"role", "tool"}, {"content", "{\"status\":\"online\"}"}},
      {{"role", "tool"}, {"content", "{\"battery\":75}"}},
  };
  nlohmann::json tools = {{
      {"type", "function"},
      {"function", {
          {"name", "shell"},
          {"description", "Run CLI"},
          {"parameters", {{"type", "object"}}},
      }},
  }};
  SparkPromptOptions opts;
  opts.enable_thinking = true;
  opts.reasoning_effort = "high";

  SparkPromptResult res = format_spark_prompt(msgs, tools, opts);
  TEST_ASSERT(res.ok);
  TEST_ASSERT(res.start_in_thinking);
  TEST_ASSERT(res.parse_tools);
  TEST_ASSERT(res.text.find("## Tools\nYou have access to the following functions:\n<tools>") != std::string::npos);
  TEST_ASSERT(res.text.find("Custom system instructions.") != std::string::npos);
  TEST_ASSERT(res.text.find("<think>Need to inspect sensor-001.</think>") != std::string::npos);
  TEST_ASSERT(res.text.find("<tool_call>shell<arg_key>command</arg_key><arg_value>neomind device get sensor-001</arg_value></tool_call>") != std::string::npos);
  // Consecutive tool turns coalesce into one <|Tool|> turn
  size_t first_tool_tag = res.text.find("<|Tool|>");
  TEST_ASSERT(first_tool_tag != std::string::npos);
  TEST_ASSERT(res.text.find("<|Tool|>", first_tool_tag + 1) == std::string::npos);
  TEST_ASSERT(res.text.find("<tool_response>{\"status\":\"online\"}</tool_response><tool_response>{\"battery\":75}</tool_response>") != std::string::npos);
  TEST_ASSERT(res.text.rfind("<|Bot|><think>") == res.text.size() - std::string("<|Bot|><think>").size());

  // Non-thinking mode
  opts.enable_thinking = false;
  SparkPromptResult nothink = format_spark_prompt(
      {{{"role", "user"}, {"content", "hi"}}}, nlohmann::json::array(), opts);
  TEST_ASSERT(nothink.ok);
  TEST_ASSERT(!nothink.start_in_thinking);
  TEST_ASSERT(!nothink.parse_tools);
  TEST_ASSERT(nothink.text.rfind("<|Bot|></think>") == nothink.text.size() - std::string("<|Bot|></think>").size());
}

static void test_stream_parser_and_utf8() {
  std::string reasoning;
  std::string content;
  std::vector<ParsedToolCall> tcs;

  StreamCallbacks cb;
  cb.on_reasoning = [&](const std::string& s) { reasoning += s; };
  cb.on_content = [&](const std::string& s) { content += s; };
  cb.on_tool_call = [&](const ParsedToolCall& tc) { tcs.push_back(tc); };

  // Feed 1 byte at a time across </think>, UTF-8 Chinese characters, and <tool_call> tags.
  const std::string payload =
      "分析中文</think>正在执行"
      "<tool_call>shell<arg_key>command</arg_key><arg_value>neomind device list</arg_value>"
      "<arg_key>timeout</arg_key><arg_value>30</arg_value></tool_call>完成";
  SparkStreamParser parser(true, true, cb);
  for (size_t i = 0; i < payload.size(); ++i) {
    parser.feed(payload.substr(i, 1));
    // Every emitted chunk must parse cleanly as valid JSON UTF-8
    auto check_json = nlohmann::json(reasoning).dump();
    auto check_json2 = nlohmann::json(content).dump();
    TEST_ASSERT(!check_json.empty() && !check_json2.empty());
  }
  parser.flush();

  TEST_ASSERT(reasoning == "分析中文");
  TEST_ASSERT(content == "正在执行完成");
  TEST_ASSERT(tcs.size() == 1);
  TEST_ASSERT(tcs[0].name == "shell");
  auto parsed_args = nlohmann::json::parse(tcs[0].arguments_json);
  TEST_ASSERT(parsed_args["command"] == "neomind device list");
  TEST_ASSERT(parsed_args["timeout"] == 30);
}

static void test_sampler_thinking_budget() {
  const int vocab = 16;
  const int eos_id = 1;
  const int think_close = 2;
  const int tok_a = 5;
  const int tok_b = 6;

  SamplingOptions opts;
  opts.vocab_size = vocab;
  opts.eos_ids = {eos_id};
  opts.think_close_id = think_close;
  opts.start_in_thinking = true;
  opts.thinking_budget = 3;
  opts.temperature = 0.0f;  // greedy

  std::vector<float16> logits_a(vocab, fp32_to_fp16(-5.0f));
  logits_a[tok_a] = fp32_to_fp16(5.0f);

  std::vector<float16> logits_b(vocab, fp32_to_fp16(-5.0f));
  logits_b[tok_b] = fp32_to_fp16(5.0f);

  TokenSampler sampler(opts);
  TEST_ASSERT(sampler.sample(logits_a.data()) == tok_a);  // think 1
  TEST_ASSERT(sampler.sample(logits_a.data()) == tok_a);  // think 2
  TEST_ASSERT(sampler.sample(logits_a.data()) == tok_a);  // think 3
  // 4th sample reaches thinking_budget=3 and forces </think>
  TEST_ASSERT(sampler.sample(logits_a.data()) == think_close);
  TEST_ASSERT(sampler.forced_answer_close());
  TEST_ASSERT(sampler.thinking_tokens() == 3);
  // Subsequent tokens stay in answer channel
  TEST_ASSERT(sampler.sample(logits_b.data()) == tok_b);
}

static void test_kv_planner() {
  std::vector<int32_t> resident;
  for (int i = 0; i < 4500; ++i) resident.push_back(i + 100);

  // 1. Exact tail match
  std::vector<int32_t> prompt_tail = resident;
  prompt_tail.push_back(9999);
  KvPlan p_tail = plan_kv_prefix(resident, true, 4500, prompt_tail, true, true, 2048);
  TEST_ASSERT(p_tail.kind == KvMatchKind::Tail);
  TEST_ASSERT(p_tail.reused_tokens == 4500);
  TEST_ASSERT(p_tail.feed_offset == 4500);
  TEST_ASSERT(!p_tail.need_clear_all && !p_tail.need_keep_n);

  // 2. Checkpoint rewind match: diverges at token 4200, ckpt_hi=4500 -> keep=4096
  std::vector<int32_t> prompt_rw(resident.begin(), resident.begin() + 4200);
  prompt_rw.push_back(7777);
  KvPlan p_rw = plan_kv_prefix(resident, true, 4500, prompt_rw, true, true, 2048);
  TEST_ASSERT(p_rw.kind == KvMatchKind::Rewind);
  TEST_ASSERT(p_rw.reused_tokens == 4096);
  TEST_ASSERT(p_rw.keep_n_tokens == 4096);
  TEST_ASSERT(p_rw.need_keep_n && !p_rw.need_clear_all);

  // 3. Rewind capped by ckpt_hi: diverges at 4200, but ckpt_hi=2500 -> keep=2048
  KvPlan p_cap = plan_kv_prefix(resident, true, 2500, prompt_rw, true, true, 2048);
  TEST_ASSERT(p_cap.kind == KvMatchKind::Rewind);
  TEST_ASSERT(p_cap.reused_tokens == 2048);

  // 4. Uncached request (cache_prompt=false)
  KvPlan p_uncached = plan_kv_prefix(resident, true, 4500, {1, 2, 3}, true, false, 2048);
  TEST_ASSERT(p_uncached.kind == KvMatchKind::Uncached);
  TEST_ASSERT(p_uncached.need_clear_all);
  TEST_ASSERT(p_uncached.keep_history == 0);

  // 5. Rewind constrained by min_rewind_tokens floor
  std::vector<int32_t> prompt_short_div(resident.begin(), resident.begin() + 2600);
  prompt_short_div.push_back(8888);
  KvPlan p_floor_cold = plan_kv_prefix(resident, true, 4500, prompt_short_div, true, true, 2048, 4096);
  TEST_ASSERT(p_floor_cold.kind == KvMatchKind::Cold);
  TEST_ASSERT(p_floor_cold.need_clear_all);
  KvPlan p_floor_ok = plan_kv_prefix(resident, true, 4500, prompt_rw, true, true, 2048, 4096);
  TEST_ASSERT(p_floor_ok.kind == KvMatchKind::Rewind);
  TEST_ASSERT(p_floor_ok.reused_tokens == 4096);

  // 6. Direct aligned rewind when checkpoints are disabled (ckpt_interval == 0, direct_rewind_align == 32)
  KvPlan p_direct_off = plan_kv_prefix(resident, true, 0, prompt_rw, true, true, 0, 0, 0);
  TEST_ASSERT(p_direct_off.kind == KvMatchKind::Cold);
  KvPlan p_direct_on = plan_kv_prefix(resident, true, 0, prompt_rw, true, true, 0, 0, 32);
  TEST_ASSERT(p_direct_on.kind == KvMatchKind::Rewind);
  TEST_ASSERT(p_direct_on.reused_tokens == 4192);
  TEST_ASSERT(p_direct_on.keep_n_tokens == 4192);
  TEST_ASSERT(p_direct_on.keep_n_tokens % 32 == 0);
  TEST_ASSERT(p_direct_on.need_keep_n && !p_direct_on.need_clear_all);

  // 7. Rolling checkpoint tail overwrite (ckpt_count=2, interval=2048: 1 fixed @2048 + 1 rolling tail)
  std::vector<int32_t> long_resident(9000);
  for (size_t i = 0; i < long_resident.size(); ++i) long_resident[i] = static_cast<int32_t>(i + 1);
  // Rolling tail slot holds 8192, fixed slot holds 2048; intermediate 4096/6144 were overwritten.
  std::vector<int32_t> div_at_5000(long_resident.begin(), long_resident.begin() + 5000);
  div_at_5000.push_back(99999);
  KvPlan p_tail_ov_fallback = plan_kv_prefix(
      long_resident, true, 8500, div_at_5000, true, true, 2048, 0, 0, 0, 2, true);
  TEST_ASSERT(p_tail_ov_fallback.kind == KvMatchKind::Rewind);
  TEST_ASSERT(p_tail_ov_fallback.reused_tokens == 2048);
  TEST_ASSERT(p_tail_ov_fallback.keep_n_tokens == 2048);

  // When lcp >= rolling tail slot (8192 <= 8300), rewind uses rolling tail slot 8192.
  std::vector<int32_t> div_at_8300(long_resident.begin(), long_resident.begin() + 8300);
  div_at_8300.push_back(88888);
  KvPlan p_tail_ov_hit = plan_kv_prefix(
      long_resident, true, 8500, div_at_8300, true, true, 2048, 0, 0, 0, 2, true);
  TEST_ASSERT(p_tail_ov_hit.kind == KvMatchKind::Rewind);
  TEST_ASSERT(p_tail_ov_hit.reused_tokens == 8192);
  TEST_ASSERT(p_tail_ov_hit.keep_n_tokens == 8192);
}

static void test_reasoning_cache_and_prompt_overrides() {
  ActiveReasoningCache cache;
  const nlohmann::json tools = nlohmann::json::array();
  const nlohmann::json msgs_t1 = {
      {{"role", "system"}, {"content", "Monitor sensors."}},
      {{"role", "user"}, {"content", "Check s1"}},
  };
  const uint64_t h1 = hash_reasoning_prefix(false, true, "low", false, "", tools, msgs_t1, msgs_t1.size());
  const std::string vis1 = canonical_assistant_visible("s1 is OK.", nlohmann::json::array());
  cache.record(h1, vis1, "<think>checking s1 internals</think>s1 is OK.", 40);

  // Turn 2: client strips reasoning_content -> override restores exact raw_body
  const nlohmann::json msgs_t2 = {
      {{"role", "system"}, {"content", "Monitor sensors."}},
      {{"role", "user"}, {"content", "Check s1"}},
      {{"role", "assistant"}, {"content", "s1 is OK."}},
      {{"role", "user"}, {"content", "Check s2"}},
  };
  auto ov2 = cache.build_overrides(false, true, "low", false, "", tools, msgs_t2, 4096);
  TEST_ASSERT(ov2.size() == 1);
  TEST_ASSERT(ov2.at(2) == "<think>checking s1 internals</think>s1 is OK.");

  // Prompt formatted with override reproduces full thinking block cleanly
  SparkPromptOptions popts;
  popts.enable_thinking = true;
  popts.reasoning_effort = "low";
  popts.assistant_body_overrides = &ov2;
  SparkPromptResult p2 = format_spark_prompt(msgs_t2, tools, popts);
  TEST_ASSERT(p2.ok);
  TEST_ASSERT(p2.text.find("<|Bot|><think>checking s1 internals</think>s1 is OK.") != std::string::npos);

  // Effort change or prefix change must NOT match
  auto ov_effort = cache.build_overrides(false, true, "high", false, "", tools, msgs_t2, 4096);
  TEST_ASSERT(ov_effort.empty());

  // Spark (!uses_chatml) embeds enable_thinking in default_system so toggling it invalidates the prefix.
  auto ov_spark_no_think = cache.build_overrides(false, false, "low", false, "", tools, msgs_t2, 4096);
  TEST_ASSERT(ov_spark_no_think.empty());

  // ChatML keeps prefix [0, i) identical regardless of enable_thinking, so flipping thinking on
  // follow-up turns still hits cached <think> blocks.
  const uint64_t h_chatml =
      hash_reasoning_prefix(true, true, "low", false, "", tools, msgs_t1, msgs_t1.size());
  cache.record(h_chatml, vis1, "<think>\nchecking chatml\n</think>\ns1 is OK.", 40);
  auto ov_chatml_off = cache.build_overrides(true, false, "low", false, "", tools, msgs_t2, 4096);
  TEST_ASSERT(ov_chatml_off.size() == 1);
  TEST_ASSERT(ov_chatml_off.at(2) == "<think>\nchecking chatml\n</think>\ns1 is OK.");

  // Record Turn 2 with tool_call (content=null vs content="" + unsorted args parity)
  const uint64_t h2 = hash_reasoning_prefix(false, true, "low", false, "", tools, msgs_t2, msgs_t2.size());
  const nlohmann::json tc_out = {{{"function", {{"name", "shell"}, {"arguments", "{\"b\":2,\"a\":1}"}}}}};
  const std::string vis2 = canonical_assistant_visible("", tc_out);
  cache.record(h2, vis2, "<think>run shell</think><tool_call>shell<arg_key>a</arg_key><arg_value>1</arg_value><arg_key>b</arg_key><arg_value>2</arg_value></tool_call>", 50);

  nlohmann::json msgs_t3 = msgs_t2;
  nlohmann::json asst_tc;
  asst_tc["role"] = "assistant";
  asst_tc["content"] = nullptr;
  asst_tc["tool_calls"] = {{
      {"id", "c1"},
      {"type", "function"},
      {"function", {{"name", "shell"}, {"arguments", "{\"a\": 1, \"b\": 2}"}}},
  }};
  msgs_t3.push_back(std::move(asst_tc));
  msgs_t3.push_back(nlohmann::json({{"role", "tool"}, {"content", "done"}}));
  msgs_t3.push_back(nlohmann::json({{"role", "user"}, {"content", "Summarize"}}));

  // Both Turn 1 (idx=2) and Turn 2 tool call (idx=4) resolve without reasoning_content
  auto ov3 = cache.build_overrides(false, true, "low", false, "", tools, msgs_t3, 4096);
  TEST_ASSERT(ov3.size() == 2);
  TEST_ASSERT(ov3.count(2) == 1 && ov3.count(4) == 1);

  // Client-supplied reasoning_content on idx=2 stays untouched
  nlohmann::json msgs_client_rc = msgs_t3;
  msgs_client_rc[2]["reasoning_content"] = "client-provided";
  auto ov_client = cache.build_overrides(false, true, "low", false, "", tools, msgs_client_rc, 4096);
  TEST_ASSERT(ov_client.count(2) == 0 && ov_client.count(4) == 1);

  // Context budget ceiling disables injection cleanly
  auto ov_capped = cache.build_overrides(false, true, "low", false, "", tools, msgs_t3, 60);
  TEST_ASSERT(ov_capped.empty());

  // Leading/trailing ASCII whitespace in client content still matches trimmed server visible key
  TEST_ASSERT(canonical_assistant_visible("hello\n\n", nlohmann::json::array()) ==
              canonical_assistant_visible("  hello ", nlohmann::json::array()));

  // Capturing matched_entries + re-seeding after cold clear preserves multi-turn hits
  std::vector<neomind_rkllm::ReasoningTurnEntry> matched;
  auto ov_matched = cache.build_overrides(false, true, "low", false, "", tools, msgs_t3, 4096, &matched);
  TEST_ASSERT(ov_matched.size() == 2);
  TEST_ASSERT(matched.size() == 2);
  cache.clear();
  TEST_ASSERT(cache.size() == 0);
  cache.seed(matched);
  TEST_ASSERT(cache.size() == 2);
  auto ov_after_seed = cache.build_overrides(false, true, "low", false, "", tools, msgs_t3, 4096);
  TEST_ASSERT(ov_after_seed == ov_matched);

  std::vector<neomind_rkllm::ReasoningTurnEntry> matched_overflow;
  auto ov_over = cache.build_overrides(false, true, "low", false, "", tools, msgs_t3, 60, &matched_overflow);
  TEST_ASSERT(ov_over.empty());
  TEST_ASSERT(matched_overflow.empty());

  cache.clear();
  TEST_ASSERT(cache.size() == 0);
}

static void test_sampler_large_vocab_paths() {
  const int vocab = 151936;
  std::vector<float16> logits(static_cast<size_t>(vocab), fp32_to_fp16(-8.0f));
  logits[42424] = fp32_to_fp16(6.0f);
  logits[100] = fp32_to_fp16(4.5f);

  // 1. Greedy fast scan (temp=0)
  SamplingOptions gopts;
  gopts.vocab_size = vocab;
  gopts.temperature = 0.0f;
  gopts.start_in_thinking = false;
  TokenSampler gsampler(gopts);
  TEST_ASSERT(gsampler.sample(logits.data()) == 42424);

  // 2. Top-K path (top_k=20)
  SamplingOptions kopts = gopts;
  kopts.temperature = 0.6f;
  kopts.top_k = 20;
  kopts.top_p = 0.85f;
  kopts.seed = 12345;
  TokenSampler ksampler(kopts);
  int kt = ksampler.sample(logits.data());
  TEST_ASSERT(kt == 42424 || kt == 100);

  // 3. Nucleus-only path (top_k=0)
  SamplingOptions nopts = gopts;
  nopts.temperature = 1.0f;
  nopts.top_k = 0;
  nopts.top_p = 0.95f;
  nopts.seed = 12345;
  TokenSampler nsampler(nopts);
  int nt = nsampler.sample(logits.data());
  TEST_ASSERT(nt == 42424 || nt == 100);
}

static void test_chatml_prompt_and_image_helpers() {
  nlohmann::json msgs = {
      {{"role", "system"}, {"content", "Describe images concisely."}},
      {{"role", "user"},
       {"content",
        {
            {{"type", "image_url"}, {"image_url", {{"url", "data:image/png;base64,AQI="}}}},
            {{"type", "text"}, {"text", "What is in this photo?"}},
        }}},
  };
  SparkPromptOptions opts;
  opts.enable_thinking = false;
  opts.image_placeholder = "<image>";
  SparkPromptResult res = format_chatml_prompt(msgs, nlohmann::json::array(), opts);
  TEST_ASSERT(res.ok);
  TEST_ASSERT(!res.start_in_thinking);
  TEST_ASSERT(res.images.size() == 1);
  TEST_ASSERT(res.images[0] == "data:image/png;base64,AQI=");
  TEST_ASSERT(res.text.find("<|im_start|>system\nDescribe images concisely.<|im_end|>\n") != std::string::npos);
  TEST_ASSERT(res.text.find("<|im_start|>user\n<image>What is in this photo?<|im_end|>\n") != std::string::npos);
  TEST_ASSERT(res.text.rfind("<|im_start|>assistant\n") == res.text.size() - std::string("<|im_start|>assistant\n").size());

  std::vector<uint8_t> decoded;
  TEST_ASSERT(base64_decode("data:image/png;base64,AQI=", decoded));
  TEST_ASSERT(decoded.size() == 2 && decoded[0] == 1 && decoded[1] == 2);
  TEST_ASSERT(!base64_decode("!!!invalid!!!", decoded));

  // Bilinear resize 2x2 solid gradient -> 4x4 preserves endpoints cleanly
  const uint8_t src[2 * 2 * 3] = {
      0, 10, 20,   100, 110, 120,
      0, 10, 20,   100, 110, 120,
  };
  uint8_t dst[4 * 4 * 3]{};
  resize_rgb_bilinear(src, 2, 2, dst, 4, 4);
  TEST_ASSERT(dst[0] == 0 && dst[1] == 10 && dst[2] == 20);
  TEST_ASSERT(dst[(4 * 4 - 1) * 3 + 0] == 100);
  TEST_ASSERT(dst[(4 * 4 - 1) * 3 + 1] == 110);
  TEST_ASSERT(dst[(4 * 4 - 1) * 3 + 2] == 120);
  TEST_ASSERT(dst[(0 * 4 + 1) * 3 + 0] >= 24 && dst[(0 * 4 + 1) * 3 + 0] <= 26);
  TEST_ASSERT(dst[(0 * 4 + 2) * 3 + 0] >= 74 && dst[(0 * 4 + 2) * 3 + 0] <= 76);

  uint8_t solid_src[3 * 3 * 3];
  for (size_t k = 0; k < 9; ++k) {
    solid_src[k * 3 + 0] = 42;
    solid_src[k * 3 + 1] = 128;
    solid_src[k * 3 + 2] = 213;
  }
  uint8_t solid_dst[5 * 7 * 3]{};
  resize_rgb_bilinear(solid_src, 3, 3, solid_dst, 5, 7);
  for (size_t k = 0; k < 35; ++k) {
    TEST_ASSERT(solid_dst[k * 3 + 0] == 42);
    TEST_ASSERT(solid_dst[k * 3 + 1] == 128);
    TEST_ASSERT(solid_dst[k * 3 + 2] == 213);
  }
}

static void test_llama_multimodal_variants_and_json_mode() {
  nlohmann::json msgs = {
      {{"role", "user"},
       {"content",
        {
            {{"type", "image_url"}, {"image_url", {{"url", "data:image/png;base64,AAA="}, {"detail", "high"}}}},
            {{"type", "input_image"}, {"image_url", "data:image/png;base64,BBB="}},
            {{"type", "image"}, {"source", {{"type", "base64"}, {"media_type", "image/jpeg"}, {"data", "CCC="}}}},
            {{"type", "input_text"}, {"text", "Inspect [img-1] and "}},
            {{"type", "text"}, {"text", "hear this"}},
            {{"type", "input_audio"}, {"input_audio", {{"data", "DDDD"}, {"format", "wav"}}}},
        }}},
  };
  SparkPromptOptions opts;
  opts.enable_thinking = false;
  opts.image_placeholder = "<image>";
  opts.json_mode = true;
  opts.json_schema_hint = "{\"type\":\"object\"}";
  SparkPromptResult res = format_chatml_prompt(msgs, nlohmann::json::array(), opts);
  TEST_ASSERT(res.ok);
  TEST_ASSERT(res.images.size() == 3);
  TEST_ASSERT(res.images[2] == "data:image/jpeg;base64,CCC=");
  TEST_ASSERT(res.audios.size() == 1 && res.audios[0] == "DDDD");
  TEST_ASSERT(res.text.find("Respond with a valid JSON object only.") != std::string::npos);
  TEST_ASSERT(res.text.find("JSON Schema: {\"type\":\"object\"}") != std::string::npos);

  nlohmann::json img_data = {{{"id", 1}, {"data", "data:image/png;base64,EEE="}}};
  TEST_ASSERT(apply_llama_image_data(img_data, res, opts.image_placeholder));
  TEST_ASSERT(res.images.size() == 4);
  TEST_ASSERT(res.images[3] == "data:image/png;base64,EEE=");
  TEST_ASSERT(res.text.find("[img-1]") == std::string::npos);
  TEST_ASSERT(res.text.find("Inspect <image> and hear this") != std::string::npos);

  // Remote image URLs must be rejected cleanly.
  nlohmann::json bad_msgs = {
      {{"role", "user"},
       {"content", {{{"type", "image_url"}, {"image_url", {{"url", "https://example.com/a.png"}}}}}}},
  };
  SparkPromptResult bad_res = format_chatml_prompt(bad_msgs, nlohmann::json::array(), opts);
  TEST_ASSERT(!bad_res.ok);
  TEST_ASSERT(bad_res.error.find("base64") != std::string::npos);
}

static void test_stream_parser_stop_and_inline_thinking() {
  // 1. Stop-sequence detection across 1-byte streaming boundaries
  std::string out;
  bool stop_cb_fired = false;
  StreamCallbacks cb;
  cb.on_content = [&](const std::string& s) { out += s; };
  SparkStreamParser p_stop(
      false, false, cb, false, {"END", "\nUser:"}, [&]() { stop_cb_fired = true; });
  const std::string raw = "Hello world\nUser: extra ignored";
  for (size_t i = 0; i < raw.size(); ++i) {
    p_stop.feed(raw.substr(i, 1));
  }
  p_stop.flush();
  TEST_ASSERT(p_stop.stop_hit());
  TEST_ASSERT(stop_cb_fired);
  TEST_ASSERT(out == "Hello world");

  // 2. Partial match that does NOT complete should flush normally
  std::string out2;
  StreamCallbacks cb2;
  cb2.on_content = [&](const std::string& s) { out2 += s; };
  SparkStreamParser p_partial(false, false, cb2, false, {"END"});
  for (char c : std::string("Prefix ENX suffix")) {
    p_partial.feed(std::string(1, c));
  }
  p_partial.flush();
  TEST_ASSERT(!p_partial.stop_hit());
  TEST_ASSERT(out2 == "Prefix ENX suffix");

  // 3. reasoning_format=none emits <think>...</think> inline into content
  std::string reason3;
  std::string content3;
  StreamCallbacks cb3;
  cb3.on_reasoning = [&](const std::string& s) { reason3 += s; };
  cb3.on_content = [&](const std::string& s) { content3 += s; };
  SparkStreamParser p_inline(true, false, cb3, true);
  p_inline.feed("step1</think>answer");
  p_inline.flush();
  TEST_ASSERT(reason3.empty());
  TEST_ASSERT(content3 == "<think>step1</think>answer");
}

static void test_sampler_reset_and_streaming_topk() {
  const int vocab = 64;
  SamplingOptions opts;
  opts.vocab_size = vocab;
  opts.eos_ids = {1};
  opts.think_close_id = 2;
  opts.start_in_thinking = false;
  opts.temperature = 0.6f;
  opts.top_k = 5;
  opts.top_p = 0.9f;
  opts.seed = 12345;
  opts.enable_rep_guard = false;

  std::vector<float16> logits(vocab, fp32_to_fp16(-5.0f));
  logits[10] = fp32_to_fp16(4.0f);
  logits[11] = fp32_to_fp16(3.5f);
  logits[12] = fp32_to_fp16(3.0f);

  TokenSampler sampler;
  sampler.reset(opts);
  int t1 = sampler.sample(logits.data());
  TEST_ASSERT(t1 == 10 || t1 == 11 || t1 == 12);
  TEST_ASSERT(sampler.total_generated() == 1);

  // Resetting with the exact same seed & no penalties must produce the same token cleanly.
  sampler.reset(opts);
  TEST_ASSERT(sampler.total_generated() == 0);
  int t1_repeat = sampler.sample(logits.data());
  TEST_ASSERT(t1_repeat == t1);

  // Resetting into penalty path across multiple tokens must keep buffers valid & distinct.
  opts.repeat_penalty = 1.25f;
  opts.enable_rep_guard = true;
  sampler.reset(opts);
  int p1 = sampler.sample(logits.data());
  int p2 = sampler.sample(logits.data());
  TEST_ASSERT(p1 >= 0 && p1 < vocab);
  TEST_ASSERT(p2 >= 0 && p2 < vocab);
  TEST_ASSERT(sampler.total_generated() == 2);
}

static void test_detect_rep_loop() {
  using neomind_rkllm::detect_rep_loop;
  // Normal JSON / non-repeating tokens
  std::vector<int32_t> normal = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18};
  TEST_ASSERT(!detect_rep_loop(normal, 0));

  // Period 1 x 16
  std::vector<int32_t> p1(16, 42);
  TEST_ASSERT(detect_rep_loop(p1, 0));
  TEST_ASSERT(!detect_rep_loop(p1, 2));  // only 14 tokens after start_idx

  // Period 3 x 8
  std::vector<int32_t> p3 = {99, 98};
  for (int i = 0; i < 8; ++i) {
    p3.push_back(10); p3.push_back(20); p3.push_back(30);
  }
  TEST_ASSERT(detect_rep_loop(p3, 0));

  // Period 12 x 5
  std::vector<int32_t> p12;
  for (int r = 0; r < 5; ++r) {
    for (int j = 0; j < 12; ++j) p12.push_back(100 + j);
  }
  TEST_ASSERT(detect_rep_loop(p12, 0));

  // Period 24 x 4
  std::vector<int32_t> p24;
  for (int r = 0; r < 4; ++r) {
    for (int j = 0; j < 24; ++j) p24.push_back(200 + j);
  }
  TEST_ASSERT(detect_rep_loop(p24, 0));
  // Channel reset after repeating thinking prefix should not trigger false positive
  p24.push_back(555);
  p24.push_back(556);
  TEST_ASSERT(!detect_rep_loop(p24, p24.size() - 2));

  // Throttled check_diversity=false skips 8-gram check on drifting loop, while true catches it
  std::vector<int32_t> drift;
  for (int r = 0; r < 14; ++r) {
    for (int i = 0; i < 23; ++i) drift.push_back(500 + i);
    drift.push_back(9000 + r);
  }
  TEST_ASSERT(!detect_rep_loop(drift, 0, false));
  TEST_ASSERT(detect_rep_loop(drift, 0, true));
}

void test_require_tool_prefilled_prefix_and_parser() {
  nlohmann::json msgs = nlohmann::json::array({
      {{"role", "user"}, {"content", "check system"}},
  });
  nlohmann::json tools = nlohmann::json::array({
      {{"type", "function"}, {"function", {{"name", "shell"}, {"parameters", {{"type", "object"}}}}}},
  });

  // 1) Spark require_tool without forced name
  SparkPromptOptions opt_req;
  opt_req.enable_thinking = true;
  opt_req.tool_choice = "required";
  opt_req.require_tool = true;
  auto res_spark = format_spark_prompt(msgs, tools, opt_req);
  TEST_ASSERT(res_spark.ok);
  TEST_ASSERT(!res_spark.start_in_thinking);
  TEST_ASSERT(res_spark.prefilled_prefix == "<tool_call>");
  TEST_ASSERT(res_spark.text.find("</think><tool_call>") != std::string::npos);

  // Feed prefilled_prefix + simulated NPU continuation into SparkStreamParser
  std::vector<ParsedToolCall> parsed_spark;
  StreamCallbacks cb1;
  cb1.on_tool_call = [&](const ParsedToolCall& tc) { parsed_spark.push_back(tc); };
  SparkStreamParser p1(res_spark.start_in_thinking, res_spark.parse_tools, cb1);
  p1.feed(res_spark.prefilled_prefix);
  p1.feed("shell<arg_key>command</arg_key><arg_value>\"date\"</arg_value></tool_call>");
  p1.flush();
  TEST_ASSERT(parsed_spark.size() == 1);
  TEST_ASSERT(parsed_spark[0].name == "shell");
  TEST_ASSERT(parsed_spark[0].arguments_json.find("date") != std::string::npos);

  // 2) Spark require_tool WITH forced_tool_name
  SparkPromptOptions opt_named = opt_req;
  opt_named.forced_tool_name = "shell";
  auto res_spark_named = format_spark_prompt(msgs, tools, opt_named);
  TEST_ASSERT(res_spark_named.prefilled_prefix == "<tool_call>shell");

  // 2b) require_tool=false vs require_tool=true keeps system+tools prefix byte-identical
  SparkPromptOptions opt_auto = opt_req;
  opt_auto.tool_choice = "auto";
  opt_auto.require_tool = false;
  auto res_spark_auto = format_spark_prompt(msgs, tools, opt_auto);
  const std::string bot_marker = "<\xEF\xBD\x9Cstart\xE2\x96\x81of\xE2\x96\x81sentence\xEF\xBD\x9C><|Bot|>";
  const size_t pos_auto = res_spark_auto.text.rfind(bot_marker);
  const size_t pos_req = res_spark.text.rfind(bot_marker);
  TEST_ASSERT(pos_auto != std::string::npos && pos_auto == pos_req);
  TEST_ASSERT(res_spark_auto.text.substr(0, pos_auto + bot_marker.size()) ==
              res_spark.text.substr(0, pos_req + bot_marker.size()));

  std::vector<ParsedToolCall> parsed_named;
  StreamCallbacks cb2;
  cb2.on_tool_call = [&](const ParsedToolCall& tc) { parsed_named.push_back(tc); };
  SparkStreamParser p2(res_spark_named.start_in_thinking, res_spark_named.parse_tools, cb2);
  p2.feed(res_spark_named.prefilled_prefix);
  p2.feed("<arg_key>command</arg_key><arg_value>\"uptime\"</arg_value></tool_call>");
  p2.flush();
  TEST_ASSERT(parsed_named.size() == 1);
  TEST_ASSERT(parsed_named[0].name == "shell");

  // 3) ChatML require_tool with forced_tool_name
  auto res_chatml = format_chatml_prompt(msgs, tools, opt_named);
  TEST_ASSERT(res_chatml.ok);
  TEST_ASSERT(!res_chatml.start_in_thinking);
  TEST_ASSERT(res_chatml.prefilled_prefix == "<tool_call>\n{\"name\": \"shell\", \"arguments\": ");
  std::vector<ParsedToolCall> parsed_chatml;
  StreamCallbacks cb3;
  cb3.on_tool_call = [&](const ParsedToolCall& tc) { parsed_chatml.push_back(tc); };
  SparkStreamParser p3(res_chatml.start_in_thinking, res_chatml.parse_tools, cb3);
  p3.feed(res_chatml.prefilled_prefix);
  p3.feed("{\"command\": \"uname\"}}</tool_call>");
  p3.flush();
  TEST_ASSERT(parsed_chatml.size() == 1);
  TEST_ASSERT(parsed_chatml[0].name == "shell");
  TEST_ASSERT(parsed_chatml[0].arguments_json.find("uname") != std::string::npos);
}

static void test_plan_prefill_chunks() {
  using neomind_rkllm::plan_prefill_chunks;

  // 1) 0 / negative total_feed -> empty
  TEST_ASSERT(plan_prefill_chunks(0, 4096, 8).empty());
  TEST_ASSERT(plan_prefill_chunks(-5, 4096, 8).empty());

  // 2) Disabled chunking (max_chunk_tokens <= 0) or within limit -> single slice, prefill_only=false
  {
    auto s0 = plan_prefill_chunks(60000, 0, 8);
    TEST_ASSERT(s0.size() == 1);
    TEST_ASSERT(s0[0].offset == 0 && s0[0].count == 60000 && !s0[0].prefill_only);

    auto s1 = plan_prefill_chunks(4096, 4096, 8);
    TEST_ASSERT(s1.size() == 1);
    TEST_ASSERT(s1[0].offset == 0 && s1[0].count == 4096 && !s1[0].prefill_only);
  }

  // 3) Exact multiple 8192 -> 2 slices: [0..4096 prefill_only] + [4096..8192 final]
  {
    auto s = plan_prefill_chunks(8192, 4096, 8);
    TEST_ASSERT(s.size() == 2);
    TEST_ASSERT(s[0].offset == 0 && s[0].count == 4096 && s[0].prefill_only);
    TEST_ASSERT(s[1].offset == 4096 && s[1].count == 4096 && !s[1].prefill_only);
  }

  // 4) 4097 -> 4096 prefill_only + 1-token final slice
  {
    auto s = plan_prefill_chunks(4097, 4096, 8);
    TEST_ASSERT(s.size() == 2);
    TEST_ASSERT(s[0].offset == 0 && s[0].count == 4096 && s[0].prefill_only);
    TEST_ASSERT(s[1].offset == 4096 && s[1].count == 1 && !s[1].prefill_only);
  }

  // 5) Unaligned chunk size 4099 with hw_align=8 rounds step down to 4096
  {
    auto s = plan_prefill_chunks(8200, 4099, 8);
    TEST_ASSERT(s.size() == 3);
    TEST_ASSERT(s[0].offset == 0 && s[0].count == 4096 && s[0].prefill_only);
    TEST_ASSERT(s[1].offset == 4096 && s[1].count == 4096 && s[1].prefill_only);
    TEST_ASSERT(s[2].offset == 8192 && s[2].count == 8 && !s[2].prefill_only);
  }

  // 6) Full 64K (65500 tokens) -> 15 prefill_only chunks of 4096 + final slice of 4060
  {
    auto s = plan_prefill_chunks(65500, 4096, 8);
    TEST_ASSERT(s.size() == 16);
    int total = 0;
    for (size_t i = 0; i < 15; ++i) {
      TEST_ASSERT(s[i].offset == static_cast<int>(i * 4096));
      TEST_ASSERT(s[i].count == 4096);
      TEST_ASSERT(s[i].prefill_only);
      total += s[i].count;
    }
    TEST_ASSERT(s[15].offset == 61440 && s[15].count == 4060 && !s[15].prefill_only);
    TEST_ASSERT(total + s[15].count == 65500);
  }

  // 7) final_slice_keep_history regression tests
  TEST_ASSERT(final_slice_keep_history(0, false, false) == 0);
  TEST_ASSERT(final_slice_keep_history(0, false, true) == 1);
  TEST_ASSERT(final_slice_keep_history(1, false, false) == 1);
  TEST_ASSERT(final_slice_keep_history(0, true, false) == 1);
}

static void test_vision_cache() {
  const std::string a = "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQEASABIAAD/";
  std::string b = a;
  b[b.size() - 1] = 'A';  // 1-byte flip
  const std::string c = a + "x";  // length change

  const ImageCacheKey ka = hash_image_key(a.data(), a.size());
  const ImageCacheKey ka2 = hash_image_key(a.data(), a.size());
  const ImageCacheKey kb = hash_image_key(b.data(), b.size());
  const ImageCacheKey kc = hash_image_key(c.data(), c.size());
  TEST_ASSERT(!ka.empty());
  TEST_ASSERT(ka == ka2);
  TEST_ASSERT(!(ka == kb));
  TEST_ASSERT(!(ka == kc));
  TEST_ASSERT(hash_image_key(nullptr, 0).empty());

  VisionEmbedCache cache;
  // Disabled when max_bytes == 0.
  cache.configure(0, 4);
  std::vector<uint16_t> e1(4, 11), e2(4, 22), e3(4, 33), e4(4, 44), big(16, 99), out;
  cache.put(ka, e1);
  TEST_ASSERT(!cache.get(ka, out));
  TEST_ASSERT(cache.size() == 0);
  TEST_ASSERT(cache.hits() == 0);

  // Byte budget holds 2 entries of 8 bytes each (16 bytes total), entry cap 3.
  cache.configure(16, 3);
  cache.put(ka, e1);
  cache.put(kb, e2);
  TEST_ASSERT(cache.size() == 2);
  TEST_ASSERT(cache.total_bytes() == 16);

  // Oversized single entry is ignored without evicting existing entries.
  cache.put(kc, big);
  TEST_ASSERT(cache.size() == 2);
  TEST_ASSERT(cache.total_bytes() == 16);

  // Access ka to promote it to MRU; inserting kc should evict kb (LRU).
  TEST_ASSERT(cache.get(ka, out) && out == e1);
  TEST_ASSERT(cache.hits() == 1);
  cache.put(kc, e3);
  TEST_ASSERT(cache.size() == 2);
  TEST_ASSERT(cache.get(ka, out) && out == e1);
  TEST_ASSERT(cache.hits() == 2);
  TEST_ASSERT(!cache.get(kb, out));
  TEST_ASSERT(cache.get(kc, out) && out == e3);
  TEST_ASSERT(cache.hits() == 3);

  // Entry-cap eviction with generous byte budget.
  cache.configure(1024, 2);
  const std::string d = a + "yy";
  const ImageCacheKey kd = hash_image_key(d.data(), d.size());
  cache.put(kd, e4);
  TEST_ASSERT(cache.size() == 2);
  TEST_ASSERT(!cache.get(ka, out));
  TEST_ASSERT(cache.get(kc, out) && out == e3);
  TEST_ASSERT(cache.get(kd, out) && out == e4);
  cache.clear();
  TEST_ASSERT(cache.size() == 0);
  TEST_ASSERT(cache.total_bytes() == 0);
}

static void reference_resize_rgb_bilinear(
    const uint8_t* src, int sw, int sh, uint8_t* dst, int dw, int dh) {
  if (sw == dw && sh == dh) {
    std::memcpy(dst, src, static_cast<size_t>(dw) * static_cast<size_t>(dh) * 3u);
    return;
  }
  const float sx_scale = static_cast<float>(sw) / static_cast<float>(dw);
  const float sy_scale = static_cast<float>(sh) / static_cast<float>(dh);
  const float max_sx = static_cast<float>(sw - 1);
  const float max_sy = static_cast<float>(sh - 1);
  const size_t src_row_stride = static_cast<size_t>(sw) * 3u;
  for (int dy = 0; dy < dh; ++dy) {
    float fy = std::clamp((static_cast<float>(dy) + 0.5f) * sy_scale - 0.5f, 0.0f, max_sy);
    int y0 = static_cast<int>(fy);
    int y1 = (y0 + 1 < sh) ? (y0 + 1) : (sh - 1);
    int wy = std::clamp(static_cast<int>((fy - static_cast<float>(y0)) * 2048.0f + 0.5f), 0, 2048);
    int inv_wy = 2048 - wy;
    const uint8_t* row0 = src + static_cast<size_t>(y0) * src_row_stride;
    const uint8_t* row1 = src + static_cast<size_t>(y1) * src_row_stride;
    uint8_t* out_row = dst + static_cast<size_t>(dy) * static_cast<size_t>(dw) * 3u;
    for (int dx = 0; dx < dw; ++dx) {
      float fx = std::clamp((static_cast<float>(dx) + 0.5f) * sx_scale - 0.5f, 0.0f, max_sx);
      int x0 = static_cast<int>(fx);
      int x1 = (x0 + 1 < sw) ? (x0 + 1) : (sw - 1);
      int wx = std::clamp(static_cast<int>((fx - static_cast<float>(x0)) * 2048.0f + 0.5f), 0, 2048);
      int inv_wx = 2048 - wx;
      const uint8_t* p00 = row0 + x0 * 3;
      const uint8_t* p01 = row0 + x1 * 3;
      const uint8_t* p10 = row1 + x0 * 3;
      const uint8_t* p11 = row1 + x1 * 3;
      uint8_t* out = out_row + static_cast<size_t>(dx) * 3u;
      for (int c = 0; c < 3; ++c) {
        const int top = static_cast<int>(p00[c]) * inv_wx + static_cast<int>(p01[c]) * wx;
        const int bot = static_cast<int>(p10[c]) * inv_wx + static_cast<int>(p11[c]) * wx;
        const int val = (top * inv_wy + bot * wy + (1 << 21)) >> 22;
        out[c] = static_cast<uint8_t>(std::clamp(val, 0, 255));
      }
    }
  }
}

static void test_resize_rgb_bilinear_mt() {
  struct Case { int sw, sh, dw, dh; };
  const Case cases[] = {
      {800, 600, 448, 448},
      {1920, 1080, 448, 448},
      {100, 75, 448, 448},
      {32, 32, 16, 16},
  };
  for (const auto& cs : cases) {
    std::vector<uint8_t> src(static_cast<size_t>(cs.sw) * static_cast<size_t>(cs.sh) * 3u);
    for (size_t i = 0; i < src.size(); ++i) {
      src[i] = static_cast<uint8_t>((i * 37u + (i >> 3) * 13u) & 0xFFu);
    }
    std::vector<uint8_t> got(static_cast<size_t>(cs.dw) * static_cast<size_t>(cs.dh) * 3u, 0);
    std::vector<uint8_t> ref(static_cast<size_t>(cs.dw) * static_cast<size_t>(cs.dh) * 3u, 0);
    resize_rgb_bilinear(src.data(), cs.sw, cs.sh, got.data(), cs.dw, cs.dh);
    reference_resize_rgb_bilinear(src.data(), cs.sw, cs.sh, ref.data(), cs.dw, cs.dh);
    TEST_ASSERT(got == ref);
  }
}

static void test_native_npu_lock() {
  char tmpl[] = "/tmp/neomind-npu-lock-test-XXXXXX";
  int tmp_fd = ::mkstemp(tmpl);
  TEST_ASSERT(tmp_fd >= 0);
  ::close(tmp_fd);
  const std::string path(tmpl);

  int fd1 = open_npu_lock_file(path);
  int fd2 = open_npu_lock_file(path);
  TEST_ASSERT(fd1 >= 0 && fd2 >= 0);

  // Disabled mode is always an instant no-op even when fd1 holds the lock.
  {
    ScopedNpuLock hold(fd1, true);
    TEST_ASSERT(hold.acquired() && !hold.aborted());
    ScopedNpuLock disabled(fd2, false);
    TEST_ASSERT(disabled.acquired() && !disabled.aborted());
    ScopedNpuLock aborted(fd2, true, []() { return true; });
    TEST_ASSERT(!aborted.acquired() && aborted.aborted());
  }

  // Waiter blocks cleanly until background holder releases the lock.
  std::atomic<bool> holder_locked{false};
  std::thread holder([&]() {
    ScopedNpuLock hold(fd1, true);
    TEST_ASSERT(hold.acquired());
    holder_locked.store(true, std::memory_order_release);
    std::this_thread::sleep_for(std::chrono::milliseconds(60));
  });
  while (!holder_locked.load(std::memory_order_acquire)) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  const auto t0 = std::chrono::steady_clock::now();
  {
    ScopedNpuLock waiter(fd2, true);
    const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                std::chrono::steady_clock::now() - t0)
                                .count();
    TEST_ASSERT(waiter.acquired() && !waiter.aborted());
    TEST_ASSERT(elapsed_ms >= 35);
  }
  holder.join();

  ::close(fd1);
  ::close(fd2);
  ::unlink(path.c_str());
}

static void test_dmc_booster() {
  // 1. Mode parsing & snapping.
  const std::vector<int64_t> freqs = {540000000, 1320000000, 1968000000, 2736000000};
  TEST_ASSERT(parse_dmc_boost_target("auto", freqs, 2736000000) == 2736000000);
  TEST_ASSERT(parse_dmc_boost_target("max", freqs, 2736000000) == 2736000000);
  TEST_ASSERT(parse_dmc_boost_target("on", freqs, 2736000000) == 2736000000);
  TEST_ASSERT(parse_dmc_boost_target("balanced", freqs, 2736000000) == 1968000000);
  TEST_ASSERT(parse_dmc_boost_target("off", freqs, 2736000000) == 0);
  TEST_ASSERT(parse_dmc_boost_target("0", freqs, 2736000000) == 0);
  TEST_ASSERT(parse_dmc_boost_target("1900", freqs, 2736000000) == 1968000000);
  TEST_ASSERT(parse_dmc_boost_target("3000", freqs, 2736000000) == 2736000000);
  TEST_ASSERT(parse_dmc_boost_target("1968000000", freqs, 2736000000) == 1968000000);
  TEST_ASSERT(parse_dmc_boost_target("auto", freqs, 1968000000) == 1968000000);

  // 2. Fail-open on missing sysfs dir.
  {
    DmcBooster missing;
    DmcBoostConfig bad;
    bad.sysfs_dir = "/tmp/neomind-nonexistent-dmc-dir-xyz";
    bad.lease_dir = "/tmp/neomind-nonexistent-dmc-lease-xyz";
    TEST_ASSERT(!missing.init(bad));
    TEST_ASSERT(!missing.enabled());
    ScopedDmcBoost g(missing);
    TEST_ASSERT(!missing.is_boosted());
  }

  // Create fake sysfs / thermal / lease hierarchy in /tmp.
  const std::string root = "/tmp/neomind-dmc-test-" + std::to_string(static_cast<long long>(::getpid()));
  const std::string sysfs = root + "/dmc";
  const std::string therm = root + "/thermal";
  const std::string tz0 = therm + "/thermal_zone0";
  const std::string lease = root + "/lease";
  TEST_ASSERT(std::system(("rm -rf " + root + " && mkdir -p " + sysfs + " " + tz0 + " " + lease).c_str()) == 0);
  auto create_fake = [](const std::string& p, const std::string& content) {
    FILE* f = std::fopen(p.c_str(), "wb");
    TEST_ASSERT(f != nullptr);
    std::string s = content + "\n";
    TEST_ASSERT(std::fwrite(s.data(), 1, s.size(), f) == s.size());
    std::fclose(f);
  };
  create_fake(sysfs + "/available_frequencies", "540000000 1320000000 1968000000 2736000000");
  create_fake(sysfs + "/max_freq", "2736000000");
  create_fake(sysfs + "/min_freq", "540000000");
  create_fake(tz0 + "/temp", "48000");

  auto read_min = [&]() {
    int64_t v = 0;
    TEST_ASSERT(dmc_read_i64_file(sysfs + "/min_freq", v));
    return v;
  };

  // 3. Lifecycle: idle untouched -> boost -> hold -> auto-restore -> re-boost.
  {
    DmcBooster b;
    DmcBoostConfig cfg;
    cfg.mode = "auto";
    cfg.hold_ms = 120;
    cfg.sysfs_dir = sysfs;
    cfg.thermal_dir = therm;
    cfg.lease_dir = lease;
    TEST_ASSERT(b.init(cfg));
    TEST_ASSERT(b.enabled() && b.target_mhz() == 2736 && !b.is_boosted());
    TEST_ASSERT(read_min() == 540000000);
    {
      ScopedDmcBoost g(b);
      TEST_ASSERT(b.is_boosted());
      TEST_ASSERT(read_min() == 2736000000);
      TEST_ASSERT(b.activations() == 1);
    }
    // Still boosted immediately after release (within hold window).
    TEST_ASSERT(b.is_boosted());
    TEST_ASSERT(read_min() == 2736000000);
    std::this_thread::sleep_for(std::chrono::milliseconds(220));
    TEST_ASSERT(!b.is_boosted());
    TEST_ASSERT(read_min() == 540000000);

    // Re-acquire boosts again (activations == 2), shutdown mid-hold restores immediately.
    {
      ScopedDmcBoost g(b);
      TEST_ASSERT(read_min() == 2736000000);
      TEST_ASSERT(b.activations() == 2);
    }
    b.shutdown();
    TEST_ASSERT(!b.is_boosted());
    TEST_ASSERT(read_min() == 540000000);
  }

  // 4. Thermal guard with hysteresis.
  {
    DmcBooster b;
    DmcBoostConfig cfg;
    cfg.mode = "auto";
    cfg.hold_ms = 0;
    cfg.sysfs_dir = sysfs;
    cfg.thermal_dir = therm;
    cfg.lease_dir = lease;
    TEST_ASSERT(b.init(cfg));
    TEST_ASSERT(dmc_write_i64_file(tz0 + "/temp", 82000));
    {
      ScopedDmcBoost g(b);
      TEST_ASSERT(!b.is_boosted());
      TEST_ASSERT(read_min() == 540000000);
    }
    // Still throttled at 77 C (above 75 C resume threshold).
    TEST_ASSERT(dmc_write_i64_file(tz0 + "/temp", 77000));
    {
      ScopedDmcBoost g(b);
      TEST_ASSERT(!b.is_boosted());
      TEST_ASSERT(read_min() == 540000000);
    }
    // Resumes below 75 C.
    TEST_ASSERT(dmc_write_i64_file(tz0 + "/temp", 74000));
    {
      ScopedDmcBoost g(b);
      TEST_ASSERT(b.is_boosted());
      TEST_ASSERT(read_min() == 2736000000);
    }
    TEST_ASSERT(read_min() == 540000000);
    b.shutdown();
  }

  // 5. Multi-instance lease safety + dead orphan lease reaping.
  {
    // Plant an unlocked orphan lease file simulating a crashed process.
    const std::string orphan = lease + "/lease.999999.1";
    create_fake(orphan, "2736000000");

    DmcBooster a, b;
    DmcBoostConfig ca, cb;
    ca.mode = "auto";
    ca.hold_ms = 0;
    ca.sysfs_dir = sysfs;
    ca.thermal_dir = therm;
    ca.lease_dir = lease;
    cb = ca;
    cb.mode = "balanced";
    TEST_ASSERT(a.init(ca));
    TEST_ASSERT(b.init(cb));
    TEST_ASSERT(a.target_mhz() == 2736 && b.target_mhz() == 1968);

    a.acquire();
    TEST_ASSERT(read_min() == 2736000000);
    TEST_ASSERT(::access(orphan.c_str(), F_OK) != 0);  // orphan reaped
    b.acquire();
    TEST_ASSERT(read_min() == 2736000000);
    a.release();
    TEST_ASSERT(read_min() == 1968000000);  // steps down to B, does not stomp to 540
    b.release();
    TEST_ASSERT(read_min() == 540000000);   // all released -> baseline restored
    a.shutdown();
    b.shutdown();
  }

  // 6. Crash recovery in balanced mode (target < max_freq_hz_): baseline preserved & restored.
  {
    create_fake(sysfs + "/min_freq", "1968000000");
    create_fake(lease + "/baseline", "540000000");
    create_fake(lease + "/lease.888888.1", "1968000000");

    DmcBooster b;
    DmcBoostConfig cfg;
    cfg.mode = "balanced";
    cfg.hold_ms = 0;
    cfg.sysfs_dir = sysfs;
    cfg.thermal_dir = therm;
    cfg.lease_dir = lease;
    TEST_ASSERT(b.init(cfg));
    b.acquire();
    TEST_ASSERT(b.is_boosted());
    TEST_ASSERT(read_min() == 1968000000);
    b.release();
    TEST_ASSERT(read_min() == 540000000);
    b.shutdown();
  }

  (void)std::system(("rm -rf " + root).c_str());
}

int main() {
  test_spark_prompt();
  test_chatml_prompt_and_image_helpers();
  test_llama_multimodal_variants_and_json_mode();
  test_stream_parser_and_utf8();
  test_stream_parser_stop_and_inline_thinking();
  test_sampler_thinking_budget();
  test_kv_planner();
  test_plan_prefill_chunks();
  test_reasoning_cache_and_prompt_overrides();
  test_detect_rep_loop();
  test_sampler_large_vocab_paths();
  test_sampler_reset_and_streaming_topk();
  test_require_tool_prefilled_prefix_and_parser();
  test_vision_cache();
  test_resize_rgb_bilinear_mt();
  test_native_npu_lock();
  test_dmc_booster();
  std::printf("All clean-room neomind-rkllm-server component unit tests PASSED.\n");
  return 0;
}
