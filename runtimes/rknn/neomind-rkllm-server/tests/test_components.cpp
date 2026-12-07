// Copyright (c) 2026 CamThink. All rights reserved.
// Licensed under the CamThink NeoMind RKNN3 Runtime License (see LICENSE).
// Commercial use on non-CamThink hardware requires written authorization from CamThink.
#include <cstdio>
#include <cstdlib>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

#define TEST_ASSERT(cond)                                                              \
  do {                                                                                 \
    if (!(cond)) {                                                                     \
      std::fprintf(stderr, "Assertion failed: %s (%s:%d)\n", #cond, __FILE__, __LINE__); \
      std::abort();                                                                    \
    }                                                                                  \
  } while (0)

#include "kv_planner.h"
#include "rep_guard.h"
#include "sampler.h"
#include "chat_prompt.h"
#include "stream_parser.h"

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

int main() {
  test_spark_prompt();
  test_chatml_prompt_and_image_helpers();
  test_llama_multimodal_variants_and_json_mode();
  test_stream_parser_and_utf8();
  test_stream_parser_stop_and_inline_thinking();
  test_sampler_thinking_budget();
  test_kv_planner();
  test_detect_rep_loop();
  test_sampler_large_vocab_paths();
  test_sampler_reset_and_streaming_topk();
  test_require_tool_prefilled_prefix_and_parser();
  std::printf("All clean-room neomind-rkllm-server component unit tests PASSED.\n");
  return 0;
}
