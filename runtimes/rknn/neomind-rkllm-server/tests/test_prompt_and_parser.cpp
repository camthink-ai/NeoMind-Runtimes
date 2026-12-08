// Copyright (c) 2026 CamThink. All rights reserved.
// Licensed under the CamThink NeoMind RKNN3 Runtime License (see LICENSE).
// Commercial use on non-CamThink hardware requires written authorization from CamThink.
#include <cstdio>
#include <cstdlib>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

#include "chat_prompt.h"
#include "rep_guard.h"
#include "stream_parser.h"

#define TEST_ASSERT(cond)                                                              \
  do {                                                                                 \
    if (!(cond)) {                                                                     \
      std::fprintf(stderr, "Assertion failed: %s (%s:%d)\n", #cond, __FILE__, __LINE__); \
      std::abort();                                                                    \
    }                                                                                  \
  } while (0)

using namespace neomind_rkllm;

int main() {
  nlohmann::json msgs = nlohmann::json::array({
      {{"role", "user"}, {"content", "check system"}},
  });
  nlohmann::json tools = nlohmann::json::array({
      {{"type", "function"}, {"function", {{"name", "shell"}, {"parameters", {{"type", "object"}}}}}},
  });

  // 1) Spark require_tool without forced name closes thinking and prefills <tool_call>
  SparkPromptOptions opt_req;
  opt_req.enable_thinking = true;
  opt_req.tool_choice = "required";
  opt_req.require_tool = true;
  auto res_spark = format_spark_prompt(msgs, tools, opt_req);
  TEST_ASSERT(res_spark.ok);
  TEST_ASSERT(!res_spark.start_in_thinking);
  TEST_ASSERT(res_spark.prefilled_prefix == "<tool_call>");
  TEST_ASSERT(res_spark.text.find("</think><tool_call>") != std::string::npos);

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

  // 2) Spark require_tool WITH forced_tool_name prefills <tool_call><name>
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

  // 3) ChatML require_tool with forced_tool_name prefills JSON tool call header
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

  // 4) Phase-2 loop/length guardrails (rep_guard.h)
  {
    // 4a. Short exact loop (period=3 x 8)
    std::vector<int32_t> short_loop;
    for (int r = 0; r < 8; ++r) {
      short_loop.push_back(101);
      short_loop.push_back(202);
      short_loop.push_back(303);
    }
    TEST_ASSERT(detect_rep_loop(short_loop, 0));

    // 4b. Long-period exact loop (period=80 x 3)
    std::vector<int32_t> long_loop;
    for (int r = 0; r < 3; ++r) {
      for (int i = 0; i < 80; ++i) {
        long_loop.push_back(1000 + i);
      }
    }
    TEST_ASSERT(detect_rep_loop(long_loop, 0));

    // 4c. Drifting / numbered loop over 320 tokens (counter changes every 24 tokens)
    std::vector<int32_t> drift_loop;
    for (int r = 0; r < 14; ++r) {
      for (int i = 0; i < 23; ++i) {
        drift_loop.push_back(500 + i);
      }
      drift_loop.push_back(9000 + r);
    }
    TEST_ASSERT(drift_loop.size() >= 320);
    TEST_ASSERT(detect_rep_loop(drift_loop, 0));

    // 4d. Legitimate multi-widget JSON/structured output (shared short keys, distinct fields/values)
    std::vector<int32_t> multi_widget;
    for (int w = 0; w < 18; ++w) {
      // Shared 4-token key boilerplate, then 16 unique tokens per widget (20 * 18 = 360 tokens)
      multi_widget.push_back(42);
      multi_widget.push_back(43);
      multi_widget.push_back(44);
      multi_widget.push_back(45);
      for (int j = 0; j < 16; ++j) {
        multi_widget.push_back(20000 + w * 100 + j);
      }
    }
    TEST_ASSERT(multi_widget.size() == 360);
    TEST_ASSERT(!detect_rep_loop(multi_widget, 0));

    // 4e. Phase-2 token caps
    TEST_ASSERT(phase2_max_tokens_cap(7164, 50000, true) == 2048);
    TEST_ASSERT(phase2_max_tokens_cap(7164, 50000, false) == 3072);
    TEST_ASSERT(phase2_max_tokens_cap(512, 50000, true) == 512);
    TEST_ASSERT(phase2_max_tokens_cap(-5, 50000, true) == 0);
  }

  std::printf("neomind-rkllm-server require_tool prefilled prefix tests PASSED.\n");
  return 0;
}
