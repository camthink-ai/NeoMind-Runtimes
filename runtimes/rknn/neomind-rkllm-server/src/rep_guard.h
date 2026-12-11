// Copyright (c) 2026 CamThink. All rights reserved.
// Licensed under the CamThink NeoMind RKNN3 Runtime License (see LICENSE).
// Commercial use on non-CamThink hardware requires written authorization from CamThink.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace neomind_rkllm {

// Lightweight tail repetition-loop detector for device-side sampling mode.
// Operates strictly on generated token IDs inside cb_result without reading logits.
inline bool detect_rep_loop(
    const std::vector<int32_t>& tokens,
    size_t start_idx,
    bool check_diversity = true) {
  const size_t len = (tokens.size() > start_idx) ? (tokens.size() - start_idx) : 0;
  if (len < 16) {
    return false;
  }
  const size_t n = tokens.size();
  // 1) Exact periodic tail check: periods 1..48 (strict min_reps) + long periods 49..160 (3x)
  for (int period = 1; period <= 160; ++period) {
    const size_t p = static_cast<size_t>(period);
    if (p >= len || tokens[n - 1] != tokens[n - 1 - p]) {
      continue;
    }
    const int min_reps = (period == 1)    ? 16
                         : (period <= 4)  ? 8
                         : (period <= 16) ? 5
                         : (period <= 48) ? 4
                                          : 3;
    const size_t need = static_cast<size_t>(period) * static_cast<size_t>(min_reps);
    if (need > len) {
      continue;
    }
    bool match = true;
    const size_t tail_start = n - static_cast<size_t>(period);
    for (int rep = 1; rep < min_reps; ++rep) {
      const size_t prev_start = n - static_cast<size_t>(rep + 1) * static_cast<size_t>(period);
      for (int i = 0; i < period; ++i) {
        if (tokens[prev_start + static_cast<size_t>(i)] !=
            tokens[tail_start + static_cast<size_t>(i)]) {
          match = false;
          break;
        }
      }
      if (!match) {
        break;
      }
    }
    if (match) {
      return true;
    }
  }
  // 2) Sliding-window 8-gram diversity guard (catches drifting / numbered loops
  //    that evade exact period checks without triggering on multi-widget JSON).
  constexpr size_t kMinLenForDiversity = 320;
  constexpr size_t kWindow = 256;
  constexpr size_t kNgram = 8;
  constexpr size_t kNumHashes = kWindow - kNgram + 1;  // 249
  constexpr size_t kMaxDistinctForLoop = 124;          // <=50% unique 8-grams (>=50% duplication)
  if (check_diversity && len >= kMinLenForDiversity) {
    const size_t win_start = n - kWindow;
    std::array<uint64_t, kNumHashes> hashes{};
    for (size_t off = 0; off < kNumHashes; ++off) {
      uint64_t h = 14695981039346656037ULL;
      for (size_t k = 0; k < kNgram; ++k) {
        const uint64_t tok = static_cast<uint64_t>(static_cast<uint32_t>(tokens[win_start + off + k]));
        h ^= tok + 0x9e3779b97f4a7c15ULL;
        h *= 1099511628211ULL;
      }
      hashes[off] = h;
    }
    std::sort(hashes.begin(), hashes.end());
    const size_t distinct =
        static_cast<size_t>(std::unique(hashes.begin(), hashes.end()) - hashes.begin());
    if (distinct <= kMaxDistinctForLoop) {
      return true;
    }
  }
  return false;
}

// Bound Phase-2 post-forceclose token budget so runaway 1.7B loops cannot burn
// the full 8192-token envelope after </think> injection.
inline int phase2_max_tokens_cap(int rem_new, int rem_ctx, bool parse_tools) {
  int cap = std::min(rem_new, rem_ctx);
  const int limit = parse_tools ? 2048 : 3072;
  if (cap > limit) {
    cap = limit;
  }
  return cap > 0 ? cap : 0;
}

}  // namespace neomind_rkllm
