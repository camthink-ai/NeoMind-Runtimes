// Copyright (c) 2026 CamThink. All rights reserved.
// Licensed under the CamThink NeoMind RKNN3 Runtime License (see LICENSE).
// Commercial use on non-CamThink hardware requires written authorization from CamThink.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace neomind_rkllm {

enum class KvMatchKind {
  Cold = 0,
  Tail = 1,
  Rewind = 2,
  Uncached = 3,
};

struct KvPlan {
  KvMatchKind kind = KvMatchKind::Cold;
  size_t lcp_tokens = 0;
  size_t reused_tokens = 0;
  size_t feed_offset = 0;
  bool need_clear_all = true;
  bool need_keep_n = false;
  uint32_t keep_n_tokens = 0;
  int keep_history = 1;
};

// Pure token-LCP KV cache planner.
// Computes whether the new token sequence can continue from the tail of `resident_tokens`,
// rewind to a quantized checkpoint boundary (`ckpt_interval`), or must cold-start.
inline KvPlan plan_kv_prefix(
    const std::vector<int32_t>& resident_tokens,
    bool resident_valid,
    size_t ckpt_hi,
    const std::vector<int32_t>& prompt_tokens,
    bool kv_enable,
    bool cache_prompt,
    size_t ckpt_interval,
    size_t min_rewind_tokens = 0,
    size_t direct_rewind_align = 0,
    size_t ckpt_start = 0,
    size_t ckpt_count = 0,
    bool ckpt_tail_overwrite = false) {
  KvPlan plan;
  if (prompt_tokens.empty()) {
    return plan;
  }

  if (!kv_enable || !cache_prompt) {
    plan.kind = KvMatchKind::Uncached;
    plan.need_clear_all = true;
    plan.keep_history = 0;
    return plan;
  }

  if (!resident_valid || resident_tokens.empty()) {
    plan.kind = KvMatchKind::Cold;
    plan.need_clear_all = true;
    plan.keep_history = 1;
    return plan;
  }

  size_t max_cmp = std::min(resident_tokens.size(), prompt_tokens.size());
  size_t lcp = 0;
  while (lcp < max_cmp && resident_tokens[lcp] == prompt_tokens[lcp]) {
    ++lcp;
  }
  // Always leave at least 1 token to evaluate so logits exist for the first decode step.
  if (lcp >= prompt_tokens.size()) {
    lcp = prompt_tokens.size() - 1;
  }
  plan.lcp_tokens = lcp;
  if (lcp == 0) {
    plan.kind = KvMatchKind::Cold;
    plan.need_clear_all = true;
    plan.keep_history = 1;
    return plan;
  }

  // Exact tail continuation: NPU KV holds all `resident_tokens`, and `prompt_tokens`
  // begins with all of `resident_tokens`.
  if (lcp == resident_tokens.size()) {
    plan.kind = KvMatchKind::Tail;
    plan.reused_tokens = lcp;
    plan.feed_offset = lcp;
    plan.need_clear_all = false;
    plan.need_keep_n = false;
    plan.keep_history = 1;
    return plan;
  }

  // Checkpoint rewind: truncate NPU KV to highest valid saved checkpoint <= min(lcp, ckpt_hi).
  if (ckpt_interval > 0) {
    size_t usable = std::min(lcp, ckpt_hi);
    size_t keep = 0;
    if (ckpt_tail_overwrite && ckpt_count > 0) {
      const size_t fixed_slots = ckpt_count - 1;
      const size_t tail_threshold = ckpt_start + ckpt_count * ckpt_interval;
      if (ckpt_hi >= tail_threshold) {
        size_t tail_pos = ckpt_start + ((ckpt_hi - ckpt_start) / ckpt_interval) * ckpt_interval;
        if (tail_pos <= lcp) {
          keep = tail_pos;
        }
      }
      if (keep == 0 && fixed_slots > 0 && usable >= ckpt_start + ckpt_interval) {
        size_t fixed_idx = std::min((usable - ckpt_start) / ckpt_interval, fixed_slots);
        if (fixed_idx > 0) {
          keep = ckpt_start + fixed_idx * ckpt_interval;
        }
      }
    } else if (usable >= ckpt_start + ckpt_interval) {
      size_t idx = (usable - ckpt_start) / ckpt_interval;
      if (ckpt_count > 0 && idx > ckpt_count) {
        idx = ckpt_count;
      }
      if (idx > 0) {
        keep = ckpt_start + idx * ckpt_interval;
      }
    }
    size_t floor_tokens = std::max(ckpt_interval, min_rewind_tokens);
    if (keep >= floor_tokens && keep < prompt_tokens.size()) {
      plan.kind = KvMatchKind::Rewind;
      plan.reused_tokens = keep;
      plan.feed_offset = keep;
      plan.need_clear_all = false;
      plan.need_keep_n = true;
      plan.keep_n_tokens = static_cast<uint32_t>(keep);
      plan.keep_history = 1;
      return plan;
    }
  } else if (direct_rewind_align > 0) {
    size_t keep = (lcp / direct_rewind_align) * direct_rewind_align;
    size_t floor_tokens = std::max(direct_rewind_align, min_rewind_tokens);
    if (keep >= floor_tokens && keep < prompt_tokens.size()) {
      plan.kind = KvMatchKind::Rewind;
      plan.reused_tokens = keep;
      plan.feed_offset = keep;
      plan.need_clear_all = false;
      plan.need_keep_n = true;
      plan.keep_n_tokens = static_cast<uint32_t>(keep);
      plan.keep_history = 1;
      return plan;
    }
  }

  plan.kind = KvMatchKind::Cold;
  plan.need_clear_all = true;
  plan.keep_history = 1;
  return plan;
}

inline const char* kv_match_kind_str(KvMatchKind k) {
  switch (k) {
    case KvMatchKind::Cold: return "cold";
    case KvMatchKind::Tail: return "tail";
    case KvMatchKind::Rewind: return "rewind";
    case KvMatchKind::Uncached: return "uncached";
  }
  return "unknown";
}

struct PrefillSlice {
  int offset = 0;
  int count = 0;
  bool prefill_only = false;
};

// Final slice of a multi-chunk prefill MUST pass keep_history=1 so the RKNN3
// session retains the KV cache populated by earlier prefill_only chunks even
// when the request itself is uncached (plan_keep_history == 0).
inline int final_slice_keep_history(
    int plan_keep_history,
    bool can_phase2_close,
    bool has_prior_prefill_chunks) {
  return (plan_keep_history != 0 || can_phase2_close || has_prior_prefill_chunks) ? 1 : 0;
}

inline std::vector<PrefillSlice> plan_prefill_chunks(
    int total_feed,
    int max_chunk_tokens,
    int hw_align) {
  std::vector<PrefillSlice> out;
  if (total_feed <= 0) {
    return out;
  }
  if (max_chunk_tokens <= 0 || total_feed <= max_chunk_tokens) {
    out.push_back({0, total_feed, false});
    return out;
  }
  int step = max_chunk_tokens;
  if (hw_align > 1) {
    step = (step / hw_align) * hw_align;
    if (step < hw_align) {
      step = hw_align;
    }
  }
  if (total_feed <= step) {
    out.push_back({0, total_feed, false});
    return out;
  }
  int off = 0;
  while (total_feed - off > step) {
    out.push_back({off, step, true});
    off += step;
  }
  out.push_back({off, total_feed - off, false});
  return out;
}

}  // namespace neomind_rkllm
