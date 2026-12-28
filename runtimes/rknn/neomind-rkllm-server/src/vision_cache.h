// Copyright (c) 2026 CamThink. All rights reserved.
// Licensed under the CamThink NeoMind RKNN3 Runtime License (see LICENSE).
// Commercial use on non-CamThink hardware requires written authorization from CamThink.
#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <utility>
#include <vector>

namespace neomind_rkllm {

struct ImageCacheKey {
  uint64_t h1 = 0;
  uint64_t h2 = 0;
  size_t len = 0;

  bool operator==(const ImageCacheKey& o) const {
    return h1 == o.h1 && h2 == o.h2 && len == o.len;
  }

  bool empty() const { return len == 0; }
};

inline ImageCacheKey hash_image_key(const void* data, size_t len) {
  ImageCacheKey k;
  if (!data || len == 0) {
    return k;
  }
  const auto* p = static_cast<const uint8_t*>(data);
  uint64_t h1 = 14695981039346656037ULL;
  uint64_t h2 = 0x9e3779b97f4a7c15ULL ^ static_cast<uint64_t>(len);
  for (size_t i = 0; i < len; ++i) {
    const uint64_t b = static_cast<uint64_t>(p[i]);
    h1 ^= b;
    h1 *= 1099511628211ULL;
    h2 ^= b + (h2 << 6) + (h2 >> 2);
    h2 *= 0xbf58476d1ce4e5b9ULL;
  }
  h2 ^= h2 >> 30;
  k.h1 = h1;
  k.h2 = h2;
  k.len = len;
  return k;
}

class VisionEmbedCache {
 public:
  void configure(size_t max_bytes, size_t max_entries = 16) {
    std::lock_guard<std::mutex> lk(mu_);
    max_bytes_ = max_bytes;
    max_entries_ = max_entries;
    if (max_bytes_ == 0 || max_entries_ == 0) {
      entries_.clear();
      total_bytes_ = 0;
      return;
    }
    while (!entries_.empty() &&
           (total_bytes_ > max_bytes_ || entries_.size() > max_entries_)) {
      total_bytes_ -= entry_bytes(entries_.back().embeds);
      entries_.pop_back();
    }
  }

  bool get(const ImageCacheKey& key, std::vector<uint16_t>& out) const {
    if (key.empty()) {
      return false;
    }
    std::lock_guard<std::mutex> lk(mu_);
    if (max_bytes_ == 0 || max_entries_ == 0) {
      return false;
    }
    for (size_t i = 0; i < entries_.size(); ++i) {
      if (entries_[i].key == key) {
        Entry e = std::move(entries_[i]);
        entries_.erase(entries_.begin() + static_cast<ptrdiff_t>(i));
        out = e.embeds;
        entries_.push_front(std::move(e));
        ++hits_;
        return true;
      }
    }
    return false;
  }

  void put(const ImageCacheKey& key, const std::vector<uint16_t>& embeds) {
    if (key.empty() || embeds.empty()) {
      return;
    }
    const size_t bytes = entry_bytes(embeds);
    std::lock_guard<std::mutex> lk(mu_);
    if (max_bytes_ == 0 || max_entries_ == 0 || bytes > max_bytes_) {
      return;
    }
    for (size_t i = 0; i < entries_.size(); ++i) {
      if (entries_[i].key == key) {
        total_bytes_ -= entry_bytes(entries_[i].embeds);
        entries_.erase(entries_.begin() + static_cast<ptrdiff_t>(i));
        break;
      }
    }
    while (!entries_.empty() &&
           (total_bytes_ + bytes > max_bytes_ || entries_.size() >= max_entries_)) {
      total_bytes_ -= entry_bytes(entries_.back().embeds);
      entries_.pop_back();
    }
    entries_.push_front(Entry{key, embeds});
    total_bytes_ += bytes;
  }

  void clear() {
    std::lock_guard<std::mutex> lk(mu_);
    entries_.clear();
    total_bytes_ = 0;
  }

  uint64_t hits() const {
    std::lock_guard<std::mutex> lk(mu_);
    return hits_;
  }

  size_t size() const {
    std::lock_guard<std::mutex> lk(mu_);
    return entries_.size();
  }

  size_t total_bytes() const {
    std::lock_guard<std::mutex> lk(mu_);
    return total_bytes_;
  }

 private:
  struct Entry {
    ImageCacheKey key;
    std::vector<uint16_t> embeds;
  };

  static size_t entry_bytes(const std::vector<uint16_t>& v) {
    return v.size() * sizeof(uint16_t);
  }

  mutable std::mutex mu_;
  mutable std::deque<Entry> entries_;
  size_t max_bytes_ = 0;
  size_t max_entries_ = 0;
  size_t total_bytes_ = 0;
  mutable uint64_t hits_ = 0;
};

}  // namespace neomind_rkllm
