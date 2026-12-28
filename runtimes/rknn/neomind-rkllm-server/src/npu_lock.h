// Copyright (c) 2026 CamThink. All rights reserved.
// Licensed under the CamThink NeoMind RKNN3 Runtime License (see LICENSE).
// Commercial use on non-CamThink hardware requires written authorization from CamThink.
#pragma once

#include <cstdlib>
#include <functional>
#include <string>

#if defined(__linux__) || defined(__APPLE__)
#include <cerrno>
#include <chrono>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#endif

namespace neomind_rkllm {

inline std::string resolve_native_npu_lock_path() {
  const char* env = std::getenv("NEOMIND_RKNPU3_LOCK_PATH");
  if (env && env[0] != '\0') {
    return std::string(env);
  }
  return "/tmp/neomind-rknpu3-native.lock";
}

inline int open_npu_lock_file(const std::string& path) {
#if defined(__linux__) || defined(__APPLE__)
  if (path.empty()) {
    return -1;
  }
  int fd = ::open(path.c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0666);
  if (fd >= 0) {
    // Best-effort so mixed root / non-root processes share the lock file.
    (void)::fchmod(fd, 0666);
  }
  return fd;
#else
  (void)path;
  return -1;
#endif
}

class ScopedNpuLock {
 public:
  ScopedNpuLock(int fd, bool enabled, const std::function<bool()>& should_abort = {})
      : fd_(fd) {
#if defined(__linux__) || defined(__APPLE__)
    if (!enabled || fd_ < 0) {
      acquired_ = true;
      locked_ = false;
      return;
    }
    while (true) {
      if (::flock(fd_, LOCK_EX | LOCK_NB) == 0) {
        acquired_ = true;
        locked_ = true;
        return;
      }
      const int err = errno;
      if (err == EINTR) {
        continue;
      }
      if (err == EWOULDBLOCK || err == EAGAIN) {
        if (should_abort && should_abort()) {
          aborted_ = true;
          acquired_ = false;
          return;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        continue;
      }
      // Fail open on filesystems/environments that do not support flock.
      acquired_ = true;
      locked_ = false;
      return;
    }
#else
    (void)enabled;
    (void)should_abort;
    acquired_ = true;
    locked_ = false;
#endif
  }

  ~ScopedNpuLock() {
#if defined(__linux__) || defined(__APPLE__)
    if (locked_ && fd_ >= 0) {
      (void)::flock(fd_, LOCK_UN);
    }
#endif
  }

  ScopedNpuLock(const ScopedNpuLock&) = delete;
  ScopedNpuLock& operator=(const ScopedNpuLock&) = delete;

  bool acquired() const { return acquired_; }
  bool aborted() const { return aborted_; }

 private:
  int fd_ = -1;
  bool acquired_ = false;
  bool locked_ = false;
  bool aborted_ = false;
};

}  // namespace neomind_rkllm
