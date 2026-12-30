// Copyright (c) 2026 CamThink. All rights reserved.
// Licensed under the CamThink NeoMind RKNN3 Runtime License (see LICENSE).
// Commercial use on non-CamThink hardware requires written authorization from CamThink.
#pragma once

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <limits>
#include <mutex>
#include <string>
#include <sys/file.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace neomind_rkllm {

struct DmcBoostConfig {
  std::string mode = "auto";  // auto | max | on | balanced | off | numeric MHz/Hz
  int hold_ms = 3000;         // idle hold before restoring baseline; 0 = immediate
  int thermal_limit_mc = 80000;   // skip/drop boost when any thermal zone >= 80.0 C
  int thermal_resume_mc = 75000;  // hysteresis resume below 75.0 C
  std::string sysfs_dir = "/sys/class/devfreq/dmc";
  std::string thermal_dir = "/sys/class/thermal";
  std::string lease_dir = "/tmp/neomind-dmc-boost";
};

inline std::string dmc_to_lower(std::string s) {
  for (char& ch : s) {
    ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  }
  return s;
}

inline std::string dmc_trim(const std::string& s) {
  size_t a = 0;
  while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
  size_t b = s.size();
  while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
  return s.substr(a, b - a);
}

inline bool dmc_read_text_file(const std::string& path, std::string& out) {
  int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) return false;
  out.clear();
  char buf[512];
  while (true) {
    ssize_t n = ::read(fd, buf, sizeof(buf));
    if (n < 0) {
      if (errno == EINTR) continue;
      ::close(fd);
      return false;
    }
    if (n == 0) break;
    out.append(buf, static_cast<size_t>(n));
    if (out.size() > 16384) break;
  }
  ::close(fd);
  return true;
}

inline bool dmc_read_i64_file(const std::string& path, int64_t& out) {
  std::string txt;
  if (!dmc_read_text_file(path, txt)) return false;
  txt = dmc_trim(txt);
  if (txt.empty()) return false;
  char* end = nullptr;
  errno = 0;
  long long v = std::strtoll(txt.c_str(), &end, 10);
  if (errno != 0 || end == txt.c_str()) return false;
  out = static_cast<int64_t>(v);
  return true;
}

inline bool dmc_write_text_file(const std::string& path, const std::string& val) {
  int fd = ::open(path.c_str(), O_WRONLY | O_TRUNC | O_CLOEXEC);
  if (fd < 0) return false;
  const std::string payload = val + "\n";
  size_t done = 0;
  while (done < payload.size()) {
    ssize_t n = ::write(fd, payload.data() + done, payload.size() - done);
    if (n < 0) {
      if (errno == EINTR) continue;
      ::close(fd);
      return false;
    }
    done += static_cast<size_t>(n);
  }
  ::close(fd);
  return true;
}

inline bool dmc_write_i64_file(const std::string& path, int64_t val) {
  return dmc_write_text_file(path, std::to_string(val));
}

inline bool dmc_write_lease_file(const std::string& path, const std::string& val) {
  int fd = ::open(path.c_str(), O_CREAT | O_WRONLY | O_TRUNC | O_CLOEXEC | O_NOFOLLOW, 0666);
  if (fd < 0) return false;
  (void)::fchmod(fd, 0666);
  const std::string payload = val + "\n";
  size_t done = 0;
  while (done < payload.size()) {
    ssize_t n = ::write(fd, payload.data() + done, payload.size() - done);
    if (n < 0) {
      if (errno == EINTR) continue;
      ::close(fd);
      return false;
    }
    done += static_cast<size_t>(n);
  }
  ::close(fd);
  return true;
}

inline std::vector<int64_t> dmc_parse_freq_list(const std::string& raw) {
  std::vector<int64_t> freqs;
  size_t i = 0;
  while (i < raw.size()) {
    while (i < raw.size() && std::isspace(static_cast<unsigned char>(raw[i]))) ++i;
    size_t j = i;
    while (j < raw.size() && !std::isspace(static_cast<unsigned char>(raw[j]))) ++j;
    if (j > i) {
      std::string tok = raw.substr(i, j - i);
      char* end = nullptr;
      errno = 0;
      long long v = std::strtoll(tok.c_str(), &end, 10);
      if (errno == 0 && end != tok.c_str() && *end == '\0' && v > 0) {
        freqs.push_back(static_cast<int64_t>(v));
      }
    }
    i = j;
  }
  std::sort(freqs.begin(), freqs.end());
  freqs.erase(std::unique(freqs.begin(), freqs.end()), freqs.end());
  return freqs;
}

// Resolve requested boost mode against available devfreq frequencies (ascending) and max_freq.
// Returns target Hz (> 0), or 0 if disabled / invalid.
inline int64_t parse_dmc_boost_target(const std::string& mode_raw,
                                      const std::vector<int64_t>& avail_freqs,
                                      int64_t max_freq_hz) {
  std::string mode = dmc_to_lower(dmc_trim(mode_raw));
  if (mode.empty() || mode == "off" || mode == "0" || mode == "false" || mode == "none") {
    return 0;
  }
  std::vector<int64_t> capped;
  for (int64_t f : avail_freqs) {
    if (f > 0 && (max_freq_hz <= 0 || f <= max_freq_hz)) {
      capped.push_back(f);
    }
  }
  if (capped.empty()) return 0;

  if (mode == "auto" || mode == "max" || mode == "on" || mode == "1" || mode == "true") {
    return capped.back();
  }
  if (mode == "balanced") {
    return (capped.size() >= 3) ? capped[capped.size() - 2] : capped.back();
  }

  // Parse numeric MHz (< 100000) or Hz (>= 100000).
  bool all_digits = true;
  for (char ch : mode) {
    if (!std::isdigit(static_cast<unsigned char>(ch))) {
      all_digits = false;
      break;
    }
  }
  if (!all_digits) return 0;
  char* end = nullptr;
  errno = 0;
  long long v = std::strtoll(mode.c_str(), &end, 10);
  if (errno != 0 || end == mode.c_str() || v <= 0) return 0;
  int64_t req_hz = (v < 100000LL) ? (static_cast<int64_t>(v) * 1000000LL) : static_cast<int64_t>(v);
  for (int64_t f : capped) {
    if (f >= req_hz) return f;
  }
  return capped.back();
}

// Per-request, fail-open, crash-safe cross-process LPDDR (dmc) frequency booster.
// Only touches sysfs when initialized on native RK3572 (/dev/rknpu3) with write access.
class DmcBooster {
 public:
  DmcBooster() = default;
  ~DmcBooster() noexcept {
    try {
      shutdown();
    } catch (...) {
    }
  }

  DmcBooster(const DmcBooster&) = delete;
  DmcBooster& operator=(const DmcBooster&) = delete;

  bool init(const DmcBoostConfig& cfg) {
    shutdown();
    cfg_ = cfg;
    cfg_.hold_ms = std::max(0, cfg_.hold_ms);

    const std::string mode_lc = dmc_to_lower(dmc_trim(cfg_.mode));
    if (mode_lc.empty() || mode_lc == "off" || mode_lc == "0" ||
        mode_lc == "false" || mode_lc == "none") {
      std::fprintf(stderr, "[dmc-boost] disabled by config (mode=%s)\n", cfg_.mode.c_str());
      return false;
    }

    min_freq_path_ = cfg_.sysfs_dir + "/min_freq";
    max_freq_path_ = cfg_.sysfs_dir + "/max_freq";
    avail_path_ = cfg_.sysfs_dir + "/available_frequencies";
    baseline_path_ = cfg_.lease_dir + "/baseline";
    coord_lock_path_ = cfg_.lease_dir + "/coord.lock";

    std::string avail_raw;
    if (!dmc_read_text_file(avail_path_, avail_raw)) {
      std::fprintf(stderr, "[dmc-boost] unavailable (%s unreadable); running fail-open\n",
                   avail_path_.c_str());
      return false;
    }
    avail_freqs_ = dmc_parse_freq_list(avail_raw);
    if (avail_freqs_.empty()) {
      std::fprintf(stderr, "[dmc-boost] empty available_frequencies; running fail-open\n");
      return false;
    }
    int64_t max_hz = 0;
    if (!dmc_read_i64_file(max_freq_path_, max_hz) || max_hz <= 0) {
      max_hz = avail_freqs_.back();
    }
    max_freq_hz_ = max_hz;

    target_hz_ = parse_dmc_boost_target(cfg_.mode, avail_freqs_, max_freq_hz_);
    if (target_hz_ <= 0) {
      std::fprintf(stderr, "[dmc-boost] invalid mode '%s'; running fail-open\n", cfg_.mode.c_str());
      return false;
    }

    int64_t cur_min = 0;
    if (!dmc_read_i64_file(min_freq_path_, cur_min) || cur_min <= 0) {
      cur_min = avail_freqs_.front();
    }
    base_hz_ = cur_min;

    if (::access(min_freq_path_.c_str(), W_OK) != 0) {
      std::fprintf(stderr, "[dmc-boost] %s not writable (errno=%d); running fail-open\n",
                   min_freq_path_.c_str(), errno);
      return false;
    }

    if (::mkdir(cfg_.lease_dir.c_str(), 0777) != 0 && errno != EEXIST) {
      std::fprintf(stderr, "[dmc-boost] cannot create lease dir %s (errno=%d); running fail-open\n",
                   cfg_.lease_dir.c_str(), errno);
      return false;
    }
    (void)::chmod(cfg_.lease_dir.c_str(), 0777);

    coord_fd_ = ::open(coord_lock_path_.c_str(), O_CREAT | O_RDWR | O_CLOEXEC | O_NOFOLLOW, 0666);
    if (coord_fd_ < 0) {
      std::fprintf(stderr, "[dmc-boost] cannot open %s (errno=%d); running fail-open\n",
                   coord_lock_path_.c_str(), errno);
      return false;
    }
    (void)::fchmod(coord_fd_, 0666);

    static std::atomic<uint64_t> s_next_instance{1};
    const uint64_t id = s_next_instance.fetch_add(1, std::memory_order_relaxed);
    own_lease_name_ = "lease." + std::to_string(static_cast<long long>(::getpid())) + "." + std::to_string(id);
    own_lease_path_ = cfg_.lease_dir + "/" + own_lease_name_;

    enabled_.store(true, std::memory_order_release);
    if (cfg_.hold_ms > 0) {
      stop_worker_ = false;
      worker_ = std::thread([this]() { worker_loop(); });
    }

    std::fprintf(stderr,
                 "[dmc-boost] enabled mode=%s target=%lld MHz base=%lld MHz hold=%dms thermal_limit=%.1fC\n",
                 cfg_.mode.c_str(),
                 static_cast<long long>(target_hz_ / 1000000LL),
                 static_cast<long long>(base_hz_ / 1000000LL),
                 cfg_.hold_ms,
                 static_cast<double>(cfg_.thermal_limit_mc) / 1000.0);
    return true;
  }

  void shutdown() {
    if (!enabled_.load(std::memory_order_acquire) && !worker_.joinable() && coord_fd_ < 0 && own_lease_fd_ < 0) {
      return;
    }
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_worker_ = true;
      restore_pending_ = false;
      enabled_.store(false, std::memory_order_release);
      cv_.notify_all();
    }
    if (worker_.joinable()) {
      worker_.join();
    }
    std::lock_guard<std::mutex> lk(mu_);
    if (boosted_) {
      deactivate_locked();
    }
    active_refs_ = 0;
    if (own_lease_fd_ >= 0) {
      (void)::unlink(own_lease_path_.c_str());
      ::close(own_lease_fd_);
      own_lease_fd_ = -1;
    }
    if (coord_fd_ >= 0) {
      ::close(coord_fd_);
      coord_fd_ = -1;
    }
  }

  void acquire() {
    if (!enabled_.load(std::memory_order_acquire)) return;
    std::lock_guard<std::mutex> lk(mu_);
    ++active_refs_;
    restore_pending_ = false;
    if (boosted_) {
      // Check thermal ceiling lazily while already boosted; drop boost if over limit.
      const int max_mc = read_max_thermal_mc();
      if (max_mc >= cfg_.thermal_limit_mc) {
        thermal_throttled_ = true;
        deactivate_locked();
        std::fprintf(stderr, "[dmc-boost] thermal throttle %.1fC >= %.1fC; dropped boost\n",
                     max_mc / 1000.0, cfg_.thermal_limit_mc / 1000.0);
      }
      return;
    }
    activate_locked();
  }

  void release() {
    if (!enabled_.load(std::memory_order_acquire)) return;
    std::lock_guard<std::mutex> lk(mu_);
    if (active_refs_ > 0) --active_refs_;
    if (active_refs_ != 0 || !boosted_) return;
    if (cfg_.hold_ms <= 0) {
      deactivate_locked();
      return;
    }
    restore_pending_ = true;
    restore_deadline_ = std::chrono::steady_clock::now() + std::chrono::milliseconds(cfg_.hold_ms);
    cv_.notify_one();
  }

  bool enabled() const { return enabled_.load(std::memory_order_acquire); }
  bool is_boosted() const {
    std::lock_guard<std::mutex> lk(mu_);
    return boosted_;
  }
  int64_t target_hz() const { return target_hz_; }
  int target_mhz() const { return static_cast<int>(target_hz_ / 1000000LL); }
  int64_t base_hz() const { return base_hz_; }
  uint64_t activations() const { return activations_.load(std::memory_order_relaxed); }

 private:
  struct CoordGuard {
    int fd = -1;
    bool locked = false;
    explicit CoordGuard(int f) : fd(f) {
      if (fd >= 0) {
        while (::flock(fd, LOCK_EX) != 0) {
          if (errno != EINTR) return;
        }
        locked = true;
      }
    }
    ~CoordGuard() {
      if (locked && fd >= 0) (void)::flock(fd, LOCK_UN);
    }
  };

  int read_max_thermal_mc() const {
    DIR* dir = ::opendir(cfg_.thermal_dir.c_str());
    if (!dir) return 0;
    int max_mc = 0;
    while (struct dirent* ent = ::readdir(dir)) {
      if (std::strncmp(ent->d_name, "thermal_zone", 12) != 0) continue;
      std::string tp = cfg_.thermal_dir + "/" + ent->d_name + "/temp";
      int64_t v = 0;
      if (dmc_read_i64_file(tp, v) && v > max_mc) {
        max_mc = static_cast<int>(v);
      }
    }
    ::closedir(dir);
    return max_mc;
  }

  // Must hold coord_fd_ LOCK_EX. Scans lease.* files, reaps dead orphans, returns max live Hz.
  int64_t scan_other_live_leases_locked() const {
    DIR* dir = ::opendir(cfg_.lease_dir.c_str());
    if (!dir) return 0;
    int64_t max_hz = 0;
    while (struct dirent* ent = ::readdir(dir)) {
      if (std::strncmp(ent->d_name, "lease.", 6) != 0) continue;
      if (own_lease_name_ == ent->d_name) continue;
      std::string p = cfg_.lease_dir + "/" + ent->d_name;
      int fd = ::open(p.c_str(), O_RDWR | O_CLOEXEC | O_NOFOLLOW);
      if (fd < 0) continue;
      if (::flock(fd, LOCK_EX | LOCK_NB) == 0) {
        // Dead process orphan: reap cleanly.
        (void)::unlink(p.c_str());
        (void)::flock(fd, LOCK_UN);
        ::close(fd);
        continue;
      }
      if (errno == EWOULDBLOCK || errno == EAGAIN) {
        int64_t hz = 0;
        if (dmc_read_i64_file(p, hz) && hz > max_hz) {
          max_hz = hz;
        }
      }
      ::close(fd);
    }
    ::closedir(dir);
    return max_hz;
  }

  void activate_locked() {
    const int max_mc = read_max_thermal_mc();
    if (thermal_throttled_) {
      if (max_mc >= cfg_.thermal_resume_mc) return;
      thermal_throttled_ = false;
    } else if (max_mc >= cfg_.thermal_limit_mc) {
      thermal_throttled_ = true;
      std::fprintf(stderr, "[dmc-boost] thermal throttle %.1fC >= %.1fC; skipping boost\n",
                   max_mc / 1000.0, cfg_.thermal_limit_mc / 1000.0);
      return;
    }

    CoordGuard cg(coord_fd_);
    if (!cg.locked) return;

    const int64_t other_max = scan_other_live_leases_locked();
    if (other_max == 0) {
      int64_t cur_min = 0;
      if (!dmc_read_i64_file(min_freq_path_, cur_min) || cur_min <= 0) {
        cur_min = avail_freqs_.front();
      }
      int64_t stored_base = 0;
      const bool has_stored = dmc_read_i64_file(baseline_path_, stored_base) && stored_base > 0;
      if (has_stored && cur_min > stored_base) {
        // Preserve previous baseline if a prior process crashed while boosted (including balanced/custom MHz).
        base_hz_ = stored_base;
      } else {
        base_hz_ = cur_min;
        (void)dmc_write_lease_file(baseline_path_, std::to_string(base_hz_));
      }
    }

    if (own_lease_fd_ < 0) {
      own_lease_fd_ = ::open(own_lease_path_.c_str(), O_CREAT | O_RDWR | O_CLOEXEC | O_NOFOLLOW, 0666);
      if (own_lease_fd_ >= 0) {
        (void)::fchmod(own_lease_fd_, 0666);
        while (::flock(own_lease_fd_, LOCK_EX) != 0) {
          if (errno != EINTR) break;
        }
        const std::string payload = std::to_string(target_hz_) + "\n";
        (void)::ftruncate(own_lease_fd_, 0);
        (void)::lseek(own_lease_fd_, 0, SEEK_SET);
        (void)::write(own_lease_fd_, payload.data(), payload.size());
      }
    }

    const int64_t want_hz = std::max(other_max, target_hz_);
    if (!dmc_write_i64_file(min_freq_path_, want_hz)) {
      if (own_lease_fd_ >= 0) {
        (void)::unlink(own_lease_path_.c_str());
        ::close(own_lease_fd_);
        own_lease_fd_ = -1;
      }
      std::fprintf(stderr, "[dmc-boost] failed writing %lld to %s (errno=%d); disabling\n",
                   static_cast<long long>(want_hz), min_freq_path_.c_str(), errno);
      enabled_.store(false, std::memory_order_release);
      return;
    }

    boosted_ = true;
    activations_.fetch_add(1, std::memory_order_relaxed);
  }

  void deactivate_locked() {
    CoordGuard cg(coord_fd_);
    if (own_lease_fd_ >= 0) {
      (void)::unlink(own_lease_path_.c_str());
      ::close(own_lease_fd_);
      own_lease_fd_ = -1;
    }
    if (cg.locked) {
      const int64_t other_max = scan_other_live_leases_locked();
      if (other_max > 0) {
        (void)dmc_write_i64_file(min_freq_path_, other_max);
      } else {
        int64_t restore_hz = base_hz_ > 0 ? base_hz_ : avail_freqs_.front();
        int64_t stored_base = 0;
        if (dmc_read_i64_file(baseline_path_, stored_base) && stored_base > 0) {
          restore_hz = stored_base;
        }
        (void)dmc_write_i64_file(min_freq_path_, restore_hz);
        (void)::unlink(baseline_path_.c_str());
      }
    }
    boosted_ = false;
    restore_pending_ = false;
  }

  void worker_loop() {
    std::unique_lock<std::mutex> lk(mu_);
    while (!stop_worker_) {
      if (!restore_pending_) {
        cv_.wait(lk, [this]() { return stop_worker_ || restore_pending_; });
        continue;
      }
      const auto now = std::chrono::steady_clock::now();
      if (now < restore_deadline_) {
        cv_.wait_until(lk, restore_deadline_);
        continue;
      }
      if (active_refs_ == 0 && boosted_ && restore_pending_) {
        deactivate_locked();
      } else {
        restore_pending_ = false;
      }
    }
  }

  DmcBoostConfig cfg_;
  std::string min_freq_path_;
  std::string max_freq_path_;
  std::string avail_path_;
  std::string baseline_path_;
  std::string coord_lock_path_;
  std::string own_lease_name_;
  std::string own_lease_path_;
  std::vector<int64_t> avail_freqs_;
  int64_t max_freq_hz_ = 0;
  int64_t base_hz_ = 0;
  int64_t target_hz_ = 0;

  int coord_fd_ = -1;
  int own_lease_fd_ = -1;
  std::atomic<bool> enabled_{false};
  std::atomic<uint64_t> activations_{0};

  mutable std::mutex mu_;
  std::condition_variable cv_;
  std::thread worker_;
  bool stop_worker_ = false;
  bool boosted_ = false;
  bool restore_pending_ = false;
  bool thermal_throttled_ = false;
  int active_refs_ = 0;
  std::chrono::steady_clock::time_point restore_deadline_{};
};

class ScopedDmcBoost {
 public:
  explicit ScopedDmcBoost(DmcBooster& booster) : booster_(booster) { booster_.acquire(); }
  ~ScopedDmcBoost() noexcept {
    try {
      booster_.release();
    } catch (...) {
    }
  }

  ScopedDmcBoost(const ScopedDmcBoost&) = delete;
  ScopedDmcBoost& operator=(const ScopedDmcBoost&) = delete;

 private:
  DmcBooster& booster_;
};

}  // namespace neomind_rkllm
