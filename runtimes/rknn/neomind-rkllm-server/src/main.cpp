// Copyright (c) 2026 CamThink. All rights reserved.
// Licensed under the CamThink NeoMind RKNN3 Runtime License (see LICENSE).
// Commercial use on non-CamThink hardware requires written authorization from CamThink.
#include <algorithm>
#include <cctype>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#ifdef __linux__
#include <dirent.h>
#include <sched.h>
#endif

#include "config.h"
#include "http_server.h"
#include "rknn_engine.h"

namespace {

neomind_rkllm::HttpServer* g_srv = nullptr;

void on_signal(int sig) {
  (void)sig;
  if (g_srv) {
    g_srv->signal_stop();
  }
}

void print_usage(const char* prog) {
  std::fprintf(stderr,
               "Usage: %s --model <file.rknn> --weight <file.weight> --tokenizer <file.gguf> "
               "--embed <file.bin> [--rope <file.safetensors>] [--vision <vit.rknn>] [options]\n"
               "  --device-id <id>          RKNN3 device ID or 'native' (default: 0001:11:00.0)\n"
               "  --mode <chat|decision>    Server mode: chat (default) or SystemOne decision\n"
               "  --decision-arch <arch>    Decision architecture: auto|intern|d1 (default: auto)\n"
               "  --calibration <file>      Optional calibration.json for d1 decision models\n"
               "  --decision-temp <f>       Default calibration temperature in decision mode (default: 2.7478)\n"
               "  --decision-incremental on|off  Reuse session + incremental KV across fields (default: on)\n"
               "  --keep-vision on|off      Keep vision model resident in decision mode (default: off)\n"
               "  --vision-cache-mb <n>     LRU vision embedding cache budget in MiB (default: 16; 0=off)\n"
               "  --npu-lock on|off         Cross-process flock for native /dev/rknpu3 (default: on)\n"
               "  --dmc-boost <mode>        Native /dev/rknpu3 LPDDR boost: auto|balanced|off|MHz (default: auto)\n"
               "  --dmc-boost-hold-ms <ms>  Idle hold before restoring DMC min_freq (default: 3000; 0=immediate)\n"
               "  --core-mask <hex>         NPU core mask (default: 0xff, or 0x1 on native)\n"
               "  --vision, --mmproj <file> Optional RKNN3 vision encoder model\n"
               "  --vision-weight <file>    Optional RKNN3 vision encoder weight file\n"
               "  --vision-core-mask <hex>  Vision NPU core mask (default: auto)\n"
               "  --vision-start <tag>      Image start delimiter (default: <image>)\n"
               "  --vision-end <tag>        Image end delimiter (default: </image>)\n"
               "  --vision-content <tag>    Image placeholder token (default: <unk>)\n"
               "  --audio <file.rknn>       Reserved RKNN3 audio encoder model path\n"
               "  --chat-format <mode>      auto|spark|chatml (default: auto)\n"
               "  --sampling-mode <mode>    auto|device|host (default: auto; device + budget/rep guard)\n"
               "  --logits-name <name>      Output logits tensor name (default: auto)\n"
               "  --host <ip>               Listen host (default: 0.0.0.0)\n"
               "  --port <port>             Listen port (default: 8086)\n"
               "  --model-alias, --alias    Model ID returned by /v1/models (default: Spark-X2.6-1.7B)\n"
               "  --ctx, -c, --ctx-size <n> Max context length (default: 65536)\n"
               "  --default-max-tokens, -n  Default completion cap / --n-predict (default: 4096)\n"
               "  --thinking on|off         Default thinking mode (default: on)\n"
               "  --reasoning-effort <lvl>  Default reasoning effort: low|high (default: high)\n"
               "  --thinking-budget <n>     Default thinking token budget (default: 0 = unlimited)\n"
               "  --reasoning-budget <n>    Alias for --thinking-budget\n"
               "  --reasoning-format <fmt>  deepseek|auto|none (default: deepseek)\n"
               "  --temp <f>                Default temperature (default: 0.6)\n"
               "  --top-p <f>               Default top_p (default: 0.85)\n"
               "  --top-k <n>               Default top_k (default: 20)\n"
               "  --repeat-penalty <f>      Default repeat penalty (default: 1.0)\n"
               "  --api-key <key>           Optional Bearer API key for non-health endpoints\n"
               "  --max-connections <n>     Max concurrent HTTP connections (default: 32)\n"
               "  --max-queue <n>           Max queued generation requests before 503 (default: 8)\n"
               "  -np, --parallel <n>       Slot count hint (accepted, single NPU slot)\n"
               "  --jinja, --no-webui       llama-server compatibility flags (no-op)\n"
               "  --ckpt-start <n>          KV checkpoint start pos (default: 0)\n"
               "  --ckpt-interval <n>       KV checkpoint interval (default: 2048; auto-off <=4GB RAM)\n"
               "  --ckpt-count <n>          Max KV checkpoints (default: 0 = auto)\n"
               "  --min-rewind <n>          Min prefix tokens for checkpoint rewind (default: 0)\n"
               "  --ckpt-overwrite on|off   Tail-overwrite rolling checkpoint slot (default: off)\n"
               "  --kv-direct-rewind on|off Direct align-based KV rewind without checkpoints (default: on)\n"
               "  --kv-replay-reasoning on|off Replay active-chain reasoning_content on host (default: on)\n"
               "  --cpu-affinity <spec>     auto|off|cpu_list (e.g. 6,7 or 4-7; default: auto)\n"
               "  --prefill-chunk-size <n>  Chunk long text prefills for low host RAM, abort & SSE keep-alive (default: 4096; 0=off)\n"
               "  --kv on|off               Enable token-LCP KV cache reuse (default: on)\n"
               "  --verbose                 Enable verbose engine diagnostics\n"
               "  -v, --version             Print server version and exit\n",
               prog);
}

bool read_sysfs_int(const char* path, long long& out) {
  FILE* f = std::fopen(path, "r");
  if (!f) return false;
  long long v = 0;
  bool ok = (std::fscanf(f, "%lld", &v) == 1);
  std::fclose(f);
  if (ok) out = v;
  return ok;
}

void apply_cpu_affinity(const std::string& spec) {
#ifdef __linux__
  if (spec.empty() || spec == "off" || spec == "none" || spec == "0") {
    return;
  }
  std::vector<int> cpus;
  long long max_khz = 0;
  if (spec == "auto") {
    DIR* dir = opendir("/sys/devices/system/cpu");
    if (!dir) return;
    struct CpuFreqInfo {
      int id;
      long long khz;
    };
    std::vector<CpuFreqInfo> found;
    struct dirent* ent = nullptr;
    while ((ent = readdir(dir)) != nullptr) {
      if (std::strncmp(ent->d_name, "cpu", 3) != 0) continue;
      const char* p = ent->d_name + 3;
      if (*p == '\0') continue;
      bool all_digits = true;
      for (const char* q = p; *q; ++q) {
        if (!std::isdigit(static_cast<unsigned char>(*q))) {
          all_digits = false;
          break;
        }
      }
      if (!all_digits) continue;
      int cid = std::atoi(p);
      if (cid < 0 || cid >= CPU_SETSIZE) continue;
      char online_path[128];
      std::snprintf(online_path, sizeof(online_path), "/sys/devices/system/cpu/cpu%d/online", cid);
      long long online = 1;
      if (read_sysfs_int(online_path, online) && online == 0) continue;
      char freq_path[128];
      std::snprintf(freq_path, sizeof(freq_path), "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", cid);
      long long khz = 0;
      if (read_sysfs_int(freq_path, khz) && khz > 0) {
        found.push_back({cid, khz});
      }
    }
    closedir(dir);
    if (found.size() < 2) return;
    long long min_khz = found[0].khz;
    max_khz = found[0].khz;
    for (const auto& c : found) {
      min_khz = std::min(min_khz, c.khz);
      max_khz = std::max(max_khz, c.khz);
    }
    if (max_khz <= min_khz) return;
    for (const auto& c : found) {
      if (c.khz == max_khz) cpus.push_back(c.id);
    }
    if (cpus.size() < 2) return;
    std::sort(cpus.begin(), cpus.end());
  } else {
    size_t start = 0;
    while (start < spec.size()) {
      size_t comma = spec.find(',', start);
      std::string tok = (comma == std::string::npos) ? spec.substr(start) : spec.substr(start, comma - start);
      size_t dash = tok.find('-');
      if (dash != std::string::npos) {
        int a = std::atoi(tok.substr(0, dash).c_str());
        int b = std::atoi(tok.substr(dash + 1).c_str());
        if (a <= b) {
          for (int c = std::max(0, a); c <= std::min(b, CPU_SETSIZE - 1); ++c) {
            cpus.push_back(c);
          }
        }
      } else if (!tok.empty()) {
        int c = std::atoi(tok.c_str());
        if (c >= 0 && c < CPU_SETSIZE) cpus.push_back(c);
      }
      if (comma == std::string::npos) break;
      start = comma + 1;
    }
  }
  if (cpus.empty()) return;
  cpu_set_t set;
  CPU_ZERO(&set);
  std::string desc;
  for (size_t i = 0; i < cpus.size(); ++i) {
    CPU_SET(cpus[i], &set);
    if (i > 0) desc += ',';
    desc += std::to_string(cpus[i]);
  }
  if (sched_setaffinity(0, sizeof(set), &set) == 0) {
    if (spec == "auto") {
      std::fprintf(stderr, "[main] pinned process to performance CPUs: %s (max_freq=%lld kHz)\n",
                   desc.c_str(), max_khz);
    } else {
      std::fprintf(stderr, "[main] pinned process to CPUs: %s\n", desc.c_str());
    }
  }
#else
  (void)spec;
#endif
}

}  // namespace

int main(int argc, char** argv) {
  std::signal(SIGPIPE, SIG_IGN);

  neomind_rkllm::ServerConfig cfg;
  bool npu_lock_explicit = false;
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    auto need_val = [&](const char* flag) -> const char* {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "missing argument for %s\n", flag);
        std::exit(2);
      }
      return argv[++i];
    };
    if (arg == "-h" || arg == "--help") {
      print_usage(argv[0]);
      return 0;
    } else if (arg == "-v" || arg == "--version") {
      std::printf("neomind-rkllm-server version: %s (rknn3)\n", neomind_rkllm::kServerVersion);
      return 0;
    } else if (arg == "--model" || arg == "-m") {
      cfg.model_path = need_val(arg.c_str());
    } else if (arg == "--weight") {
      cfg.weight_path = need_val(arg.c_str());
    } else if (arg == "--tokenizer" || arg == "--vocab") {
      cfg.tokenizer_path = need_val(arg.c_str());
    } else if (arg == "--embed") {
      cfg.embed_path = need_val(arg.c_str());
    } else if (arg == "--rope") {
      cfg.rope_safetensors_path = need_val(arg.c_str());
    } else if (arg == "--vision" || arg == "--mmproj") {
      cfg.vision_path = need_val(arg.c_str());
    } else if (arg == "--vision-weight") {
      cfg.vision_weight_path = need_val(arg.c_str());
    } else if (arg == "--vision-core-mask") {
      cfg.vision_core_mask = static_cast<uint32_t>(std::strtoul(need_val(arg.c_str()), nullptr, 0));
    } else if (arg == "--vision-start") {
      cfg.vision_start = need_val(arg.c_str());
    } else if (arg == "--vision-end") {
      cfg.vision_end = need_val(arg.c_str());
    } else if (arg == "--vision-content") {
      cfg.vision_content = need_val(arg.c_str());
    } else if (arg == "--audio") {
      cfg.audio_path = need_val(arg.c_str());
    } else if (arg == "--chat-format") {
      cfg.chat_format = need_val(arg.c_str());
    } else if (arg == "--sampling-mode") {
      cfg.sampling_mode = need_val(arg.c_str());
      if (cfg.sampling_mode != "auto" && cfg.sampling_mode != "device" && cfg.sampling_mode != "host") {
        std::fprintf(stderr, "invalid --sampling-mode '%s' (expected auto|device|host)\n",
                     cfg.sampling_mode.c_str());
        return 2;
      }
    } else if (arg == "--logits-name") {
      cfg.logits_name = need_val(arg.c_str());
    } else if (arg == "--device-id") {
      cfg.device_id = need_val(arg.c_str());
    } else if (arg == "--mode") {
      cfg.mode = need_val(arg.c_str());
      if (cfg.mode != "chat" && cfg.mode != "decision") {
        std::fprintf(stderr, "invalid --mode '%s' (expected chat|decision)\n", cfg.mode.c_str());
        return 2;
      }
    } else if (arg == "--decision-arch") {
      cfg.decision_arch = need_val(arg.c_str());
      if (cfg.decision_arch != "auto" && cfg.decision_arch != "intern" && cfg.decision_arch != "d1") {
        std::fprintf(stderr, "invalid --decision-arch '%s' (expected auto|intern|d1)\n",
                     cfg.decision_arch.c_str());
        return 2;
      }
    } else if (arg == "--calibration") {
      cfg.calibration_path = need_val(arg.c_str());
    } else if (arg == "--decision-temp") {
      cfg.decision_temp = std::strtof(need_val(arg.c_str()), nullptr);
      cfg.decision_temp_explicit = true;
      if (!(cfg.decision_temp > 0.0f) || !std::isfinite(cfg.decision_temp)) {
        std::fprintf(stderr, "invalid --decision-temp (expected finite float > 0)\n");
        return 2;
      }
    } else if (arg == "--decision-incremental") {
      std::string v = need_val(arg.c_str());
      if (v == "on" || v == "1" || v == "true") {
        cfg.decision_incremental = true;
      } else if (v == "off" || v == "0" || v == "false") {
        cfg.decision_incremental = false;
      } else {
        std::fprintf(stderr, "invalid --decision-incremental '%s' (expected on|off)\n", v.c_str());
        return 2;
      }
    } else if (arg == "--keep-vision") {
      std::string v = need_val(arg.c_str());
      cfg.keep_vision = (v == "on" || v == "1" || v == "true");
    } else if (arg == "--vision-cache-mb") {
      cfg.vision_cache_mb = std::max(0, std::atoi(need_val(arg.c_str())));
    } else if (arg == "--npu-lock") {
      std::string v = need_val(arg.c_str());
      cfg.npu_lock = !(v == "off" || v == "0" || v == "false");
      npu_lock_explicit = true;
    } else if (arg == "--dmc-boost") {
      cfg.dmc_boost = need_val(arg.c_str());
      cfg.dmc_boost_explicit = true;
    } else if (arg == "--dmc-boost-hold-ms") {
      cfg.dmc_boost_hold_ms = std::max(0, std::atoi(need_val(arg.c_str())));
      cfg.dmc_boost_hold_explicit = true;
    } else if (arg == "--core-mask") {
      cfg.core_mask = static_cast<uint32_t>(std::strtoul(need_val(arg.c_str()), nullptr, 0));
      cfg.core_mask_explicit = true;
    } else if (arg == "--host") {
      cfg.host = need_val(arg.c_str());
    } else if (arg == "--port") {
      cfg.port = std::atoi(need_val(arg.c_str()));
    } else if (arg == "--model-alias" || arg == "--alias") {
      cfg.model_alias = need_val(arg.c_str());
    } else if (arg == "--ctx" || arg == "-c" || arg == "--ctx-size") {
      cfg.max_context_len = std::atoi(need_val(arg.c_str()));
    } else if (arg == "--default-max-tokens" || arg == "-n" || arg == "--n-predict") {
      cfg.default_max_new_tokens = std::atoi(need_val(arg.c_str()));
    } else if (arg == "--thinking") {
      std::string v = need_val(arg.c_str());
      cfg.default_thinking = (v == "on" || v == "1" || v == "true");
    } else if (arg == "--reasoning-effort") {
      std::string v = need_val(arg.c_str());
      if (v != "low" && v != "high") {
        std::fprintf(stderr, "invalid --reasoning-effort '%s' (expected low|high)\n", v.c_str());
        return 2;
      }
      cfg.default_effort = std::move(v);
    } else if (arg == "--thinking-budget" || arg == "--reasoning-budget") {
      cfg.default_thinking_budget = std::atoi(need_val(arg.c_str()));
    } else if (arg == "--reasoning-format") {
      cfg.default_reasoning_format = need_val(arg.c_str());
    } else if (arg == "--temp") {
      cfg.default_temp = std::strtof(need_val(arg.c_str()), nullptr);
    } else if (arg == "--top-p") {
      cfg.default_top_p = std::strtof(need_val(arg.c_str()), nullptr);
    } else if (arg == "--top-k") {
      cfg.default_top_k = std::atoi(need_val(arg.c_str()));
    } else if (arg == "--repeat-penalty") {
      cfg.default_repeat_penalty = std::strtof(need_val(arg.c_str()), nullptr);
    } else if (arg == "--api-key") {
      cfg.api_key = need_val(arg.c_str());
    } else if (arg == "--max-connections") {
      cfg.max_connections = std::max(1, std::atoi(need_val(arg.c_str())));
    } else if (arg == "--max-queue") {
      cfg.max_queue = std::max(1, std::atoi(need_val(arg.c_str())));
    } else if (arg == "--verbose") {
      cfg.verbose = true;
    } else if (arg == "-np" || arg == "--parallel") {
      (void)need_val(arg.c_str());
    } else if (arg == "--jinja" || arg == "--no-webui") {
      // Compatibility flags accepted cleanly as no-op.
    } else if (arg == "--ckpt-start") {
      cfg.ckpt_start = std::atoi(need_val(arg.c_str()));
    } else if (arg == "--ckpt-interval") {
      cfg.ckpt_interval = std::atoi(need_val(arg.c_str()));
      cfg.ckpt_interval_explicit = true;
    } else if (arg == "--ckpt-count") {
      cfg.ckpt_count = std::atoi(need_val(arg.c_str()));
      cfg.ckpt_count_explicit = true;
    } else if (arg == "--min-rewind") {
      cfg.min_rewind_tokens = std::atoi(need_val(arg.c_str()));
    } else if (arg == "--ckpt-overwrite") {
      std::string v = need_val(arg.c_str());
      cfg.ckpt_tail_overwrite = (v == "on" || v == "1" || v == "true");
    } else if (arg == "--kv-direct-rewind") {
      std::string v = need_val(arg.c_str());
      cfg.kv_direct_rewind = !(v == "off" || v == "0" || v == "false");
    } else if (arg == "--kv-replay-reasoning") {
      std::string v = need_val(arg.c_str());
      cfg.kv_replay_reasoning = !(v == "off" || v == "0" || v == "false");
    } else if (arg == "--cpu-affinity") {
      cfg.cpu_affinity = need_val(arg.c_str());
    } else if (arg == "--prefill-chunk-size") {
      cfg.prefill_chunk_size = std::max(0, std::atoi(need_val(arg.c_str())));
    } else if (arg == "--kv") {
      std::string v = need_val(arg.c_str());
      cfg.kv_enable = !(v == "off" || v == "0" || v == "false");
    } else {
      std::fprintf(stderr, "unknown argument: %s\n", arg.c_str());
      print_usage(argv[0]);
      return 2;
    }
  }

  if (cfg.model_path.empty() || cfg.weight_path.empty() ||
      cfg.tokenizer_path.empty() || cfg.embed_path.empty()) {
    print_usage(argv[0]);
    return 2;
  }

  if (!npu_lock_explicit) {
    if (const char* env_lock = std::getenv("NEOMIND_RKNPU3_LOCK")) {
      std::string v(env_lock);
      if (v == "0" || v == "off" || v == "false") {
        cfg.npu_lock = false;
      }
    }
  }
  if (!cfg.dmc_boost_explicit) {
    if (const char* env_boost = std::getenv("NEOMIND_DMC_BOOST")) {
      if (env_boost[0] != '\0') cfg.dmc_boost = env_boost;
    }
  }
  if (!cfg.dmc_boost_hold_explicit) {
    if (const char* env_hold = std::getenv("NEOMIND_DMC_BOOST_HOLD_MS")) {
      if (env_hold[0] != '\0') cfg.dmc_boost_hold_ms = std::max(0, std::atoi(env_hold));
    }
  }

  apply_cpu_affinity(cfg.cpu_affinity);

#ifdef __linux__
  // E2 sweep on RK1828 showed RKNN_PINGPONG_TOKEN_SIZE=1024 trims 12K cold prefill latency
  // slightly (+0.5%, ~40ms) with negligible DDR overhead (+3.5 MB). Preserve explicit overrides.
  auto eq_icase = [](const std::string& a, const char* b) {
    size_t i = 0;
    for (; i < a.size() && b[i] != '\0'; ++i) {
      if (std::tolower(static_cast<unsigned char>(a[i])) !=
          std::tolower(static_cast<unsigned char>(b[i]))) {
        return false;
      }
    }
    return i == a.size() && b[i] == '\0';
  };
  if (!eq_icase(cfg.device_id, "native") && std::getenv("RKNN_PINGPONG_TOKEN_SIZE") == nullptr) {
    if (setenv("RKNN_PINGPONG_TOKEN_SIZE", "1024", 0) == 0) {
      std::fprintf(stderr, "[main] default RKNN_PINGPONG_TOKEN_SIZE=1024 (override via env)\n");
    }
  }
#endif

  neomind_rkllm::RknnEngine engine;
  if (engine.init(cfg) != 0) {
    std::fprintf(stderr, "[main] engine init failed\n");
    return 1;
  }

  neomind_rkllm::HttpServer srv(cfg, engine);
  g_srv = &srv;
  std::signal(SIGINT, on_signal);
  std::signal(SIGTERM, on_signal);

  if (srv.start() != 0) {
    engine.shutdown();
    return 1;
  }

  srv.wait_forever();
  std::fprintf(stderr, "[main] shutting down...\n");
  srv.stop();
  g_srv = nullptr;
  engine.shutdown();
  return 0;
}
