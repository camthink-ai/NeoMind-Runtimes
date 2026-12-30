// Copyright (c) 2026 CamThink. All rights reserved.
// Licensed under the CamThink NeoMind RKNN3 Runtime License (see LICENSE).
// Commercial use on non-CamThink hardware requires written authorization from CamThink.
#include "rknn_engine.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <fstream>
#include <nlohmann/json.hpp>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_set>

#ifdef NEOMIND_HAS_HF_TOKENIZER
#include "tokenizers_c.h"
#endif

#if defined(__linux__) && defined(__GLIBC__)
#include <malloc.h>
#endif

#ifdef __ARM_NEON
#include <arm_neon.h>
#endif

#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_FAILURE_STRINGS
#include "stb_image.h"
#include "chat_prompt.h"
#include "decision_prompt.h"
#include "rep_guard.h"

namespace neomind_rkllm {

namespace {

bool is_rope_tensor_name(const std::string& name) {
  return name.rfind("rope_cos_cache", 0) == 0 || name.rfind("rope_sin_cache", 0) == 0;
}

bool equals_ascii_ci(const std::string& a, const char* b) {
  size_t blen = std::strlen(b);
  if (a.size() != blen) return false;
  for (size_t i = 0; i < blen; ++i) {
    if (std::tolower(static_cast<unsigned char>(a[i])) !=
        std::tolower(static_cast<unsigned char>(b[i]))) {
      return false;
    }
  }
  return true;
}

bool ends_with_ci(const std::string& s, const char* suffix) {
  size_t slen = std::strlen(suffix);
  if (s.size() < slen) return false;
  size_t off = s.size() - slen;
  for (size_t i = 0; i < slen; ++i) {
    if (std::tolower(static_cast<unsigned char>(s[off + i])) !=
        std::tolower(static_cast<unsigned char>(suffix[i]))) {
      return false;
    }
  }
  return true;
}

std::string dirname_of(const std::string& path) {
  size_t pos = path.find_last_of('/');
  if (pos == std::string::npos) return ".";
  if (pos == 0) return "/";
  return path.substr(0, pos);
}

bool vision_fixture_active() {
  const char* fix_path = std::getenv("NEOMIND_RKLLM_VISION_FP16_FIXTURE");
  return fix_path && fix_path[0] != '\0';
}

static_assert(sizeof(float16) == sizeof(uint16_t), "RKNN3 float16 must be 16 bits");

inline void append_u16_as_fp16(std::vector<float16>& dst, const std::vector<uint16_t>& src) {
  if (src.empty()) return;
  const size_t off = dst.size();
  dst.resize(off + src.size());
  std::memcpy(dst.data() + off, src.data(), src.size() * sizeof(uint16_t));
}

inline std::vector<uint16_t> slice_fp16_to_u16(const std::vector<float16>& src, size_t off) {
  const size_t n = src.size() - off;
  std::vector<uint16_t> out(n);
  if (n > 0) {
    std::memcpy(out.data(), src.data() + off, n * sizeof(uint16_t));
  }
  return out;
}

#ifdef NEOMIND_HAS_HF_TOKENIZER
class HfTokenizerAdapter final : public D1TokenizerView {
 public:
  HfTokenizerAdapter(TokenizerHandle h,
                     const std::vector<std::string>& specials,
                     std::mutex& mu,
                     std::unordered_map<std::string, std::vector<int32_t>>* short_cache = nullptr)
      : handle_(h), specials_(specials), mu_(mu), short_cache_(short_cache) {}

  std::vector<int32_t> encode(const std::string& text) const override {
    std::vector<int32_t> out;
    if (!handle_ || text.empty()) return out;
    const bool use_cache = (short_cache_ != nullptr && text.size() <= 8);
    std::lock_guard<std::mutex> lk(mu_);
    if (use_cache) {
      auto it = short_cache_->find(text);
      if (it != short_cache_->end()) return it->second;
    }
    TokenizerEncodeResult res{};
    tokenizers_encode(handle_, text.data(), text.size(), 0, &res);
    if (res.token_ids && res.len > 0) {
      out.resize(res.len);
      for (size_t i = 0; i < res.len; ++i) out[i] = static_cast<int32_t>(res.token_ids[i]);
    }
    tokenizers_free_encode_results(&res, 1);
    if (use_cache && short_cache_->size() < 4096) {
      short_cache_->emplace(text, out);
    }
    return out;
  }

  std::string decode_one(int32_t id) const override {
    if (!handle_ || id < 0) return {};
    std::lock_guard<std::mutex> lk(mu_);
    uint32_t u = static_cast<uint32_t>(id);
    tokenizers_decode(handle_, &u, 1, 0);
    const char* ptr = nullptr;
    size_t len = 0;
    tokenizers_get_decode_str(handle_, &ptr, &len);
    if (!ptr || len == 0) return {};
    return std::string(ptr, len);
  }

  int32_t token_to_id(const std::string& tok) const override {
    if (!handle_) return -1;
    std::lock_guard<std::mutex> lk(mu_);
    int32_t id = -1;
    tokenizers_token_to_id(handle_, tok.data(), tok.size(), &id);
    return id;
  }

  const std::vector<std::string>& special_tokens() const override {
    return specials_;
  }

 private:
  TokenizerHandle handle_;
  const std::vector<std::string>& specials_;
  std::mutex& mu_;
  std::unordered_map<std::string, std::vector<int32_t>>* short_cache_;
};
#endif

int64_t now_us() {
  using namespace std::chrono;
  return duration_cast<microseconds>(steady_clock::now().time_since_epoch()).count();
}

size_t read_mem_available_bytes() {
  FILE* f = std::fopen("/proc/meminfo", "r");
  if (!f) return 0;
  char line[256];
  size_t avail_bytes = 0;
  while (std::fgets(line, sizeof(line), f)) {
    unsigned long long kb = 0;
    if (std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1) {
      avail_bytes = static_cast<size_t>(kb) * 1024u;
      break;
    }
  }
  std::fclose(f);
  return avail_bytes;
}

size_t read_mem_total_bytes() {
  FILE* f = std::fopen("/proc/meminfo", "r");
  if (!f) return 0;
  char line[256];
  size_t total_bytes = 0;
  while (std::fgets(line, sizeof(line), f)) {
    unsigned long long kb = 0;
    if (std::sscanf(line, "MemTotal: %llu kB", &kb) == 1) {
      total_bytes = static_cast<size_t>(kb) * 1024u;
      break;
    }
  }
  std::fclose(f);
  return total_bytes;
}

size_t tensor_elem_size(int dtype) {
  switch (dtype) {
    case RKNN3_TENSOR_FLOAT32: return 4;
    case RKNN3_TENSOR_FLOAT16: return 2;
    case RKNN3_TENSOR_BFLOAT16: return 2;
    case RKNN3_TENSOR_INT16:
    case RKNN3_TENSOR_UINT16: return 2;
    case RKNN3_TENSOR_INT32:
    case RKNN3_TENSOR_UINT32: return 4;
    case RKNN3_TENSOR_INT64:
    case RKNN3_TENSOR_UINT64: return 8;
    case RKNN3_TENSOR_INT8:
    case RKNN3_TENSOR_UINT8:
    case RKNN3_TENSOR_BOOL: return 1;
    default: return 0;
  }
}

}  // namespace

RknnEngine::~RknnEngine() {
  shutdown();
}

void RknnEngine::shutdown() {
  if (d1_decision_mode_) {
    // Match verified triple-residency teardown order:
    // 1. Free non-aliased Vision I/O mems (skip when aliased onto ctx_).
    if (!d1_vis_io_aliased_ && vision_ctx_) {
      for (auto& t : d1_vis_ins_) {
        if (t.mem) rknn3_destroy_mem(vision_ctx_, t.mem);
        t.mem = nullptr;
      }
      for (auto& t : d1_vis_outs_) {
        if (t.mem) rknn3_destroy_mem(vision_ctx_, t.mem);
        t.mem = nullptr;
      }
    }
    d1_vis_ins_.clear();
    d1_vis_outs_.clear();
    // 2. Free Text I/O + shared internal mems on ctx_ BEFORE destroying either ctx.
    if (ctx_) {
      for (auto& t : d1_text_ins_) {
        if (t.mem) rknn3_destroy_mem(ctx_, t.mem);
        t.mem = nullptr;
      }
      for (auto& t : d1_text_outs_) {
        if (t.mem) rknn3_destroy_mem(ctx_, t.mem);
        t.mem = nullptr;
      }
      for (auto* m : shared_internal_mems_) {
        if (m) rknn3_destroy_mem(ctx_, m);
      }
      shared_internal_mems_.clear();
    }
    d1_text_ins_.clear();
    d1_text_outs_.clear();
    d1_vis_io_aliased_ = false;
    d1_rope_bufs_.clear();
    d1_text_buckets_.clear();
    d1_active_shape_id_ = -1;
    d1_text_is_dynamic_ = false;
    d1_text_num_inputs_ = 8;
    d1_text_has_slot_gather_ = true;
    d1_rope_prefix_compatible_ = true;
    d1_mask_transposed_ = false;
    d1_max_bucket_len_ = kD1BucketLen;
    d1_vis_size_ = kD1VisionSize;
    d1_vis_patches_ = kD1VisionPatches;
    d1_image_tokens_ = kD1ImageTokens;
#ifdef NEOMIND_HAS_HF_TOKENIZER
    if (d1_hf_tok_handle_) {
      tokenizers_free(static_cast<TokenizerHandle>(d1_hf_tok_handle_));
      d1_hf_tok_handle_ = nullptr;
    }
#endif
    d1_decision_mode_ = false;
  }
  release_decision_vision();
  if (has_decision_output_tensor_) {
    if (decision_output_tensor_.mem && ctx_) {
      rknn3_destroy_mem(ctx_, decision_output_tensor_.mem);
      decision_output_tensor_.mem = nullptr;
    }
    if (decision_output_tensor_.attr) {
      std::free(decision_output_tensor_.attr);
      decision_output_tensor_.attr = nullptr;
    }
    has_decision_output_tensor_ = false;
  }
  if (vision_inputs_) {
    for (int i = 0; i < n_vision_inputs_; ++i) {
      if (vision_inputs_[i].mem && vision_ctx_) {
        rknn3_destroy_mem(vision_ctx_, vision_inputs_[i].mem);
      }
      std::free(vision_inputs_[i].attr);
    }
    std::free(vision_inputs_);
    vision_inputs_ = nullptr;
    n_vision_inputs_ = 0;
  }
  if (vision_outputs_) {
    for (int i = 0; i < n_vision_outputs_; ++i) {
      if (vision_outputs_[i].mem && vision_ctx_) {
        rknn3_destroy_mem(vision_ctx_, vision_outputs_[i].mem);
      }
      std::free(vision_outputs_[i].attr);
    }
    std::free(vision_outputs_);
    vision_outputs_ = nullptr;
    n_vision_outputs_ = 0;
  }
  if (!all_output_tensors_.empty()) {
    for (auto& ot : all_output_tensors_) {
      if (ot.mem && ctx_) {
        rknn3_destroy_mem(ctx_, ot.mem);
        ot.mem = nullptr;
      }
      if (ot.attr) {
        std::free(ot.attr);
        ot.attr = nullptr;
      }
    }
    all_output_tensors_.clear();
    has_output_tensor_ = false;
  }
  for (auto* m : shared_internal_mems_) {
    if (m && ctx_) {
      rknn3_destroy_mem(ctx_, m);
    }
  }
  shared_internal_mems_.clear();
  if (vision_ctx_) {
    rknn3_destroy(vision_ctx_);
    vision_ctx_ = 0;
  }
  has_vision_ = false;
  if (input_tensors_) {
    for (int i = 0; i < n_input_tensors_; ++i) {
      std::free(input_tensors_[i].attr);
    }
    std::free(input_tensors_);
    input_tensors_ = nullptr;
    n_input_tensors_ = 0;
  }
  if (sess_) {
    rknn3_session_destroy(sess_);
    sess_ = nullptr;
  }
  if (ctx_) {
    rknn3_destroy(ctx_);
    ctx_ = 0;
  }
  if (tokenizer_) {
    delete tokenizer_;
    tokenizer_ = nullptr;
  }
  if (embed_map_ && embed_map_ != MAP_FAILED) {
    munmap(embed_map_, embed_size_);
    embed_map_ = nullptr;
  }
  if (embed_fd_ >= 0) {
    close(embed_fd_);
    embed_fd_ = -1;
  }
  embed_size_ = 0;
  if (rope_map_ && rope_map_ != MAP_FAILED) {
    munmap(rope_map_, rope_size_);
    rope_map_ = nullptr;
  }
  if (rope_fd_ >= 0) {
    close(rope_fd_);
    rope_fd_ = -1;
  }
  vision_cache_.clear();
  dmc_booster_.shutdown();
  if (native_npu_lock_fd_ >= 0) {
    close(native_npu_lock_fd_);
    native_npu_lock_fd_ = -1;
  }
}

int RknnEngine::load_embedding(const std::string& path) {
  embed_fd_ = open(path.c_str(), O_RDONLY);
  if (embed_fd_ < 0) {
    std::fprintf(stderr, "[engine] failed to open embed file: %s\n", path.c_str());
    return -1;
  }
  struct stat st {};
  if (fstat(embed_fd_, &st) < 0 || st.st_size <= 0) {
    std::fprintf(stderr, "[engine] failed to stat embed file: %s\n", path.c_str());
    return -1;
  }
  embed_size_ = static_cast<size_t>(st.st_size);
  if (vocab_size_ <= 0 || embed_size_ % (static_cast<size_t>(vocab_size_) * sizeof(float16)) != 0) {
    std::fprintf(stderr, "[engine] embed size mismatch: bytes=%zu vocab=%d\n", embed_size_, vocab_size_);
    return -1;
  }
  embedding_dim_ = static_cast<int>(embed_size_ / (static_cast<size_t>(vocab_size_) * sizeof(float16)));
  void* mapped = mmap(nullptr, embed_size_, PROT_READ, MAP_PRIVATE, embed_fd_, 0);
  if (mapped != MAP_FAILED) {
    embed_map_ = mapped;
    if (is_decision_mode()) {
      // Never pre-warm the full embedding table in decision mode: on 4 GB hosts
      // (e.g. RK3572), demand-paging avoids pushing embed.bin (~485 MB) into RSS.
      madvise(embed_map_, embed_size_, MADV_RANDOM);
      std::fprintf(stderr, "[engine] embed mmap (decision mode) bytes=%zu madvise=RANDOM\n",
                   embed_size_);
    } else {
      const size_t avail = read_mem_available_bytes();
      const bool warm = (avail / 3u >= embed_size_);
      madvise(embed_map_, embed_size_, warm ? MADV_WILLNEED : MADV_RANDOM);
      size_t hot_bytes = 0;
      if (!warm && avail >= 256ULL * 1024ULL * 1024ULL) {
        hot_bytes = std::min(embed_size_, std::min<size_t>(64ULL << 20, avail / 12u));
        hot_bytes &= ~size_t(4095);
        if (hot_bytes > 0) {
          madvise(embed_map_, hot_bytes, MADV_WILLNEED);
        }
      }
      std::fprintf(stderr, "[engine] embed mmap bytes=%zu mem_avail_mb=%zu madvise=%s hot_warm_mb=%zu\n",
                   embed_size_, avail / (1024u * 1024u), warm ? "WILLNEED" : "RANDOM",
                   hot_bytes / (1024u * 1024u));
    }
  } else {
    embed_map_ = nullptr;
    std::fprintf(stderr, "[engine] mmap embed failed, falling back to pread: %s\n", path.c_str());
  }
  return 0;
}

int RknnEngine::lookup_embed_row(int32_t tid, void* dst) const {
  if (tid < 0 || tid >= vocab_size_ || embedding_dim_ <= 0) {
    return -1;
  }
  const size_t row_bytes = static_cast<size_t>(embedding_dim_) * sizeof(float16);
  const size_t byte_off = static_cast<size_t>(tid) * row_bytes;
  if (embed_map_) {
    if (byte_off + row_bytes > embed_size_) {
      return -1;
    }
    std::memcpy(dst, static_cast<const uint8_t*>(embed_map_) + byte_off, row_bytes);
    return 0;
  }
  if (embed_fd_ < 0) {
    return -1;
  }
  const off_t base_off = static_cast<off_t>(byte_off);
  size_t done = 0;
  uint8_t* out = static_cast<uint8_t*>(dst);
  while (done < row_bytes) {
    ssize_t n = pread(embed_fd_, out + done, row_bytes - done, base_off + static_cast<off_t>(done));
    if (n <= 0) {
      return -1;
    }
    done += static_cast<size_t>(n);
  }
  return 0;
}

int RknnEngine::load_rope_safetensors(const std::string& path) {
  rope_fd_ = open(path.c_str(), O_RDONLY);
  if (rope_fd_ < 0) {
    std::fprintf(stderr, "[engine] failed to open rope safetensors: %s\n", path.c_str());
    return -1;
  }
  struct stat st {};
  if (fstat(rope_fd_, &st) < 0 || st.st_size < 16) {
    std::fprintf(stderr, "[engine] invalid safetensors stat: %s\n", path.c_str());
    return -1;
  }
  rope_size_ = static_cast<size_t>(st.st_size);
  uint64_t hdr_len = 0;
  if (read(rope_fd_, &hdr_len, sizeof(hdr_len)) != sizeof(hdr_len) || hdr_len == 0 ||
      hdr_len > rope_size_ - sizeof(hdr_len)) {
    std::fprintf(stderr, "[engine] invalid safetensors header length\n");
    return -1;
  }
  rope_map_ = mmap(nullptr, rope_size_, PROT_READ, MAP_PRIVATE, rope_fd_, 0);
  if (rope_map_ == MAP_FAILED) {
    std::fprintf(stderr, "[engine] mmap safetensors failed\n");
    return -1;
  }
  madvise(rope_map_, rope_size_, MADV_WILLNEED);

  const char* hdr_json = static_cast<const char*>(rope_map_) + sizeof(hdr_len);
  const uint8_t* data_base = static_cast<const uint8_t*>(rope_map_) + sizeof(hdr_len) + hdr_len;
  try {
    auto j = nlohmann::json::parse(hdr_json, hdr_json + hdr_len);
    auto meta = nlohmann::json::parse(j.at("__metadata__").at("index").get<std::string>());
    rope_slices_.resize(rope_names_.size());
    for (size_t c = 0; c < rope_names_.size(); ++c) {
      const std::string& tname = rope_names_[c];
      auto shape = meta.at(tname).at("shape").get<std::vector<int>>();
      auto offsets = j.at(tname).at("data_offsets").get<std::vector<int64_t>>();
      rope_slices_[c].dtype = meta.at(tname).at("dtype").get<int>();
      if (shape.size() != 5 || offsets.size() != 2 || offsets[0] < 0 ||
          static_cast<size_t>(offsets[1]) > rope_size_ - sizeof(hdr_len) - hdr_len) {
        std::fprintf(stderr, "[engine] invalid rope tensor shape/offsets for %s\n", tname.c_str());
        return -1;
      }
      for (int d = 0; d < 5; ++d) {
        rope_slices_[c].shape[d] = shape[static_cast<size_t>(d)];
      }
      rope_slices_[c].data = data_base + offsets[0];
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[engine] failed to parse safetensors metadata: %s\n", e.what());
    return -1;
  }
  return 0;
}

int RknnEngine::init_vision_model(const ServerConfig& cfg, bool use_native, const char* device_id) {
  rknn3_init_extend ext{};
  char dev_buf[RKNN3_MAX_DEV_LEN]{};
  rknn3_init_extend* ext_ptr = nullptr;
  if (!use_native && device_id && device_id[0] != '\0') {
    std::strncpy(dev_buf, device_id, sizeof(dev_buf) - 1);
    ext.device_id = dev_buf;
    ext_ptr = &ext;
  }

  int ret = rknn3_init(&vision_ctx_, ext_ptr);
  if (ret != RKNN3_SUCCESS) {
    std::fprintf(stderr, "[vision] rknn3_init failed ret=%d\n", ret);
    return ret;
  }

  const char* vweight = cfg.vision_weight_path.empty() ? nullptr : cfg.vision_weight_path.c_str();
  ret = rknn3_load_model_from_path(vision_ctx_, cfg.vision_path.c_str(), vweight);
  if (ret != RKNN3_SUCCESS) {
    std::fprintf(stderr, "[vision] rknn3_load_model_from_path failed ret=%d\n", ret);
    return ret;
  }

  rknn3_config vrc{};
  uint32_t vmask = cfg.vision_core_mask;
  if (vmask == 0) {
    vmask = use_native ? 0x1u : cfg.core_mask;
  }
  vision_core_mask_ = vmask;
  vrc.run_core_mask = vmask;
  vrc.user_mem_internal = 1;
  ret = rknn3_model_init(vision_ctx_, &vrc);
  if (ret != RKNN3_SUCCESS) {
    std::fprintf(stderr, "[vision] rknn3_model_init failed ret=%d\n", ret);
    return ret;
  }
  return 0;
}

int RknnEngine::init_internal_share() {
  uint32_t core_num_vision = 0;
  uint32_t core_num_llm = 0;
  int ret = rknn3_query(vision_ctx_, RKNN3_QUERY_CORE_NUMBER, &core_num_vision, sizeof(core_num_vision));
  if (ret != RKNN3_SUCCESS || core_num_vision == 0) {
    std::fprintf(stderr, "[engine] vision RKNN3_QUERY_CORE_NUMBER failed ret=%d n=%u\n", ret, core_num_vision);
    return ret != RKNN3_SUCCESS ? ret : -1;
  }
  ret = rknn3_query(ctx_, RKNN3_QUERY_CORE_NUMBER, &core_num_llm, sizeof(core_num_llm));
  if (ret != RKNN3_SUCCESS || core_num_llm == 0) {
    std::fprintf(stderr, "[engine] llm RKNN3_QUERY_CORE_NUMBER failed ret=%d n=%u\n", ret, core_num_llm);
    return ret != RKNN3_SUCCESS ? ret : -1;
  }

  std::vector<rknn3_core_mem_size> vis_sizes(core_num_vision);
  std::vector<rknn3_core_mem_size> llm_sizes(core_num_llm);
  ret = rknn3_query(vision_ctx_, RKNN3_QUERY_CORE_MEM_SIZE, vis_sizes.data(),
                    static_cast<uint32_t>(sizeof(rknn3_core_mem_size) * core_num_vision));
  if (ret != RKNN3_SUCCESS) {
    std::fprintf(stderr, "[engine] vision RKNN3_QUERY_CORE_MEM_SIZE failed ret=%d\n", ret);
    return ret;
  }
  ret = rknn3_query(ctx_, RKNN3_QUERY_CORE_MEM_SIZE, llm_sizes.data(),
                    static_cast<uint32_t>(sizeof(rknn3_core_mem_size) * core_num_llm));
  if (ret != RKNN3_SUCCESS) {
    std::fprintf(stderr, "[engine] llm RKNN3_QUERY_CORE_MEM_SIZE failed ret=%d\n", ret);
    return ret;
  }

  std::vector<int> llm_to_vis(core_num_llm, -1);
  for (uint32_t i = 0; i < core_num_vision; ++i) {
    for (uint32_t j = 0; j < core_num_llm; ++j) {
      if (vis_sizes[i].core_id == llm_sizes[j].core_id) {
        uint64_t sz = std::max(vis_sizes[i].internal_size, llm_sizes[j].internal_size);
        vis_sizes[i].internal_size = sz;
        llm_sizes[j].internal_size = sz;
        llm_to_vis[j] = static_cast<int>(i);
        break;
      }
    }
  }

  std::vector<rknn3_tensor_mem*> mem_vis(core_num_vision, nullptr);
  std::vector<rknn3_tensor_mem*> mem_llm(core_num_llm, nullptr);
  for (uint32_t i = 0; i < core_num_vision; ++i) {
    rknn3_tensor_mem* m = rknn3_create_mem(ctx_, vis_sizes[i].internal_size,
                                           vis_sizes[i].core_id, RKNN3_FLAG_MEMORY_CACHEABLE);
    if (!m) {
      std::fprintf(stderr, "[engine] rknn3_create_mem shared internal (vision core %d size %llu) failed\n",
                   vis_sizes[i].core_id, static_cast<unsigned long long>(vis_sizes[i].internal_size));
      return -1;
    }
    mem_vis[i] = m;
    shared_internal_mems_.push_back(m);
  }
  for (uint32_t j = 0; j < core_num_llm; ++j) {
    if (llm_to_vis[j] >= 0) {
      mem_llm[j] = mem_vis[static_cast<size_t>(llm_to_vis[j])];
      continue;
    }
    rknn3_tensor_mem* m = rknn3_create_mem(ctx_, llm_sizes[j].internal_size,
                                           llm_sizes[j].core_id, RKNN3_FLAG_MEMORY_CACHEABLE);
    if (!m) {
      std::fprintf(stderr, "[engine] rknn3_create_mem shared internal (llm core %d size %llu) failed\n",
                   llm_sizes[j].core_id, static_cast<unsigned long long>(llm_sizes[j].internal_size));
      return -1;
    }
    mem_llm[j] = m;
    shared_internal_mems_.push_back(m);
  }

  ret = rknn3_set_internal_mem(vision_ctx_, mem_vis.data(), core_num_vision);
  if (ret != RKNN3_SUCCESS) {
    std::fprintf(stderr, "[engine] rknn3_set_internal_mem(vision) failed ret=%d\n", ret);
    return ret;
  }
  ret = rknn3_set_internal_mem(ctx_, mem_llm.data(), core_num_llm);
  if (ret != RKNN3_SUCCESS) {
    std::fprintf(stderr, "[engine] rknn3_set_internal_mem(llm) failed ret=%d\n", ret);
    return ret;
  }

  uint64_t total_shared = 0;
  for (auto* m : shared_internal_mems_) total_shared += m->size;
  std::fprintf(stderr, "[engine] shared internal NPU workspace ready: buffers=%zu total_bytes=%llu\n",
               shared_internal_mems_.size(), static_cast<unsigned long long>(total_shared));
  return 0;
}

int RknnEngine::init_vision_io() {
  rknn3_input_output_num io_num{};
  int ret = rknn3_query(vision_ctx_, RKNN3_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num));
  if (ret != RKNN3_SUCCESS || io_num.n_input < 1 || io_num.n_output < 1) {
    std::fprintf(stderr, "[vision] invalid vision io_num ret=%d in=%u out=%u\n",
                 ret, io_num.n_input, io_num.n_output);
    return ret != RKNN3_SUCCESS ? ret : -1;
  }

  n_vision_inputs_ = static_cast<int>(io_num.n_input);
  n_vision_outputs_ = static_cast<int>(io_num.n_output);
  vision_inputs_ = static_cast<rknn3_tensor*>(std::calloc(static_cast<size_t>(n_vision_inputs_), sizeof(rknn3_tensor)));
  vision_outputs_ = static_cast<rknn3_tensor*>(std::calloc(static_cast<size_t>(n_vision_outputs_), sizeof(rknn3_tensor)));

  for (int i = 0; i < n_vision_inputs_; ++i) {
    vision_inputs_[i].attr = static_cast<rknn3_tensor_attr*>(std::calloc(1, sizeof(rknn3_tensor_attr)));
    vision_inputs_[i].attr->index = static_cast<uint32_t>(i);
    ret = rknn3_query(vision_ctx_, RKNN3_QUERY_INPUT_ATTR, vision_inputs_[i].attr, sizeof(rknn3_tensor_attr));
    if (ret != RKNN3_SUCCESS) {
      std::fprintf(stderr, "[vision] RKNN3_QUERY_INPUT_ATTR[%d] failed ret=%d\n", i, ret);
      return ret;
    }
    vision_inputs_[i].mem = rknn3_create_mem(vision_ctx_, vision_inputs_[i].attr->aligned_size,
                                             vision_inputs_[i].attr->core_id, RKNN3_FLAG_MEMORY_CACHEABLE);
    if (!vision_inputs_[i].mem) {
      std::fprintf(stderr, "[vision] rknn3_create_mem input[%d] failed\n", i);
      return -1;
    }
  }
  for (int i = 0; i < n_vision_outputs_; ++i) {
    vision_outputs_[i].attr = static_cast<rknn3_tensor_attr*>(std::calloc(1, sizeof(rknn3_tensor_attr)));
    vision_outputs_[i].attr->index = static_cast<uint32_t>(i);
    ret = rknn3_query(vision_ctx_, RKNN3_QUERY_OUTPUT_ATTR, vision_outputs_[i].attr, sizeof(rknn3_tensor_attr));
    if (ret != RKNN3_SUCCESS) {
      std::fprintf(stderr, "[vision] RKNN3_QUERY_OUTPUT_ATTR[%d] failed ret=%d\n", i, ret);
      return ret;
    }
    vision_outputs_[i].mem = rknn3_create_mem(vision_ctx_, vision_outputs_[i].attr->aligned_size,
                                              vision_outputs_[i].attr->core_id, RKNN3_FLAG_MEMORY_CACHEABLE);
    if (!vision_outputs_[i].mem) {
      std::fprintf(stderr, "[vision] rknn3_create_mem output[%d] failed\n", i);
      return -1;
    }
  }

  const rknn3_tensor_attr* in0 = vision_inputs_[0].attr;
  vision_layout_ = in0->layout;
  vision_input_dtype_ = in0->dtype;
  if (in0->n_dims >= 4 && in0->layout == RKNN3_TENSOR_NCHW) {
    vision_c_ = static_cast<int>(in0->shape[1]);
    vision_h_ = static_cast<int>(in0->shape[2]);
    vision_w_ = static_cast<int>(in0->shape[3]);
  } else if (in0->n_dims >= 4 && in0->layout == RKNN3_TENSOR_NHWC) {
    vision_h_ = static_cast<int>(in0->shape[1]);
    vision_w_ = static_cast<int>(in0->shape[2]);
    vision_c_ = static_cast<int>(in0->shape[3]);
  } else {
    std::fprintf(stderr, "[vision] unsupported input layout=%d n_dims=%u\n", in0->layout, in0->n_dims);
    return -1;
  }

  const rknn3_tensor_attr* out0 = vision_outputs_[0].attr;
  vision_output_elems_ = 1;
  for (uint32_t d = 0; d < out0->n_dims; ++d) {
    vision_output_elems_ *= static_cast<size_t>(out0->shape[d]);
  }
  if (out0->n_dims >= 3) {
    vision_n_tokens_ = static_cast<uint64_t>(out0->shape[1]);
    vision_embed_dim_ = static_cast<uint64_t>(out0->shape[2]);
  } else if (out0->n_dims == 2) {
    vision_n_tokens_ = static_cast<uint64_t>(out0->shape[0]);
    vision_embed_dim_ = static_cast<uint64_t>(out0->shape[1]);
  } else {
    std::fprintf(stderr, "[vision] unexpected output n_dims=%u\n", out0->n_dims);
    return -1;
  }

  has_vision_ = true;
  std::fprintf(stderr,
               "[vision] initialized %dx%dx%d layout=%s dtype=%s -> tokens=%llu dim=%llu core_mask=0x%x\n",
               vision_w_, vision_h_, vision_c_,
               rknn3_get_layout_string(vision_layout_),
               rknn3_get_type_string(vision_input_dtype_),
               static_cast<unsigned long long>(vision_n_tokens_),
               static_cast<unsigned long long>(vision_embed_dim_),
               vision_core_mask_);
  return 0;
}

int RknnEngine::encode_prepared_image(const PreparedImage& img, std::vector<float16>& out_embeds) {
  if (!has_vision_ || !vision_ctx_) {
    return -1;
  }
  const size_t plane = static_cast<size_t>(vision_w_) * static_cast<size_t>(vision_h_);
  if (img.rgb.size() != plane * 3u) {
    return -1;
  }

  if (vision_input_dtype_ == RKNN3_TENSOR_UINT8) {
    uint8_t* dst = static_cast<uint8_t*>(vision_inputs_[0].mem->virt_addr);
    if (vision_layout_ == RKNN3_TENSOR_NHWC) {
      std::memcpy(dst, img.rgb.data(), plane * 3u);
    } else {
      for (size_t i = 0; i < plane; ++i) {
        dst[i] = img.rgb[i * 3u + 0];
        dst[plane + i] = img.rgb[i * 3u + 1];
        dst[2u * plane + i] = img.rgb[i * 3u + 2];
      }
    }
  } else if (vision_input_dtype_ == RKNN3_TENSOR_FLOAT16) {
    float16* dst = static_cast<float16*>(vision_inputs_[0].mem->virt_addr);
    if (vision_layout_ == RKNN3_TENSOR_NHWC) {
      for (size_t i = 0; i < plane * 3u; ++i) {
        dst[i] = fp32_to_fp16(static_cast<float>(img.rgb[i]));
      }
    } else {
      for (size_t i = 0; i < plane; ++i) {
        dst[i] = fp32_to_fp16(static_cast<float>(img.rgb[i * 3u + 0]));
        dst[plane + i] = fp32_to_fp16(static_cast<float>(img.rgb[i * 3u + 1]));
        dst[2u * plane + i] = fp32_to_fp16(static_cast<float>(img.rgb[i * 3u + 2]));
      }
    }
  } else {
    std::fprintf(stderr, "[vision] unsupported input dtype=%d\n", vision_input_dtype_);
    return -1;
  }

  for (int i = 0; i < n_vision_inputs_; ++i) {
    int ret = rknn3_mem_sync(vision_ctx_, vision_inputs_[i].mem, RKNN3_MEMORY_SYNC_TO_DEVICE);
    if (ret != RKNN3_SUCCESS) {
      return ret;
    }
  }
  int ret = rknn3_run(vision_ctx_, vision_inputs_, n_vision_inputs_, vision_outputs_, n_vision_outputs_);
  if (ret != RKNN3_SUCCESS) {
    std::fprintf(stderr, "[vision] rknn3_run failed ret=%d\n", ret);
    return ret;
  }
  for (int i = 0; i < n_vision_outputs_; ++i) {
    ret = rknn3_mem_sync(vision_ctx_, vision_outputs_[i].mem, RKNN3_MEMORY_SYNC_FROM_DEVICE);
    if (ret != RKNN3_SUCCESS) {
      return ret;
    }
  }

  const size_t n_elems = vision_output_elems_;
  const size_t base_off = out_embeds.size();
  out_embeds.resize(base_off + n_elems);
  std::memcpy(out_embeds.data() + base_off,
              vision_outputs_[0].mem->virt_addr,
              n_elems * sizeof(float16));
  if (const char* fix_path = std::getenv("NEOMIND_RKLLM_VISION_FP16_FIXTURE")) {
    if (fix_path[0] != '\0') {
      FILE* ff = std::fopen(fix_path, "rb");
      if (ff) {
        size_t got = std::fread(out_embeds.data() + base_off, sizeof(float16), n_elems, ff);
        std::fclose(ff);
        std::fprintf(stderr, "[vision] loaded %zu/%zu FP16 embeds from fixture %s\n",
                     got, n_elems, fix_path);
      }
    }
  }
  if (cfg_.verbose) {
    auto fp16_to_f32 = [](uint16_t h) -> float {
      uint32_t s = static_cast<uint32_t>(h & 0x8000u) << 16;
      uint32_t e = (h >> 10) & 0x1fu;
      uint32_t m = h & 0x03ffu;
      uint32_t f = 0;
      if (e == 0) {
        if (m == 0) {
          f = s;
        } else {
          int shift = 112;
          while ((m & 0x0400u) == 0) { m <<= 1; --shift; }
          f = s | (static_cast<uint32_t>(shift + 1) << 23) | ((m & 0x03ffu) << 13);
        }
      } else if (e == 31) {
        f = s | 0x7f800000u | (m << 13);
      } else {
        f = s | ((e + 112u) << 23) | (m << 13);
      }
      float out = 0.0f;
      std::memcpy(&out, &f, sizeof(out));
      return out;
    };
    const uint16_t* raw = reinterpret_cast<const uint16_t*>(out_embeds.data() + base_off);
    size_t nonzero = 0;
    float min_v = 0.0f, max_v = 0.0f;
    bool first = true;
    for (size_t i = 0; i < n_elems; ++i) {
      float v = fp16_to_f32(raw[i]);
      if (v != 0.0f) ++nonzero;
      if (first) { min_v = max_v = v; first = false; }
      else { min_v = std::min(min_v, v); max_v = std::max(max_v, v); }
    }
    std::fprintf(stderr, "[vision] encoded %dx%d -> elems=%zu nonzero=%zu min=%.3f max=%.3f\n",
                 img.orig_w, img.orig_h, n_elems, nonzero, min_v, max_v);
    if (nonzero == 0) {
      std::fprintf(stderr,
                   "[vision] WARNING: vision encoder output is all zeros — verify --vision-weight <file.weight> is supplied if this .rknn requires external weights\n");
    }
  }
  return 0;
}

int RknnEngine::init(const ServerConfig& cfg) {
  cfg_ = cfg;

  use_native_device_ = equals_ascii_ci(cfg_.device_id, "native");
  rknn3_devices devs{};
  int ret = RKNN3_SUCCESS;
  if (!use_native_device_) {
    ret = rknn3_find_devices(&devs);
    if (ret != RKNN3_SUCCESS || devs.n_devices == 0) {
      std::fprintf(stderr, "[engine] no external RKNN3 PCIe/network devices (ret=%d n=%u); falling back to native /dev/rknpu3\n",
                   ret, devs.n_devices);
      use_native_device_ = true;
    }
  }

  rknn3_init_extend ext{};
  char dev_buf[RKNN3_MAX_DEV_LEN]{};
  rknn3_init_extend* ext_ptr = nullptr;
  if (!use_native_device_) {
    resolved_device_id_ = devs.devices[0].id;
    if (!cfg_.device_id.empty()) {
      for (uint32_t i = 0; i < devs.n_devices; ++i) {
        if (cfg_.device_id == devs.devices[i].id) {
          resolved_device_id_ = devs.devices[i].id;
          break;
        }
      }
    }
    std::strncpy(dev_buf, resolved_device_id_.c_str(), sizeof(dev_buf) - 1);
    ext.device_id = dev_buf;
    ext_ptr = &ext;
    std::fprintf(stderr, "[engine] using RKNN3 PCIe/remote device: %s\n", resolved_device_id_.c_str());
  } else {
    resolved_device_id_ = "native";
    std::fprintf(stderr, "[engine] using RKNN3 native on-chip device (/dev/rknpu3)\n");
  }

  const size_t vis_cache_bytes =
      static_cast<size_t>(std::max(0, cfg_.vision_cache_mb)) * 1024u * 1024u;
  vision_cache_.configure(vis_cache_bytes, 16u);
  if (use_native_device_ && cfg_.npu_lock) {
    const std::string lock_path = resolve_native_npu_lock_path();
    native_npu_lock_fd_ = open_npu_lock_file(lock_path);
    std::fprintf(stderr, "[engine] native /dev/rknpu3 cross-process lock: %s (%s)\n",
                 lock_path.c_str(), native_npu_lock_fd_ >= 0 ? "enabled" : "open-failed, fail-open");
  }
  if (use_native_device_) {
    DmcBoostConfig dcfg;
    dcfg.mode = cfg_.dmc_boost;
    dcfg.hold_ms = cfg_.dmc_boost_hold_ms;
    (void)dmc_booster_.init(dcfg);
  }

  // Dispatch KV-free d1-2B decision backend before initializing ctx_ so
  // Vision can be loaded first with shared internal + aliased I/O buffers.
  const bool want_d1 =
      is_decision_mode() &&
      (cfg_.decision_arch == "d1" ||
       (cfg_.decision_arch == "auto" && ends_with_ci(cfg_.tokenizer_path, ".json")));
  if (want_d1) {
    return init_d1_decision_mode();
  }

  ret = rknn3_init(&ctx_, ext_ptr);
  if (ret != RKNN3_SUCCESS) {
    std::fprintf(stderr, "[engine] rknn3_init failed ret=%d\n", ret);
    return ret;
  }

  const char* lweight = cfg_.weight_path.empty() ? nullptr : cfg_.weight_path.c_str();
  ret = rknn3_load_model_from_path(ctx_, cfg_.model_path.c_str(), lweight);
  if (ret != RKNN3_SUCCESS) {
    std::fprintf(stderr, "[engine] rknn3_load_model_from_path failed ret=%d\n", ret);
    return ret;
  }

  if (!cfg_.vision_path.empty() && !is_decision_mode()) {
    ret = init_vision_model(cfg_, use_native_device_,
                            use_native_device_ ? nullptr : resolved_device_id_.c_str());
    if (ret != 0) {
      std::fprintf(stderr, "[engine] init_vision_model failed ret=%d\n", ret);
      return ret;
    }
  }

  rknn3_config rc{};
  llm_core_mask_ = (use_native_device_ && !cfg_.core_mask_explicit) ? 0x1u : cfg_.core_mask;
  rc.run_core_mask = llm_core_mask_;
  rc.user_mem_internal = (cfg_.vision_path.empty() || is_decision_mode()) ? 0 : 1;
  ret = rknn3_model_init(ctx_, &rc);
  if (ret != RKNN3_SUCCESS) {
    std::fprintf(stderr, "[engine] rknn3_model_init failed ret=%d\n", ret);
    return ret;
  }

  if (!cfg_.vision_path.empty() && !is_decision_mode()) {
    ret = init_internal_share();
    if (ret != 0) {
      std::fprintf(stderr, "[engine] init_internal_share failed ret=%d\n", ret);
      return ret;
    }
    ret = init_vision_io();
    if (ret != 0) {
      std::fprintf(stderr, "[engine] init_vision_io failed ret=%d\n", ret);
      return ret;
    }
  }

  ret = rknn3_query(ctx_, RKNN3_QUERY_LLM_CONFIG, &llm_cfg_, sizeof(llm_cfg_));
  if (ret != RKNN3_SUCCESS) {
    std::fprintf(stderr, "[engine] RKNN3_QUERY_LLM_CONFIG failed ret=%d\n", ret);
    return ret;
  }
  max_ctx_ = cfg_.max_context_len > 0
                 ? std::min(cfg_.max_context_len, static_cast<int>(llm_cfg_.max_ctx_len))
                 : static_cast<int>(llm_cfg_.max_ctx_len);
  std::fprintf(stderr, "[engine] model_type=%s model_max_ctx=%d serving_ctx=%d rope_host=%d\n",
               llm_cfg_.model_type ? llm_cfg_.model_type : "?",
               llm_cfg_.max_ctx_len, max_ctx_, llm_cfg_.rope_cache_host_storage);

  rknn3_input_output_num io_num{};
  ret = rknn3_query(ctx_, RKNN3_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num));
  if (ret != RKNN3_SUCCESS || io_num.n_output == 0) {
    std::fprintf(stderr, "[engine] RKNN3_QUERY_IN_OUT_NUM failed ret=%d\n", ret);
    return ret != RKNN3_SUCCESS ? ret : -1;
  }

  std::vector<rknn3_tensor_attr> out_attrs(io_num.n_output);
  uint32_t chosen_out_idx = 0;
  detected_logits_name_.clear();
  for (uint32_t oi = 0; oi < io_num.n_output; ++oi) {
    out_attrs[oi].index = oi;
    ret = rknn3_query(ctx_, RKNN3_QUERY_OUTPUT_ATTR, &out_attrs[oi], sizeof(rknn3_tensor_attr));
    if (ret != RKNN3_SUCCESS) {
      std::fprintf(stderr, "[engine] RKNN3_QUERY_OUTPUT_ATTR[%u] failed ret=%d\n", oi, ret);
      return ret;
    }
    if (detected_logits_name_.empty()) {
      detected_logits_name_ = out_attrs[oi].name;
      chosen_out_idx = oi;
    }
    if (!cfg_.logits_name.empty() && cfg_.logits_name == out_attrs[oi].name) {
      detected_logits_name_ = out_attrs[oi].name;
      chosen_out_idx = oi;
    } else if (cfg_.logits_name.empty() &&
               (std::strcmp(out_attrs[oi].name, "logits_gathered") == 0 ||
                std::strcmp(out_attrs[oi].name, "logits") == 0)) {
      detected_logits_name_ = out_attrs[oi].name;
      chosen_out_idx = oi;
    }
  }
  if (!cfg_.logits_name.empty() && detected_logits_name_ != cfg_.logits_name) {
    detected_logits_name_ = cfg_.logits_name;
  }
  if (detected_logits_name_.empty()) {
    detected_logits_name_ = "logits";
  }

  all_output_tensors_.clear();
  state_idx_by_output_.assign(io_num.n_output, -1);
  recurrent_states_.clear();

  auto make_output_tensor = [&](uint32_t oidx) -> int {
    rknn3_tensor t{};
    t.attr = static_cast<rknn3_tensor_attr*>(std::calloc(1, sizeof(rknn3_tensor_attr)));
    *t.attr = out_attrs[oidx];
    t.attr->index = oidx;
    t.mem = rknn3_create_mem(ctx_, t.attr->aligned_size, t.attr->core_id, RKNN3_FLAG_MEMORY_CACHEABLE);
    if (!t.mem) {
      std::free(t.attr);
      return -1;
    }
    all_output_tensors_.push_back(t);
    return 0;
  };
  has_output_tensor_ = false;

  n_input_tensors_ = static_cast<int>(io_num.n_input);
  input_tensors_ = static_cast<rknn3_tensor*>(std::calloc(static_cast<size_t>(n_input_tensors_), sizeof(rknn3_tensor)));
  rope_idx_by_tensor_.assign(static_cast<size_t>(n_input_tensors_), -1);
  state_idx_by_input_.assign(static_cast<size_t>(n_input_tensors_), -1);
  pos_ids_input_idx_ = -1;
  rope_names_.clear();
  ext_input_idx_.clear();

  for (int i = 0; i < n_input_tensors_; ++i) {
    input_tensors_[i].attr = static_cast<rknn3_tensor_attr*>(std::calloc(1, sizeof(rknn3_tensor_attr)));
    input_tensors_[i].attr->index = static_cast<uint32_t>(i);
    ret = rknn3_query(ctx_, RKNN3_QUERY_INPUT_ATTR, input_tensors_[i].attr, sizeof(rknn3_tensor_attr));
    if (ret != RKNN3_SUCCESS) {
      std::fprintf(stderr, "[engine] RKNN3_QUERY_INPUT_ATTR[%d] failed ret=%d\n", i, ret);
      return ret;
    }
    const char* iname = input_tensors_[i].attr->name;
    if (llm_cfg_.rope_cache_host_storage && is_rope_tensor_name(iname)) {
      int ridx = static_cast<int>(rope_names_.size());
      rope_names_.push_back(iname);
      ext_input_idx_.push_back(i);
      rope_idx_by_tensor_[static_cast<size_t>(i)] = ridx;
    } else if (std::strcmp(iname, "position_ids") == 0) {
      pos_ids_input_idx_ = i;
      ext_input_idx_.push_back(i);
    } else {
      std::string wanted_out = std::string(iname) + "_out";
      for (uint32_t oi = 0; oi < io_num.n_output; ++oi) {
        if (oi == chosen_out_idx) continue;
        if (wanted_out == out_attrs[oi].name) {
          if (make_output_tensor(oi) != 0) {
            std::fprintf(stderr, "[engine] rknn3_create_mem failed for output %s\n", out_attrs[oi].name);
            return -1;
          }
          RecurrentState rs;
          rs.input_idx = i;
          rs.output_idx = static_cast<int>(oi);
          rs.in_name = iname;
          rs.out_name = out_attrs[oi].name;
          const rknn3_tensor_attr* in_attr = input_tensors_[i].attr;
          const rknn3_tensor_attr& out_attr = out_attrs[oi];
          if (out_attr.layout == RKNN3_TENSOR_NCHW && out_attr.n_dims == 4 &&
              in_attr->layout == RKNN3_TENSOR_NC1HWC2 && in_attr->n_dims == 5 &&
              in_attr->shape[0] == out_attr.shape[0] &&
              in_attr->shape[2] == out_attr.shape[2] &&
              in_attr->shape[3] == out_attr.shape[3] &&
              in_attr->shape[1] * in_attr->shape[4] == out_attr.shape[1] &&
              in_attr->dtype == out_attr.dtype) {
            rs.transpose_nchw_to_nc1hwc2 = true;
            rs.c1 = static_cast<size_t>(in_attr->shape[1]);
            rs.c2 = static_cast<size_t>(in_attr->shape[4]);
            rs.hw = static_cast<size_t>(in_attr->shape[2]) * static_cast<size_t>(in_attr->shape[3]);
            size_t es = tensor_elem_size(in_attr->dtype);
            rs.elem_bytes = (es > 0) ? es : 2;
          }
          const size_t buf_sz = std::max<size_t>(
              static_cast<size_t>(in_attr->aligned_size),
              static_cast<size_t>(all_output_tensors_.back().mem->size));
          rs.buf.assign(buf_sz, 0);
          int sidx = static_cast<int>(recurrent_states_.size());
          recurrent_states_.push_back(std::move(rs));
          state_idx_by_input_[static_cast<size_t>(i)] = sidx;
          state_idx_by_output_[oi] = sidx;
          ext_input_idx_.push_back(i);
          break;
        }
      }
    }
  }
  has_output_tensor_ = !all_output_tensors_.empty();

  if (llm_cfg_.rope_cache_host_storage) {
    if (rope_names_.empty()) {
      std::fprintf(stderr, "[engine] rope_host=1 but no rope input tensors found\n");
      return -1;
    }
    if (load_rope_safetensors(cfg_.rope_safetensors_path) != 0) {
      return -1;
    }
  }

  if (pos_ids_input_idx_ >= 0) {
    const rknn3_tensor_attr* pa = input_tensors_[pos_ids_input_idx_].attr;
    if (pa && pa->n_dims > 0 && pa->shape[pa->n_dims - 1] > 0) {
      prefill_chunk_len_ = static_cast<int>(pa->shape[pa->n_dims - 1]);
    }
  }

  std::fprintf(stderr, "[engine] output logits=%s (idx=%u) ext_inputs=%zu (rope=%zu pos_ids=%d recurrent=%zu prefill_chunk=%d)\n",
               detected_logits_name_.c_str(), chosen_out_idx, ext_input_idx_.size(),
               rope_names_.size(), pos_ids_input_idx_, recurrent_states_.size(), prefill_chunk_len_);

  tokenizer_ = new Tokenizer(TOKENIZER_BACKEND_LLAMA, cfg_.tokenizer_path.c_str());
  if (!tokenizer_ || !tokenizer_->GetVocabInfo(&vocab_) || vocab_.vocab_size <= 0) {
    std::fprintf(stderr, "[engine] failed to load tokenizer: %s\n", cfg_.tokenizer_path.c_str());
    return -1;
  }
  vocab_size_ = vocab_.vocab_size;
  for (int i = 0; i < vocab_.n_special_eos_id; ++i) {
    eos_ids_.push_back(vocab_.special_eos_id[i]);
  }
  for (int i = 0; i < vocab_size_; ++i) {
    if (tokenizer_->TokenToPiece(i) == "</think>") {
      think_close_id_ = i;
      break;
    }
  }
  {
    std::vector<int32_t> id_open = tokenize_piece("<image_id>", true);
    std::vector<int32_t> id_close = tokenize_piece("</image_id>", true);
    has_image_id_tag_ = (id_open.size() == 1 && id_close.size() == 1);
    std::vector<int32_t> th_open = tokenize_piece("<think>", true);
    std::vector<int32_t> th_close = tokenize_piece("</think>", true);
    has_think_tags_ = (th_open.size() == 1 && th_close.size() == 1);
    if (has_think_tags_ && think_close_id_ < 0) {
      think_close_id_ = th_close[0];
    }
  }
  std::fprintf(stderr,
               "[engine] vocab=%d linefeed_id=%d think_close_id=%d eos_count=%zu image_id_tag=%d think_tags=%d\n",
               vocab_size_, vocab_.linefeed_id, think_close_id_, eos_ids_.size(),
               has_image_id_tag_ ? 1 : 0, has_think_tags_ ? 1 : 0);

  think_close_seq_.clear();
  think_close_text_.clear();
  if (think_close_id_ >= 0) {
    // Emit only `</think>` without extra `\n` / `\n\n` tokens so `forceclose=1`
    // avoids LF BPE-merge drift across subsequent turns and saves 3 tokens.
    think_close_seq_ = {think_close_id_};
    think_close_text_ = tokenizer_->TokenToPiece(think_close_id_);
    if (think_close_text_.empty()) {
      think_close_text_ = "</think>";
    }
  }

  if (load_embedding(cfg_.embed_path) != 0) {
    return -1;
  }
  std::fprintf(stderr, "[engine] embed_dim=%d mmap_bytes=%zu\n", embedding_dim_, embed_size_);

  if (is_decision_mode()) {
    return init_decision_mode();
  }

  rknn3_llm_param params{};
  params.logits_name = const_cast<char*>(detected_logits_name_.c_str());
  params.max_context_len = max_ctx_;
  params.sampling_param.top_k = 1;
  params.sampling_param.top_p = 0.9f;
  params.sampling_param.temperature = 1.0f;
  params.sampling_param.repeat_penalty = 1.0f;
  params.vocab_info.vocab_size = vocab_size_;
  params.vocab_info.n_special_bos_id = vocab_.n_special_bos_id;
  params.vocab_info.n_special_eos_id = vocab_.n_special_eos_id;
  params.vocab_info.linefeed_id = vocab_.linefeed_id;
  params.vocab_info.ignore_eos_token = 0;
  std::memcpy(params.vocab_info.special_bos_id, vocab_.special_bos_id, sizeof(vocab_.special_bos_id));
  std::memcpy(params.vocab_info.special_eos_id, vocab_.special_eos_id, sizeof(vocab_.special_eos_id));
  base_llm_params_ = params;

  sess_ = rknn3_session_init(ctx_, &params, 1);
  if (!sess_) {
    std::fprintf(stderr, "[engine] rknn3_session_init failed\n");
    return -1;
  }

  const bool init_dev_samp = (cfg_.sampling_mode != "host");
  ret = apply_callbacks(init_dev_samp);
  if (ret != RKNN3_SUCCESS) {
    std::fprintf(stderr, "[engine] rknn3_session_set_callback failed ret=%d\n", ret);
    return ret;
  }
  std::fprintf(stderr, "[engine] sampling_mode=%s active=%s (outputs=%zu ext_inputs=%zu)\n",
               cfg_.sampling_mode.c_str(), cur_device_sampling_ ? "device" : "host",
               all_output_tensors_.size(), ext_input_idx_.size());

  // Clear runtime auto-wrapping once; we pass exact token sequences formatted by SparkPrompt.
  ret = rknn3_session_set_chat_template(sess_, "", "", "");
  if (ret != RKNN3_SUCCESS) {
    std::fprintf(stderr, "[engine] rknn3_session_set_chat_template failed ret=%d\n", ret);
    return ret;
  }

  effective_ckpt_interval_ = cfg_.ckpt_interval;
  if (cfg_.kv_enable && effective_ckpt_interval_ > 0 && !cfg_.ckpt_interval_explicit && !cfg_.ckpt_count_explicit) {
    const size_t mem_total = read_mem_total_bytes();
    if (mem_total > 0 && mem_total <= 4ULL * 1024ULL * 1024ULL * 1024ULL) {
      effective_ckpt_interval_ = 0;
      std::fprintf(stderr,
                   "[engine] low-RAM host (%zu MB): auto-disabling host KV checkpoints to avoid SDK OOM (override via --ckpt-interval)\n",
                   mem_total / (1024u * 1024u));
    }
  }

  effective_ckpt_count_ = 0;
  if (cfg_.kv_enable && effective_ckpt_interval_ > 0 && max_ctx_ > cfg_.ckpt_start + effective_ckpt_interval_) {
    rknn3_kvcache_policy_param kvp{};
    kvp.save_checkpoint.checkpoint_start_pos = cfg_.ckpt_start;
    kvp.save_checkpoint.checkpoint_interval = effective_ckpt_interval_;
    int64_t room = static_cast<int64_t>(max_ctx_) - cfg_.ckpt_start;
    int64_t max_cnt = room / effective_ckpt_interval_;
    int64_t want = (cfg_.ckpt_count > 0 && cfg_.ckpt_count < max_cnt) ? cfg_.ckpt_count : max_cnt;
    kvp.save_checkpoint.max_checkpoint_count = want;
    kvp.save_checkpoint.checkpoint_tail_overwrite = cfg_.ckpt_tail_overwrite;
    ret = rknn3_session_set_kvcache_policy(sess_, RKNN3_KVCACHE_POLICY_SAVE_CHECKPOINT, &kvp);
    if (ret != RKNN3_SUCCESS) {
      std::fprintf(stderr, "[engine] warning: set_kvcache_policy(SAVE_CHECKPOINT) ret=%d\n", ret);
    } else {
      effective_ckpt_count_ = static_cast<size_t>(want);
      std::fprintf(stderr, "[engine] kvcache checkpoint policy enabled: start=%d interval=%d count=%lld overwrite=%d\n",
                   cfg_.ckpt_start, effective_ckpt_interval_, static_cast<long long>(want),
                   cfg_.ckpt_tail_overwrite ? 1 : 0);
    }
  }

  direct_rewind_align_ = 0;
  if (cfg_.kv_enable && cfg_.kv_direct_rewind && effective_ckpt_interval_ == 0 &&
      recurrent_states_.empty() && llm_cfg_.n_attention_configs > 0) {
    std::vector<rknn3_attention_config> attn_cfgs(llm_cfg_.n_attention_configs);
    int aq_ret = rknn3_query(ctx_, RKNN3_QUERY_ATTENTION_CONFIG, attn_cfgs.data(),
                             static_cast<uint32_t>(attn_cfgs.size() * sizeof(rknn3_attention_config)));
    if (aq_ret == RKNN3_SUCCESS) {
      bool all_full_attn = true;
      uint32_t rollback_align = 32;
      for (const auto& ac : attn_cfgs) {
        if (ac.attention_type != RKNN3_ATTENTION_TYPE_FULL_ATTENTION) {
          all_full_attn = false;
          break;
        }
        if (ac.rollback_tokens_align > rollback_align) {
          rollback_align = ac.rollback_tokens_align;
        }
      }
      if (all_full_attn && rollback_align > 0) {
        direct_rewind_align_ = static_cast<size_t>(rollback_align);
        std::fprintf(stderr,
                     "[engine] direct KV rewind enabled: align=%zu (full-attention, zero host checkpoint RAM)\n",
                     direct_rewind_align_);
      } else {
        std::fprintf(stderr,
                     "[engine] direct KV rewind skipped: model contains non-full-attention layers (sliding/linear)\n");
      }
    }
  }

  if (!cfg_.audio_path.empty()) {
    std::fprintf(stderr, "[engine] note: --audio %s registered (reserved hook; audio encoder not active yet)\n",
                 cfg_.audio_path.c_str());
  }

  if (cfg_.chat_format == "chatml") {
    uses_chatml_ = true;
  } else if (cfg_.chat_format == "spark") {
    uses_chatml_ = false;
  } else {
    bool bos_im_start = (vocab_.n_special_bos_id > 0 &&
                         tokenizer_->TokenToPiece(vocab_.special_bos_id[0]) == "<|im_start|>");
    uses_chatml_ = bos_im_start || has_vision_;
  }
  inc_tok_delim_ = uses_chatml_
      ? "<|im_end|>\n"
      : "<\xEF\xBD\x9C" "end\xE2\x96\x81of\xE2\x96\x81sentence\xEF\xBD\x9C>";
  {
    std::lock_guard<std::mutex> lk(tok_mu_);
    const std::string bos_marker = "<\xEF\xBD\x9Cstart\xE2\x96\x81of\xE2\x96\x81sentence\xEF\xBD\x9C>";
    const std::string a = uses_chatml_
        ? "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        : (bos_marker + "<|System|>\nyou are a helpful assistant." + inc_tok_delim_);
    const std::string b_bos = uses_chatml_
        ? "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n"
        : (bos_marker + "<|User|>Hello" + inc_tok_delim_ + bos_marker + "<|Bot|><think>");
    const std::string b_plain = "hello world";
    auto tok_cont = [&](const std::string& s, bool strip_first) {
      std::vector<int32_t> v = tokenize_text_locked(s);
      if (strip_first && !v.empty() && vocab_.n_special_bos_id > 0 &&
          v[0] == vocab_.special_bos_id[0]) {
        v.erase(v.begin());
      }
      return v;
    };
    auto verify_mode = [&](bool strip_first) -> bool {
      auto check = [&](const std::string& tail) -> bool {
        std::vector<int32_t> full = tokenize_text_locked(a + tail);
        std::vector<int32_t> combined = tokenize_text_locked(a);
        std::vector<int32_t> part_b = tok_cont(tail, strip_first);
        combined.insert(combined.end(), part_b.begin(), part_b.end());
        return !full.empty() && full == combined;
      };
      return check(b_bos) && check(b_plain);
    };
    inc_tok_verified_ = false;
    inc_tok_strip_first_bos_ = false;
    if (verify_mode(false)) {
      inc_tok_verified_ = true;
      inc_tok_strip_first_bos_ = false;
    } else if (verify_mode(true)) {
      inc_tok_verified_ = true;
      inc_tok_strip_first_bos_ = true;
    }
    tok_cache_text_.clear();
    tok_cache_tokens_.clear();
    tok_cache_bounds_.clear();
  }
  std::fprintf(stderr,
               "[engine] chat_format=%s has_vision=%d incremental_tokenize=%d (strip_bos=%d) "
               "prefill_chunk_size=%d\n",
               uses_chatml_ ? "chatml" : "spark", has_vision_ ? 1 : 0,
               inc_tok_verified_ ? 1 : 0, inc_tok_strip_first_bos_ ? 1 : 0,
               cfg_.prefill_chunk_size);

  return 0;
}

int RknnEngine::apply_callbacks(bool device_sampling) {
  if (!sess_) return -1;
  RKLLMCallback cb{};
  cb.result_callback = cb_result;
  cb.result_userdata = this;
  if (!device_sampling) {
    cb.sampling_callback = cb_sampling;
    cb.sampling_userdata = this;
  }
  cb.tokenizer_callback = cb_tokenizer;
  cb.tokenizer_userdata = this;
  cb.embed_callback = cb_embed;
  cb.embed_userdata = this;
  if (!recurrent_states_.empty() && !all_output_tensors_.empty()) {
    cb.output_callback = cb_output;
    cb.output_userdata = this;
    cb.output_tensors = all_output_tensors_.data();
    cb.n_output_tensors = static_cast<uint32_t>(all_output_tensors_.size());
  }
  if (!ext_input_idx_.empty()) {
    cb.input_callback = cb_input;
    cb.input_userdata = this;
    cb.input_tensors_index = ext_input_idx_.data();
    cb.n_input_tensors = static_cast<uint32_t>(ext_input_idx_.size());
  }
  int ret = rknn3_session_set_callback(sess_, &cb);
  if (ret == RKNN3_SUCCESS) {
    cur_device_sampling_ = device_sampling;
  }
  return ret;
}

std::vector<int32_t> RknnEngine::tokenize_text_locked(const std::string& text) const {
  int cap = static_cast<int>(text.size()) + 64;
  std::vector<int32_t> ids(static_cast<size_t>(cap));
  int n = tokenizer_->Tokenize(text.c_str(), static_cast<int32_t>(text.size()), ids.data(), cap);
  if (n < 0) {
    return {};
  }
  ids.resize(static_cast<size_t>(n));
  return ids;
}

std::vector<int32_t> RknnEngine::tokenize_piece_locked(const std::string& text, bool strip_bos) const {
  std::vector<int32_t> ids = tokenize_text_locked(text);
  if (strip_bos && !ids.empty() && vocab_.n_special_bos_id > 0 &&
      ids[0] == vocab_.special_bos_id[0]) {
    std::string bos_piece = tokenizer_->TokenToPiece(ids[0]);
    if (bos_piece.empty() || text.rfind(bos_piece, 0) != 0) {
      ids.erase(ids.begin());
    }
  }
  return ids;
}

std::vector<int32_t> RknnEngine::tokenize_text(const std::string& text) const {
  std::lock_guard<std::mutex> lk(tok_mu_);
  if (!inc_tok_verified_ || inc_tok_delim_.empty() || text.empty()) {
    return tokenize_text_locked(text);
  }
  const size_t min_b = std::min(text.size(), tok_cache_text_.size());
  size_t lcp_b = 0;
  while (lcp_b < min_b && text[lcp_b] == tok_cache_text_[lcp_b]) {
    ++lcp_b;
  }
  size_t reuse_b = 0;
  size_t reuse_t = 0;
  std::vector<std::pair<size_t, size_t>> new_bounds;
  for (const auto& bnd : tok_cache_bounds_) {
    if (bnd.first <= lcp_b) {
      reuse_b = bnd.first;
      reuse_t = bnd.second;
      new_bounds.push_back(bnd);
    } else {
      break;
    }
  }

  std::vector<int32_t> out;
  out.reserve(text.size() / 2u + 64u);
  if (reuse_b >= 256u && reuse_t <= tok_cache_tokens_.size()) {
    out.insert(out.end(), tok_cache_tokens_.begin(),
               tok_cache_tokens_.begin() + static_cast<std::ptrdiff_t>(reuse_t));
  } else {
    reuse_b = 0;
    new_bounds.clear();
  }

  size_t cur = reuse_b;
  while (cur < text.size()) {
    const size_t pos = text.find(inc_tok_delim_, cur);
    const size_t seg_end = (pos == std::string::npos) ? text.size() : (pos + inc_tok_delim_.size());
    std::string seg = text.substr(cur, seg_end - cur);
    std::vector<int32_t> part = tokenize_text_locked(seg);
    if (cur > 0 && inc_tok_strip_first_bos_ && !part.empty() &&
        vocab_.n_special_bos_id > 0 && part[0] == vocab_.special_bos_id[0]) {
      part.erase(part.begin());
    }
    if (part.empty() && !seg.empty()) {
      tok_cache_text_.clear();
      tok_cache_tokens_.clear();
      tok_cache_bounds_.clear();
      return tokenize_text_locked(text);
    }
    out.insert(out.end(), part.begin(), part.end());
    if (pos != std::string::npos) {
      new_bounds.emplace_back(seg_end, out.size());
    }
    cur = seg_end;
  }

  tok_cache_text_ = text;
  tok_cache_tokens_ = out;
  tok_cache_bounds_ = std::move(new_bounds);
  return out;
}

std::vector<int32_t> RknnEngine::tokenize_piece(const std::string& text, bool strip_bos) const {
  std::lock_guard<std::mutex> lk(tok_mu_);
  return tokenize_piece_locked(text, strip_bos);
}

std::vector<int32_t> RknnEngine::tokenize_for_api(const std::string& text, bool add_special) const {
  std::lock_guard<std::mutex> lk(tok_mu_);
  if (!tokenizer_ || text.empty()) {
    return {};
  }
  return add_special ? tokenize_text_locked(text) : tokenize_piece_locked(text, true);
}

std::string RknnEngine::detokenize_for_api(std::vector<int32_t> tokens) const {
  std::lock_guard<std::mutex> lk(tok_mu_);
  if (!tokenizer_ || tokens.empty()) {
    return "";
  }
  return tokenizer_->Decode(tokens.data(), static_cast<int32_t>(tokens.size()));
}

std::unordered_map<size_t, std::string> RknnEngine::build_reasoning_overrides(
    bool enable_thinking,
    const std::string& effort,
    bool json_mode,
    const std::string& json_schema,
    const nlohmann::json& tools,
    const nlohmann::json& messages,
    std::vector<ReasoningTurnEntry>* matched_entries) const {
  if (matched_entries) {
    matched_entries->clear();
  }
  if (!cfg_.kv_enable || !cfg_.kv_replay_reasoning || !enable_thinking ||
      !resident_valid_atomic_.load(std::memory_order_acquire)) {
    return {};
  }
  const size_t max_replay = (max_ctx_ > 256) ? static_cast<size_t>(max_ctx_ - 256) : static_cast<size_t>(max_ctx_);
  std::lock_guard<std::mutex> lk(reasoning_mu_);
  return reasoning_cache_.build_overrides(
      uses_chatml_, enable_thinking, effort, json_mode, json_schema, tools, messages, max_replay,
      matched_entries);
}

int RknnEngine::cb_tokenizer(void* ud, const char* text, int32_t text_len, int32_t* tokens, int32_t max_tokens) {
  auto* self = static_cast<RknnEngine*>(ud);
  std::lock_guard<std::mutex> lk(self->tok_mu_);
  return self->tokenizer_->Tokenize(text, text_len, tokens, max_tokens);
}

int RknnEngine::cb_embed(void* ud, int32_t* tokens, uint64_t num_tokens, void* embed, uint64_t len) {
  auto* self = static_cast<RknnEngine*>(ud);
  if (self->embedding_dim_ <= 0) {
    return -1;
  }
  const uint64_t row_bytes = static_cast<uint64_t>(self->embedding_dim_) * sizeof(float16);
  if (len != num_tokens * row_bytes) {
    return -1;
  }
  auto* dst_base = static_cast<uint8_t*>(embed);
  if (self->embed_map_) {
    const auto* src_base = static_cast<const uint8_t*>(self->embed_map_);
    const int vocab_size = self->vocab_size_;
    const size_t embed_size = self->embed_size_;
    for (uint64_t i = 0; i < num_tokens; ++i) {
      if (i + 1 < num_tokens) {
        const int32_t next_tid = tokens[i + 1];
        if (next_tid >= 0 && next_tid < vocab_size) {
          const size_t next_off = static_cast<size_t>(next_tid) * static_cast<size_t>(row_bytes);
          if (next_off + row_bytes <= embed_size) {
            __builtin_prefetch(src_base + next_off, 0, 1);
          }
        }
      }
      const int32_t tid = tokens[i];
      if (tid < 0 || tid >= vocab_size) {
        return -1;
      }
      const size_t byte_off = static_cast<size_t>(tid) * static_cast<size_t>(row_bytes);
      if (byte_off + row_bytes > embed_size) {
        return -1;
      }
      std::memcpy(dst_base + i * row_bytes, src_base + byte_off, static_cast<size_t>(row_bytes));
    }
    return 0;
  }
  for (uint64_t i = 0; i < num_tokens; ++i) {
    if (self->lookup_embed_row(tokens[i], dst_base + i * row_bytes) != 0) {
      return -1;
    }
  }
  return 0;
}

int RknnEngine::cb_output(void* ud, rknn3_tensor* out_tensors, uint32_t n_out, LLMOutputCallbackState state) {
  auto* self = static_cast<RknnEngine*>(ud);
  (void)state;
  for (uint32_t k = 0; k < n_out; ++k) {
    if (!out_tensors[k].attr || !out_tensors[k].mem || !out_tensors[k].mem->virt_addr) continue;
    int sidx = -1;
    const uint32_t oidx = out_tensors[k].attr->index;
    if (oidx < self->state_idx_by_output_.size()) {
      sidx = self->state_idx_by_output_[oidx];
    }
    if (sidx < 0) {
      for (size_t s = 0; s < self->recurrent_states_.size(); ++s) {
        if (self->recurrent_states_[s].out_name == out_tensors[k].attr->name) {
          sidx = static_cast<int>(s);
          break;
        }
      }
    }
    if (sidx < 0 || static_cast<size_t>(sidx) >= self->recurrent_states_.size()) continue;
    if (out_tensors[k].mem->priv_data) {
      rknn3_mem_sync(self->ctx_, out_tensors[k].mem, RKNN3_MEMORY_SYNC_FROM_DEVICE);
    }
    RecurrentState& rs = self->recurrent_states_[static_cast<size_t>(sidx)];
    if (rs.transpose_nchw_to_nc1hwc2 && rs.elem_bytes == 2 &&
        rs.buf.size() >= rs.c1 * rs.hw * rs.c2 * 2 &&
        static_cast<size_t>(out_tensors[k].mem->size) >= rs.c1 * rs.c2 * rs.hw * 2) {
      const uint16_t* src = static_cast<const uint16_t*>(out_tensors[k].mem->virt_addr);
      uint16_t* dst = reinterpret_cast<uint16_t*>(rs.buf.data());
      if (rs.c2 == 16) {
        constexpr size_t kTile = 64;
        alignas(64) uint16_t tile[16][kTile];
        for (size_t c1 = 0; c1 < rs.c1; ++c1) {
          const uint16_t* sbase = src + c1 * 16 * rs.hw;
          uint16_t* dbase = dst + c1 * rs.hw * 16;
          for (size_t hw0 = 0; hw0 < rs.hw; hw0 += kTile) {
            const size_t cnt = std::min(kTile, rs.hw - hw0);
            for (size_t c2 = 0; c2 < 16; ++c2) {
              std::memcpy(tile[c2], sbase + c2 * rs.hw + hw0, cnt * sizeof(uint16_t));
            }
            size_t j = 0;
#ifdef __ARM_NEON
            for (; j + 8 <= cnt; j += 8) {
              for (int g = 0; g < 4; ++g) {
                const int b = g * 4;
                uint16x8_t q0 = vld1q_u16(&tile[b + 0][j]);
                uint16x8_t q1 = vld1q_u16(&tile[b + 1][j]);
                uint16x8_t q2 = vld1q_u16(&tile[b + 2][j]);
                uint16x8_t q3 = vld1q_u16(&tile[b + 3][j]);
                uint16x8x2_t p01 = vtrnq_u16(q0, q1);
                uint16x8x2_t p23 = vtrnq_u16(q2, q3);
                uint32x4x2_t s02 = vtrnq_u32(vreinterpretq_u32_u16(p01.val[0]),
                                             vreinterpretq_u32_u16(p23.val[0]));
                uint32x4x2_t s13 = vtrnq_u32(vreinterpretq_u32_u16(p01.val[1]),
                                             vreinterpretq_u32_u16(p23.val[1]));
                uint16x8_t c04 = vreinterpretq_u16_u32(s02.val[0]);
                uint16x8_t c26 = vreinterpretq_u16_u32(s02.val[1]);
                uint16x8_t c15 = vreinterpretq_u16_u32(s13.val[0]);
                uint16x8_t c37 = vreinterpretq_u16_u32(s13.val[1]);
                vst1_u16(dbase + (hw0 + j + 0) * 16 + b, vget_low_u16(c04));
                vst1_u16(dbase + (hw0 + j + 1) * 16 + b, vget_low_u16(c15));
                vst1_u16(dbase + (hw0 + j + 2) * 16 + b, vget_low_u16(c26));
                vst1_u16(dbase + (hw0 + j + 3) * 16 + b, vget_low_u16(c37));
                vst1_u16(dbase + (hw0 + j + 4) * 16 + b, vget_high_u16(c04));
                vst1_u16(dbase + (hw0 + j + 5) * 16 + b, vget_high_u16(c15));
                vst1_u16(dbase + (hw0 + j + 6) * 16 + b, vget_high_u16(c26));
                vst1_u16(dbase + (hw0 + j + 7) * 16 + b, vget_high_u16(c37));
              }
            }
#endif
            for (; j < cnt; ++j) {
              uint16_t* drow = dbase + (hw0 + j) * 16;
              for (size_t c2 = 0; c2 < 16; ++c2) {
                drow[c2] = tile[c2][j];
              }
            }
          }
        }
      } else {
        for (size_t c1 = 0; c1 < rs.c1; ++c1) {
          const uint16_t* sbase = src + c1 * rs.c2 * rs.hw;
          uint16_t* dbase = dst + c1 * rs.hw * rs.c2;
          for (size_t hw = 0; hw < rs.hw; ++hw) {
            uint16_t* drow = dbase + hw * rs.c2;
            for (size_t c2 = 0; c2 < rs.c2; ++c2) {
              drow[c2] = sbase[c2 * rs.hw + hw];
            }
          }
        }
      }
    } else {
      const size_t nbytes = std::min(rs.buf.size(), static_cast<size_t>(out_tensors[k].mem->size));
      if (nbytes > 0) {
        std::memcpy(rs.buf.data(), out_tensors[k].mem->virt_addr, nbytes);
      }
    }
  }
  return 0;
}

int RknnEngine::cb_input(void* ud, rknn3_tensor* in_tensors, uint32_t n_in, LLMInputCallbackParam param) {
  auto* self = static_cast<RknnEngine*>(ud);
  for (uint32_t i = 0; i < n_in; ++i) {
    const rknn3_tensor_attr* attr = in_tensors[i].attr;
    if (!attr || !in_tensors[i].mem || !in_tensors[i].mem->virt_addr) continue;

    if (static_cast<int>(attr->index) == self->pos_ids_input_idx_ ||
        std::strcmp(attr->name, "position_ids") == 0) {
      if (attr->n_dims == 0) return -1;
      const uint32_t seq = attr->shape[attr->n_dims - 1];
      if (seq == 0) return -1;
      size_t outer = 1;
      for (uint32_t d = 0; d + 1 < attr->n_dims; ++d) {
        outer *= static_cast<size_t>(attr->shape[d]);
      }
      const int64_t base_pos = std::max<int64_t>(0, param.pos);
      if (attr->dtype == RKNN3_TENSOR_INT64) {
        if (static_cast<size_t>(in_tensors[i].mem->size) < outer * seq * sizeof(int64_t)) return -1;
        auto* dst = static_cast<int64_t*>(in_tensors[i].mem->virt_addr);
        for (size_t o = 0; o < outer; ++o) {
          for (uint32_t t = 0; t < seq; ++t) {
            dst[o * seq + t] = base_pos + static_cast<int64_t>(t);
          }
        }
      } else if (attr->dtype == RKNN3_TENSOR_INT32) {
        if (static_cast<size_t>(in_tensors[i].mem->size) < outer * seq * sizeof(int32_t)) return -1;
        auto* dst = static_cast<int32_t*>(in_tensors[i].mem->virt_addr);
        for (size_t o = 0; o < outer; ++o) {
          for (uint32_t t = 0; t < seq; ++t) {
            dst[o * seq + t] = static_cast<int32_t>(base_pos + static_cast<int64_t>(t));
          }
        }
      } else {
        return -1;
      }
      if (in_tensors[i].mem->priv_data) {
        rknn3_mem_sync(self->ctx_, in_tensors[i].mem, RKNN3_MEMORY_SYNC_TO_DEVICE);
      }
      continue;
    }

    if (attr->index < self->state_idx_by_input_.size() &&
        self->state_idx_by_input_[attr->index] >= 0) {
      const int sidx = self->state_idx_by_input_[attr->index];
      const RecurrentState& rs = self->recurrent_states_[static_cast<size_t>(sidx)];
      const size_t nbytes = std::min(rs.buf.size(), static_cast<size_t>(in_tensors[i].mem->size));
      if (nbytes > 0) {
        std::memcpy(in_tensors[i].mem->virt_addr, rs.buf.data(), nbytes);
        if (in_tensors[i].mem->priv_data) {
          rknn3_mem_sync(self->ctx_, in_tensors[i].mem, RKNN3_MEMORY_SYNC_TO_DEVICE);
        }
      }
      continue;
    }

    int c = -1;
    if (attr->index < self->rope_idx_by_tensor_.size()) {
      c = self->rope_idx_by_tensor_[attr->index];
    }
    if (c < 0) {
      for (size_t k = 0; k < self->rope_names_.size(); ++k) {
        if (std::strcmp(attr->name, self->rope_names_[k].c_str()) == 0) {
          c = static_cast<int>(k);
          break;
        }
      }
    }
    if (c < 0 || static_cast<size_t>(c) >= self->rope_slices_.size()) {
      continue;
    }
    if (attr->n_dims < 5) {
      return -1;
    }
    const RopeTensorSlice& cache = self->rope_slices_[static_cast<size_t>(c)];
    const int input_w = static_cast<int>(attr->shape[3]);
    if (param.pos < 0 || input_w <= 0 || param.pos >= cache.shape[3]) {
      std::fprintf(stderr, "[engine] rope slice out of bounds pos=%d w=%d max=%d\n",
                   param.pos, input_w, cache.shape[3]);
      return -1;
    }
    const size_t es = tensor_elem_size(cache.dtype);
    if (es == 0) {
      return -1;
    }
    const int c1_dim = cache.shape[1];
    const size_t c2_bytes = static_cast<size_t>(cache.shape[4]) * es;
    const size_t src_stride = static_cast<size_t>(cache.shape[3]) * c2_bytes;
    const size_t dst_stride = static_cast<size_t>(input_w) * c2_bytes;
    if (static_cast<size_t>(in_tensors[i].mem->size) < dst_stride * static_cast<size_t>(c1_dim)) {
      return -1;
    }
    const int copy_w = std::min(input_w, cache.shape[3] - param.pos);
    const size_t copy_bytes = static_cast<size_t>(copy_w) * c2_bytes;
    const uint8_t* src = cache.data + static_cast<size_t>(param.pos) * c2_bytes;
    uint8_t* dst = static_cast<uint8_t*>(in_tensors[i].mem->virt_addr);
    for (int c1 = 0; c1 < c1_dim; ++c1, src += src_stride, dst += dst_stride) {
      if (copy_bytes < dst_stride) {
        std::memset(dst, 0, dst_stride);
      }
      std::memcpy(dst, src, copy_bytes);
    }
    if (in_tensors[i].mem->priv_data) {
      rknn3_mem_sync(self->ctx_, in_tensors[i].mem, RKNN3_MEMORY_SYNC_TO_DEVICE);
    }
  }
  return 0;
}

int RknnEngine::cb_sampling(void* ud, float16* logits, char* logits_name) {
  (void)logits_name;
  auto* self = static_cast<RknnEngine*>(ud);
  ActiveRun* run = self->active_;
  if (!run || !run->sampler) {
    return 0;
  }
  if (run->prefill_only_chunk) {
    return 0;
  }
  if (!run->first_token_seen) {
    run->first_token_seen = true;
    run->first_token_us = now_us();
  }
  if ((++run->abort_poll_tick & 7u) == 0u &&
      (run->stop_requested || self->shutting_down_.load(std::memory_order_relaxed) ||
       (run->is_aborted && run->is_aborted()))) {
    run->stop_requested = true;
    if (!self->eos_ids_.empty()) {
      return self->eos_ids_[0];
    }
  }
  return run->sampler->sample(logits);
}

int RknnEngine::cb_result(void* ud, RKLLMResult* result, LLMCallState state) {
  auto* self = static_cast<RknnEngine*>(ud);
  ActiveRun* run = self->active_;
  if (!run) {
    return 0;
  }
  if (state == RKLLM_RUN_ERROR) {
    run->run_error = true;
    return 0;
  }
  if (run->prefill_only_chunk) {
    return 0;
  }
  if (state == RKLLM_RUN_NORMAL && result && result->num_tokens > 0 && run->parser) {
    if (run->stop_requested) {
      return 0;
    }
    if (!run->first_token_seen) {
      run->first_token_seen = true;
      run->first_token_us = now_us();
    }
    if (run->device_sampling) {
      run->gen_tokens += result->num_tokens;
      if (result->token_ids) {
        for (int32_t k = 0; k < result->num_tokens; ++k) {
          const int32_t tid = result->token_ids[k];
          run->gen_token_ids.push_back(tid);
          if (run->in_thinking) {
            if (self->think_close_id_ >= 0 && tid == self->think_close_id_) {
              run->in_thinking = false;
              run->channel_start_idx = run->gen_token_ids.size();
            } else {
              ++run->thinking_tokens;
            }
          }
        }
      }
      ++run->abort_poll_tick;
    }
    const bool suppress_stray_close =
        (run->device_sampling && run->forced_close_active && self->think_close_id_ >= 0 &&
         result->num_tokens == 1 && result->token_ids &&
         result->token_ids[0] == self->think_close_id_);
    auto is_eos_tid = [&](int32_t tid) -> bool {
      for (int e : self->eos_ids_) {
        if (tid == e) return true;
      }
      return false;
    };
    bool has_non_eos = false;
    bool has_eos = false;
    if (result->token_ids) {
      for (int32_t k = 0; k < result->num_tokens; ++k) {
        if (is_eos_tid(result->token_ids[k])) has_eos = true;
        else has_non_eos = true;
      }
    }
    std::string piece;
    if (!suppress_stray_close || has_non_eos) {
      std::lock_guard<std::mutex> lk(self->tok_mu_);
      if (result->num_tokens == 1 && result->token_ids) {
        piece = self->tokenizer_->TokenToPiece(result->token_ids[0]);
      } else if (result->token_ids) {
        piece = self->tokenizer_->Decode(result->token_ids, result->num_tokens);
      }
    }
    if (!suppress_stray_close && !piece.empty()) {
      run->parser->feed(piece);
    }
    if (has_non_eos) {
      if (!has_eos) {
        run->raw_gen_text += piece;
      } else if (result->token_ids) {
        std::vector<int32_t> non_eos;
        non_eos.reserve(static_cast<size_t>(result->num_tokens));
        for (int32_t k = 0; k < result->num_tokens; ++k) {
          if (!is_eos_tid(result->token_ids[k])) {
            non_eos.push_back(result->token_ids[k]);
          }
        }
        if (!non_eos.empty()) {
          std::lock_guard<std::mutex> lk(self->tok_mu_);
          run->raw_gen_text +=
              self->tokenizer_->Decode(non_eos.data(), static_cast<int32_t>(non_eos.size()));
        }
      }
    }
    if (run->device_sampling && !run->stop_requested) {
      const size_t ch_len = (run->gen_token_ids.size() > run->channel_start_idx)
                                ? (run->gen_token_ids.size() - run->channel_start_idx)
                                : 0;
      if (run->in_thinking && run->thinking_budget > 0 &&
          run->thinking_tokens >= run->thinking_budget && self->think_close_id_ >= 0) {
        run->thinking_budget_hit = true;
        run->stop_requested = true;
        rknn3_session_stop(self->sess_);
      } else if (detect_rep_loop(run->gen_token_ids, run->channel_start_idx, (ch_len & 7u) == 0u)) {
        run->rep_guard_hit = true;
        if (run->in_thinking && self->think_close_id_ >= 0) {
          run->thinking_budget_hit = true;
        }
        run->stop_requested = true;
        rknn3_session_stop(self->sess_);
      }
    }
    if ((run->abort_poll_tick & 7u) == 0u && !run->stop_requested &&
        (self->shutting_down_.load(std::memory_order_relaxed) ||
         (run->is_aborted && run->is_aborted()))) {
      run->stop_requested = true;
      rknn3_session_stop(self->sess_);
    }
  }
  return 0;
}

void RknnEngine::request_shutdown() {
  shutting_down_.store(true, std::memory_order_release);
  {
    std::lock_guard<std::mutex> lk(gate_mu_);
    gate_cv_.notify_all();
  }
  if (sess_) {
    rknn3_session_stop(sess_);
  }
}

int RknnEngine::prepare_request(
    const GenerateRequest& req,
    PreparedRequest& out,
    std::string& err) const {
  out = PreparedRequest{};
  out.req = req;
  out.applied_reasoning_entries = req.applied_reasoning_entries;
  const bool has_images = !req.images.empty();
  if (has_images && !has_vision_) {
    err = "multimodal image input received but --vision encoder is not loaded";
    return -1;
  }

  out.effective_prompt = req.prompt_text;
  if (uses_chatml_ && !req.enable_thinking && has_think_tags_) {
    const std::string asst_tail = "<|im_start|>assistant\n";
    if (out.effective_prompt.size() >= asst_tail.size() &&
        out.effective_prompt.compare(out.effective_prompt.size() - asst_tail.size(),
                                     asst_tail.size(), asst_tail) == 0) {
      out.effective_prompt += "<think>\n</think>\n";
    }
  }

  const int64_t tok_start_us = now_us();
  if (has_images) {
    if (static_cast<int>(vision_embed_dim_) != embedding_dim_) {
      err = "vision embedding dim does not match llm embedding dim";
      return -1;
    }
    const size_t est_img_toks = req.images.size() * static_cast<size_t>(vision_n_tokens_);
    if (est_img_toks >= static_cast<size_t>(max_ctx_)) {
      out.overflow_prompt_tokens = static_cast<int>(est_img_toks);
      out.overflow_max_ctx = max_ctx_;
      err = "request (" + std::to_string(est_img_toks) +
            " tokens) exceeds the available context size (" +
            std::to_string(max_ctx_) + " tokens)";
      return -1;
    }
    out.images.reserve(req.images.size());
    const bool use_vis_cache = !vision_fixture_active();
    for (const auto& img_url : req.images) {
      const ImageCacheKey key = hash_image_key(img_url.data(), img_url.size());
      if (use_vis_cache) {
        PreparedImage pimg;
        if (vision_cache_.get(key, pimg.cached_embeds) &&
            pimg.cached_embeds.size() == vision_output_elems_) {
          pimg.cache_key = key;
          out.images.push_back(std::move(pimg));
          continue;
        }
      }
      std::vector<uint8_t> encoded;
      if (!base64_decode(img_url, encoded)) {
        err = "failed to decode base64 image payload";
        return -1;
      }
      int iw = 0, ih = 0, ich = 0;
      if (!stbi_info_from_memory(encoded.data(), static_cast<int>(encoded.size()), &iw, &ih, &ich) ||
          iw <= 0 || ih <= 0) {
        err = "invalid image payload (unsupported or corrupt)";
        return -1;
      }
      if (static_cast<int64_t>(iw) * static_cast<int64_t>(ih) > cfg_.max_image_pixels) {
        err = "image resolution exceeds max allowed pixel budget (" +
              std::to_string(cfg_.max_image_pixels) + ")";
        return -1;
      }
      unsigned char* pixels = stbi_load_from_memory(
          encoded.data(), static_cast<int>(encoded.size()), &iw, &ih, &ich, 3);
      if (!pixels || iw <= 0 || ih <= 0) {
        if (pixels) stbi_image_free(pixels);
        err = "failed to decode image pixels";
        return -1;
      }
      PreparedImage pimg;
      pimg.orig_w = iw;
      pimg.orig_h = ih;
      pimg.cache_key = key;
      pimg.rgb.resize(static_cast<size_t>(vision_w_) * static_cast<size_t>(vision_h_) * 3u);
      resize_rgb_bilinear(pixels, iw, ih, pimg.rgb.data(), vision_w_, vision_h_);
      stbi_image_free(pixels);
      out.images.push_back(std::move(pimg));
    }
  } else {
    out.prompt_tokens = tokenize_text(out.effective_prompt);
    if (out.prompt_tokens.empty()) {
      err = "failed to tokenize prompt";
      return -1;
    }
    if (static_cast<int>(out.prompt_tokens.size()) >= max_ctx_) {
      out.overflow_prompt_tokens = static_cast<int>(out.prompt_tokens.size());
      out.overflow_max_ctx = max_ctx_;
      err = "request (" + std::to_string(out.prompt_tokens.size()) +
            " tokens) exceeds the available context size (" +
            std::to_string(max_ctx_) + " tokens)";
      return -1;
    }
  }
  out.tokenize_ms = static_cast<double>(now_us() - tok_start_us) / 1000.0;
  return 0;
}

GenerateStats RknnEngine::generate(const GenerateRequest& req, const EngineCallbacks& cb) {
  PreparedRequest prep;
  std::string err;
  if (prepare_request(req, prep, err) != 0) {
    GenerateStats st;
    st.ret = -1;
    st.error = std::move(err);
    return st;
  }
  return generate(prep, cb);
}

GenerateStats RknnEngine::generate(const PreparedRequest& prep, const EngineCallbacks& cb) {
  GenerateStats stats;
  const GenerateRequest& req = prep.req;

  if (shutting_down_.load(std::memory_order_acquire)) {
    stats.ret = -503;
    stats.error = "server is shutting down";
    return stats;
  }
  if (queue_depth_.fetch_add(1, std::memory_order_acq_rel) >= cfg_.max_queue) {
    queue_depth_.fetch_sub(1, std::memory_order_acq_rel);
    stats.ret = -503;
    stats.error = "server busy: request queue full";
    return stats;
  }

  // Acquire strict FIFO turn on the single NPU session with disconnect/shutdown awareness.
  std::unique_lock<std::mutex> lk(gate_mu_);
  const uint64_t my_ticket = next_ticket_++;
  wait_queue_.push_back(my_ticket);

  auto remove_from_wait_queue = [&]() {
    for (auto it = wait_queue_.begin(); it != wait_queue_.end(); ++it) {
      if (*it == my_ticket) {
        wait_queue_.erase(it);
        break;
      }
    }
  };

  while (true) {
    if (shutting_down_.load(std::memory_order_acquire)) {
      remove_from_wait_queue();
      lk.unlock();
      queue_depth_.fetch_sub(1, std::memory_order_acq_rel);
      gate_cv_.notify_all();
      stats.ret = -503;
      stats.error = "server is shutting down";
      return stats;
    }
    if (!engine_busy_ && !wait_queue_.empty() && wait_queue_.front() == my_ticket) {
      wait_queue_.pop_front();
      engine_busy_ = true;
      is_busy_flag_.store(true, std::memory_order_relaxed);
      break;
    }
    if (cb.is_aborted && cb.is_aborted()) {
      remove_from_wait_queue();
      lk.unlock();
      queue_depth_.fetch_sub(1, std::memory_order_acq_rel);
      gate_cv_.notify_all();
      stats.ret = -499;
      stats.error = "client disconnected while queued";
      return stats;
    }
    gate_cv_.wait_for(lk, std::chrono::milliseconds(100));
  }
  lk.unlock();

  auto release_gate = [&]() {
    std::lock_guard<std::mutex> ulk(gate_mu_);
    engine_busy_ = false;
    is_busy_flag_.store(false, std::memory_order_relaxed);
    queue_depth_.fetch_sub(1, std::memory_order_acq_rel);
    gate_cv_.notify_all();
  };

  const int req_id = ++req_seq_;
  const bool has_images = !prep.images.empty();
  std::vector<float16> combined_embeds;
  const std::vector<int32_t>* prompt_tokens_ptr = &prep.prompt_tokens;
  stats.tokenize_ms = prep.tokenize_ms;

  const int64_t mm_start_us = now_us();
  const auto npu_lock_abort = [&]() {
    return shutting_down_.load(std::memory_order_acquire) ||
           (cb.is_aborted && cb.is_aborted());
  };
  if (has_images) {
    const bool use_vis_cache = !vision_fixture_active();
    std::vector<float16> all_img_embeds;
    all_img_embeds.reserve(prep.images.size() * vision_output_elems_);
    for (const auto& pimg : prep.images) {
      if (!pimg.cached_embeds.empty() && pimg.cached_embeds.size() == vision_output_elems_) {
        append_u16_as_fp16(all_img_embeds, pimg.cached_embeds);
        continue;
      }
      std::vector<uint16_t> hit_embeds;
      if (use_vis_cache && vision_cache_.get(pimg.cache_key, hit_embeds) &&
          hit_embeds.size() == vision_output_elems_) {
        append_u16_as_fp16(all_img_embeds, hit_embeds);
        continue;
      }
      const size_t before_off = all_img_embeds.size();
      bool vis_aborted = false;
      bool vis_failed = false;
      {
        ScopedNpuLock npu_lk(native_npu_lock_fd_, use_native_device_ && cfg_.npu_lock,
                             npu_lock_abort);
        if (npu_lk.aborted()) {
          vis_aborted = true;
        } else {
          ScopedDmcBoost dmc_boost(dmc_booster_);
          if (encode_prepared_image(pimg, all_img_embeds) != 0) {
            vis_failed = true;
          }
        }
      }
      if (vis_aborted) {
        const bool down = shutting_down_.load(std::memory_order_acquire);
        stats.ret = down ? -503 : -499;
        stats.error = down ? "server is shutting down"
                           : "client disconnected while waiting for NPU lock";
        release_gate();
        return stats;
      }
      if (vis_failed) {
        stats.ret = -1;
        stats.error = "failed to encode image input";
        release_gate();
        return stats;
      }
      if (use_vis_cache && all_img_embeds.size() - before_off == vision_output_elems_) {
        vision_cache_.put(pimg.cache_key, slice_fp16_to_u16(all_img_embeds, before_off));
      }
    }

    const std::string full_ph = cfg_.vision_start + cfg_.vision_content + cfg_.vision_end;
    const std::string& delim = (prep.effective_prompt.find(full_ph) != std::string::npos)
                                   ? full_ph
                                   : cfg_.vision_start;
    std::vector<std::string> segments;
    size_t scan = 0;
    while (true) {
      size_t found = delim.empty() ? std::string::npos : prep.effective_prompt.find(delim, scan);
      if (found == std::string::npos) {
        segments.push_back(prep.effective_prompt.substr(scan));
        break;
      }
      segments.push_back(prep.effective_prompt.substr(scan, found - scan));
      scan = found + delim.size();
    }

    const std::vector<int32_t> vstart_toks = tokenize_piece(cfg_.vision_start, true);
    const std::vector<int32_t> vend_toks = tokenize_piece(cfg_.vision_end, true);
    const size_t img_slice_elems = static_cast<size_t>(vision_n_tokens_) * static_cast<size_t>(embedding_dim_);
    combined_embeds.reserve(
        (prep.images.size() * (static_cast<size_t>(vision_n_tokens_) + 8u) +
         prep.effective_prompt.size() / 2u + 32u) *
        static_cast<size_t>(embedding_dim_));
    auto append_token_embeds = [&](const std::vector<int32_t>& toks) -> bool {
      for (int32_t tid : toks) {
        size_t off = combined_embeds.size();
        combined_embeds.resize(off + static_cast<size_t>(embedding_dim_));
        if (lookup_embed_row(tid, combined_embeds.data() + off) != 0) {
          return false;
        }
      }
      return true;
    };

    for (size_t s = 0; s < segments.size(); ++s) {
      std::vector<int32_t> seg_toks = segments[s].empty() ? std::vector<int32_t>{}
                                                          : tokenize_piece(segments[s], s > 0);
      if (!segments[s].empty() && seg_toks.empty()) {
        stats.ret = -1;
        stats.error = "failed to tokenize prompt segment";
        release_gate();
        return stats;
      }
      if (!append_token_embeds(seg_toks)) {
        stats.ret = -1;
        stats.error = "embedding lookup out of range";
        release_gate();
        return stats;
      }
      if (s < prep.images.size()) {
        const std::vector<int32_t> prefix_toks =
            has_image_id_tag_
                ? tokenize_piece("<image_id>" + std::to_string(s) + "</image_id>" + cfg_.vision_start, true)
                : vstart_toks;
        if (!append_token_embeds(prefix_toks)) {
          stats.ret = -1;
          stats.error = "vision start token lookup failed";
          release_gate();
          return stats;
        }
        const float16* img_ptr = all_img_embeds.data() + s * img_slice_elems;
        combined_embeds.insert(combined_embeds.end(), img_ptr, img_ptr + img_slice_elems);
        if (!append_token_embeds(vend_toks)) {
          stats.ret = -1;
          stats.error = "vision end token lookup failed";
          release_gate();
          return stats;
        }
      }
    }
    stats.tokenize_ms += static_cast<double>(now_us() - mm_start_us) / 1000.0;
    const int total_toks = static_cast<int>(combined_embeds.size() / static_cast<size_t>(embedding_dim_));
    if (total_toks <= 0 || total_toks >= max_ctx_) {
      stats.ret = -1;
      stats.error = total_toks <= 0 ? "empty multimodal prompt" : "multimodal prompt exceeds max_context_len";
      release_gate();
      return stats;
    }
    stats.prompt_tokens = total_toks;
  } else {
    stats.prompt_tokens = static_cast<int>(prompt_tokens_ptr->size());
  }

  for (auto& rs : recurrent_states_) {
    std::fill(rs.buf.begin(), rs.buf.end(), 0);
  }

  const size_t ckpt_align = (effective_ckpt_interval_ > 0) ? static_cast<size_t>(effective_ckpt_interval_) : 0;
  const size_t min_rewind = (cfg_.min_rewind_tokens > 0) ? static_cast<size_t>(cfg_.min_rewind_tokens) : 0;
  KvPlan plan = (has_images || !recurrent_states_.empty())
                    ? KvPlan{KvMatchKind::Uncached, 0, 0, 0, true, false, 0, 0}
                    : plan_kv_prefix(
                          resident_tokens_,
                          resident_valid_,
                          ckpt_hi_,
                          *prompt_tokens_ptr,
                          cfg_.kv_enable,
                          req.cache_prompt,
                          ckpt_align,
                          min_rewind,
                          direct_rewind_align_,
                          static_cast<size_t>(cfg_.ckpt_start),
                          effective_ckpt_count_,
                          cfg_.ckpt_tail_overwrite);

  const int64_t clr_start_us = now_us();
  if (plan.need_keep_n) {
    rknn3_kvcache_clear_policy_param cp{};
    cp.keep_n_tokens.n_tokens = plan.keep_n_tokens;
    int tr = rknn3_session_clear_kvcache(sess_, RKNN3_KVCACHE_KEEP_N_TOKENS, &cp);
    if (tr != RKNN3_SUCCESS) {
      std::fprintf(stderr, "[kv] req=%d keep_n_tokens=%u failed ret=%d -> cold start\n",
                   req_id, plan.keep_n_tokens, tr);
      plan.kind = KvMatchKind::Cold;
      plan.reused_tokens = 0;
      plan.feed_offset = 0;
      plan.need_clear_all = true;
      plan.need_keep_n = false;
    }
  }
  if (plan.need_clear_all) {
    rknn3_session_clear_kvcache(sess_, RKNN3_KVCACHE_CLEAR_ALL, nullptr);
    resident_valid_ = false;
    resident_valid_atomic_.store(false, std::memory_order_release);
    resident_tokens_.clear();
    ckpt_hi_ = 0;
    {
      std::lock_guard<std::mutex> rlk(reasoning_mu_);
      reasoning_cache_.clear();
    }
  }
  stats.clear_kv_ms = static_cast<double>(now_us() - clr_start_us) / 1000.0;

  if (cb.on_start) {
    cb.on_start();
  }

  SamplingOptions sopts;
  sopts.vocab_size = vocab_size_;
  sopts.think_close_id = think_close_id_;
  sopts.linefeed_id = vocab_.linefeed_id;
  sopts.eos_ids = eos_ids_;
  sopts.start_in_thinking = req.start_in_thinking;
  sopts.thinking_budget = req.thinking_budget;
  int room = max_ctx_ - stats.prompt_tokens;
  int limit = (req.max_new_tokens > 0) ? req.max_new_tokens : cfg_.default_max_new_tokens;
  sopts.max_new_tokens = (limit > 0 && limit < room) ? limit : room;
  sopts.temperature = req.temperature;
  sopts.top_p = req.top_p;
  sopts.top_k = req.top_k;
  sopts.repeat_penalty = req.repeat_penalty;
  sopts.freq_penalty = req.freq_penalty;
  sopts.pres_penalty = req.pres_penalty;
  sopts.seed = req.seed;

  const bool want_dev_sampling =
      (cfg_.sampling_mode == "device")
          ? true
          : (cfg_.sampling_mode == "host" ? false : (req.seed == 0));
  if (want_dev_sampling != cur_device_sampling_) {
    int sret = apply_callbacks(want_dev_sampling);
    if (sret != RKNN3_SUCCESS) {
      std::fprintf(stderr, "[engine] req=%d warning: apply_callbacks(%s) failed ret=%d, keeping %s\n",
                   req_id, want_dev_sampling ? "device" : "host", sret,
                   cur_device_sampling_ ? "device" : "host");
    }
  }

  if (cur_device_sampling_) {
    rknn3_sampling_params sp{};
    if (sopts.temperature <= 0.0f || sopts.top_k == 1) {
      sp.top_k = 1;
      sp.top_p = 1.0f;
      sp.temperature = 1.0f;
    } else {
      sp.top_k = (sopts.top_k > 0) ? sopts.top_k : 0;
      sp.top_p = sopts.top_p;
      sp.temperature = sopts.temperature;
    }
    sp.repeat_penalty = sopts.repeat_penalty;
    sp.frequency_penalty = sopts.freq_penalty;
    sp.presence_penalty = sopts.pres_penalty;
    const bool changed = !has_last_dev_sampling_ ||
                         sp.top_k != last_dev_sampling_.top_k ||
                         sp.top_p != last_dev_sampling_.top_p ||
                         sp.temperature != last_dev_sampling_.temperature ||
                         sp.repeat_penalty != last_dev_sampling_.repeat_penalty ||
                         sp.frequency_penalty != last_dev_sampling_.frequency_penalty ||
                         sp.presence_penalty != last_dev_sampling_.presence_penalty;
    if (changed) {
      rknn3_llm_param p = base_llm_params_;
      p.sampling_param = sp;
      int pret = rknn3_session_set_llm_param(sess_, &p, 1);
      if (pret != RKNN3_SUCCESS) {
        std::fprintf(stderr, "[engine] req=%d warning: rknn3_session_set_llm_param failed ret=%d\n",
                     req_id, pret);
      } else {
        last_dev_sampling_ = sp;
        has_last_dev_sampling_ = true;
      }
    }
  } else {
    sampler_.reset(sopts);
  }

  ActiveRun run;
  run.self = this;
  run.sampler = &sampler_;
  run.is_aborted = cb.is_aborted;
  run.start_us = now_us();
  run.device_sampling = cur_device_sampling_;
  run.thinking_budget = req.thinking_budget;
  run.in_thinking = req.start_in_thinking;
  run.channel_start_idx = 0;
  if (run.device_sampling) {
    const int reserve_n = (sopts.max_new_tokens > 0 && sopts.max_new_tokens < 512) ? sopts.max_new_tokens : 512;
    run.gen_token_ids.reserve(static_cast<size_t>(reserve_n));
  }

  std::string gen_content_acc;
  nlohmann::json gen_tool_calls_acc = nlohmann::json::array();
  StreamCallbacks parser_cb = cb.stream;
  const bool track_reasoning_replay =
      cfg_.kv_enable && cfg_.kv_replay_reasoning && !has_images && recurrent_states_.empty() &&
      req.cache_prompt && req.enable_thinking && req.turn_prefix_hash != 0;
  if (track_reasoning_replay) {
    auto orig_content = cb.stream.on_content;
    parser_cb.on_content = [orig_content, &gen_content_acc](const std::string& s) {
      gen_content_acc += s;
      if (orig_content) orig_content(s);
    };
    auto orig_tc = cb.stream.on_tool_call;
    parser_cb.on_tool_call = [orig_tc, &gen_tool_calls_acc](const ParsedToolCall& tc) {
      gen_tool_calls_acc.push_back({
          {"function", {{"name", tc.name}, {"arguments", tc.arguments_json}}},
      });
      if (orig_tc) orig_tc(tc);
    };
  }

  const bool inline_thinking = (req.reasoning_format == "none");
  SparkStreamParser parser(
      req.start_in_thinking,
      req.parse_tools,
      parser_cb,
      inline_thinking,
      req.stops,
      [&]() {
        run.stop_requested = true;
        rknn3_session_stop(sess_);
      });
  if (!req.prefilled_prefix.empty()) {
    parser.feed(req.prefilled_prefix);
  }

  run.parser = &parser;
  active_ = &run;

  const int actual_feed_tokens =
      has_images
          ? stats.prompt_tokens
          : static_cast<int>(prompt_tokens_ptr->size() - plan.feed_offset);
  auto make_input = [&](int offset, int count) -> rknn3_llm_input {
    rknn3_llm_input in{};
    in.role = "user";
    if (has_images) {
      in.input_type = RKNN3_LLM_INPUT_EMBED;
      in.llm_input.name = "input_embeds";
      in.llm_input.embed = combined_embeds.data() + static_cast<size_t>(offset) * static_cast<size_t>(embedding_dim_);
      in.llm_input.n_tokens = static_cast<uint64_t>(count);
      in.llm_input.enable_thinking = req.enable_thinking;
    } else {
      in.input_type = RKNN3_LLM_INPUT_TOKEN;
      in.llm_input.name = "input_embeds";
      in.llm_input.tokens = const_cast<int32_t*>(prompt_tokens_ptr->data() + plan.feed_offset + offset);
      in.llm_input.n_tokens = static_cast<uint64_t>(count);
      in.llm_input.enable_thinking = req.enable_thinking;
    }
    return in;
  };

  const bool can_phase2_close =
      run.device_sampling && req.start_in_thinking &&
      think_close_id_ >= 0 && !think_close_seq_.empty();
  const auto prefill_slices = plan_prefill_chunks(
      actual_feed_tokens,
      (!has_images && cfg_.prefill_chunk_size > 0) ? cfg_.prefill_chunk_size : 0,
      prefill_chunk_len_);

  int ret = RKNN3_SUCCESS;
  int fed_tokens = 0;
  bool aborted_mid_prefill = false;
  bool had_prior_prefill_chunks = false;
  bool forced_close_dev = false;
  bool session_aborted = false;
  {
    ScopedNpuLock npu_lk(native_npu_lock_fd_, use_native_device_ && cfg_.npu_lock,
                         npu_lock_abort);
    if (npu_lk.aborted()) {
      session_aborted = true;
    } else {
      ScopedDmcBoost dmc_boost(dmc_booster_);
      for (const auto& sl : prefill_slices) {
        if (shutting_down_.load(std::memory_order_relaxed) ||
            (run.is_aborted && run.is_aborted())) {
          run.stop_requested = true;
          aborted_mid_prefill = true;
          break;
        }
        rknn3_llm_input slice_in = make_input(sl.offset, sl.count);
        rknn3_llm_infer_param slice_infer{};
        if (sl.prefill_only) {
          had_prior_prefill_chunks = true;
          slice_infer.keep_history = 1;
          slice_infer.max_new_tokens = 1;
          slice_infer.prefill_only = true;
          slice_infer.disable_sampling = true;
          run.prefill_only_chunk = true;
          ret = rknn3_session_run(sess_, &slice_in, 1, &slice_infer);
          run.prefill_only_chunk = false;
          if (ret != RKNN3_SUCCESS || run.run_error) {
            break;
          }
          fed_tokens += sl.count;
          if (cb.on_prefill_progress) {
            cb.on_prefill_progress(fed_tokens, actual_feed_tokens);
          }
        } else {
          const bool has_prior_prefill_chunks = (fed_tokens > 0);
          slice_infer.keep_history = final_slice_keep_history(
              plan.keep_history, can_phase2_close, has_prior_prefill_chunks);
          slice_infer.max_new_tokens = sopts.max_new_tokens;
          run.prefill_only_chunk = false;
          ret = rknn3_session_run(sess_, &slice_in, 1, &slice_infer);
          if (ret == RKNN3_SUCCESS && !run.run_error) {
            fed_tokens += sl.count;
          }
        }
      }

      if (!aborted_mid_prefill && run.device_sampling && run.thinking_budget_hit && !run.run_error &&
          !(run.is_aborted && run.is_aborted()) &&
          !shutting_down_.load(std::memory_order_relaxed) &&
          !think_close_seq_.empty()) {
        const int close_len = static_cast<int>(think_close_seq_.size());
        const int rem_new = sopts.max_new_tokens - run.gen_tokens - close_len;
        const int rem_ctx = max_ctx_ - (stats.prompt_tokens + run.gen_tokens + close_len) - 1;
        const int phase2_max = phase2_max_tokens_cap(rem_new, rem_ctx, req.parse_tools);
        if (phase2_max > 0) {
          parser.feed(think_close_text_);
          run.raw_gen_text += think_close_text_;
          run.gen_token_ids.insert(run.gen_token_ids.end(), think_close_seq_.begin(), think_close_seq_.end());
          run.gen_tokens += close_len;
          run.in_thinking = false;
          run.thinking_budget_hit = false;
          run.forced_close_active = true;
          run.stop_requested = false;
          run.channel_start_idx = run.gen_token_ids.size();
          forced_close_dev = true;

          rknn3_llm_input close_in{};
          close_in.role = "user";
          close_in.input_type = RKNN3_LLM_INPUT_TOKEN;
          close_in.llm_input.name = "input_embeds";
          close_in.llm_input.tokens = think_close_seq_.data();
          close_in.llm_input.n_tokens = static_cast<uint64_t>(close_len);
          close_in.llm_input.enable_thinking = false;

          rknn3_llm_infer_param infer2{};
          infer2.keep_history = 1;
          infer2.max_new_tokens = phase2_max;
          ret = rknn3_session_run(sess_, &close_in, 1, &infer2);
        }
      }

      if (plan.keep_history == 0 && had_prior_prefill_chunks) {
        rknn3_session_clear_kvcache(sess_, RKNN3_KVCACHE_CLEAR_ALL, nullptr);
      }
    }
  }
  if (session_aborted) {
    active_ = nullptr;
    const bool down = shutting_down_.load(std::memory_order_acquire);
    stats.ret = down ? -503 : -499;
    stats.error = down ? "server is shutting down"
                       : "client disconnected while waiting for NPU lock";
    release_gate();
    return stats;
  }

  int64_t end_us = now_us();
  parser.flush();
  active_ = nullptr;

  RKLLMRunState rstate{};
  const int total_gen = run.device_sampling ? run.gen_tokens : sampler_.total_generated();
  const bool stopped_cleanly =
      !aborted_mid_prefill &&
      (ret == RKNN3_SUCCESS || parser.stop_hit() || run.rep_guard_hit || run.thinking_budget_hit) &&
      !run.run_error;
  if (aborted_mid_prefill) {
    stats.ret = -499;
    stats.error = "client disconnected during prefill";
    stats.kv_kind = plan.kind;
    stats.reused_tokens = static_cast<int>(plan.reused_tokens);
    stats.prefill_tokens = fed_tokens;
    stats.prefill_ms = static_cast<double>(end_us - run.start_us) / 1000.0;
    rknn3_session_clear_kvcache(sess_, RKNN3_KVCACHE_CLEAR_ALL, nullptr);
    resident_valid_ = false;
    resident_valid_atomic_.store(false, std::memory_order_release);
    resident_tokens_.clear();
    ckpt_hi_ = 0;
    {
      std::lock_guard<std::mutex> rlk(reasoning_mu_);
      reasoning_cache_.clear();
    }
    {
      std::lock_guard<std::mutex> tlk(tok_mu_);
      tok_cache_text_.clear();
      tok_cache_tokens_.clear();
      tok_cache_bounds_.clear();
    }
  } else if (stopped_cleanly) {
    rknn3_session_query_state(sess_, &rstate);
    stats.ret = 0;
    stats.kv_kind = plan.kind;
    stats.reused_tokens = static_cast<int>(plan.reused_tokens);
    stats.prefill_tokens = actual_feed_tokens;
    stats.completion_tokens = total_gen;
    stats.thinking_tokens = run.device_sampling ? run.thinking_tokens : sampler_.thinking_tokens();
    stats.forced_answer_close = run.device_sampling ? forced_close_dev : sampler_.forced_answer_close();
    stats.veto_hits = run.device_sampling ? 0 : sampler_.veto_hits();
    stats.guard_triggered = run.device_sampling ? run.rep_guard_hit : sampler_.guard_triggered();
    if (run.first_token_seen) {
      stats.prefill_ms = static_cast<double>(run.first_token_us - run.start_us) / 1000.0;
      stats.decode_ms = static_cast<double>(end_us - run.first_token_us) / 1000.0;
    } else {
      stats.prefill_ms = static_cast<double>(end_us - run.start_us) / 1000.0;
    }

    if (parser.stop_hit()) {
      stats.finish_reason = "stop";
    } else if (parser.tool_call_count() > 0) {
      stats.finish_reason = "tool_calls";
    } else if (sopts.max_new_tokens > 0 && total_gen >= sopts.max_new_tokens) {
      stats.finish_reason = "length";
    } else {
      stats.finish_reason = "stop";
    }

    if (!has_images && recurrent_states_.empty() && req.cache_prompt && cfg_.kv_enable && !run.stop_requested) {
      resident_tokens_ = *prompt_tokens_ptr;
      const auto& gen_toks = run.device_sampling ? run.gen_token_ids : sampler_.generated_tokens();
      resident_tokens_.insert(resident_tokens_.end(), gen_toks.begin(), gen_toks.end());
      resident_valid_ = true;
      resident_valid_atomic_.store(true, std::memory_order_release);
      if (resident_tokens_.size() > ckpt_hi_) {
        ckpt_hi_ = resident_tokens_.size();
      }
      // Preserve exact NPU-generated token IDs in the incremental tokenizer cache
      // so subsequent turns hitting `reasoning_cache_` never suffer BPE
      // re-tokenization drift under non-greedy sampling (`temp > 0`).
      if (!uses_chatml_ && inc_tok_verified_ && !inc_tok_delim_.empty() &&
          !gen_toks.empty() && !run.rep_guard_hit) {
        std::lock_guard<std::mutex> tlk(tok_mu_);
        const std::vector<int32_t> delim_toks = tokenize_piece_locked(inc_tok_delim_, true);
        if (delim_toks.size() == 1 && delim_toks[0] == gen_toks.back() &&
            tok_cache_text_ == prep.effective_prompt &&
            tok_cache_tokens_.size() == prompt_tokens_ptr->size()) {
          tok_cache_text_ += run.raw_gen_text;
          tok_cache_text_ += inc_tok_delim_;
          tok_cache_tokens_.insert(tok_cache_tokens_.end(), gen_toks.begin(), gen_toks.end());
          tok_cache_bounds_.emplace_back(tok_cache_text_.size(), tok_cache_tokens_.size());
        }
      }
      if (plan.need_clear_all && !prep.applied_reasoning_entries.empty()) {
        // Re-seed reasoning entries actually baked into the freshly resident prompt so
        // clearing KV on a cold miss never drops overrides needed by subsequent turns.
        std::lock_guard<std::mutex> rlk(reasoning_mu_);
        reasoning_cache_.seed(prep.applied_reasoning_entries);
      }
      if (track_reasoning_replay && !run.in_thinking && !run.rep_guard_hit && !run.raw_gen_text.empty()) {
        std::string vis_key = canonical_assistant_visible(gen_content_acc, gen_tool_calls_acc);
        if (!vis_key.empty()) {
          std::string full_body = uses_chatml_
                                      ? (req.start_in_thinking
                                             ? ("<think>\n" + run.raw_gen_text)
                                             : ((!req.prefilled_prefix.empty() && req.enable_thinking)
                                                    ? ("<think>\n</think>\n" + req.prefilled_prefix + run.raw_gen_text)
                                                    : (req.prefilled_prefix + run.raw_gen_text)))
                                      : (req.start_in_thinking
                                             ? ("<think>" + run.raw_gen_text)
                                             : ("</think>" + req.prefilled_prefix + run.raw_gen_text));
          std::lock_guard<std::mutex> rlk(reasoning_mu_);
          reasoning_cache_.record(req.turn_prefix_hash, std::move(vis_key), std::move(full_body), gen_toks.size());
        }
      }
    } else {
      rknn3_session_clear_kvcache(sess_, RKNN3_KVCACHE_CLEAR_ALL, nullptr);
      resident_valid_ = false;
      resident_valid_atomic_.store(false, std::memory_order_release);
      resident_tokens_.clear();
      ckpt_hi_ = 0;
      {
        std::lock_guard<std::mutex> rlk(reasoning_mu_);
        reasoning_cache_.clear();
      }
      {
        std::lock_guard<std::mutex> tlk(tok_mu_);
        tok_cache_text_.clear();
        tok_cache_tokens_.clear();
        tok_cache_bounds_.clear();
      }
    }
  } else {
    stats.ret = (ret != RKNN3_SUCCESS) ? ret : -1;
    stats.error = "rknn3_session_run failed ret=" + std::to_string(stats.ret);
    rknn3_session_clear_kvcache(sess_, RKNN3_KVCACHE_CLEAR_ALL, nullptr);
    resident_valid_ = false;
    resident_valid_atomic_.store(false, std::memory_order_release);
    resident_tokens_.clear();
    ckpt_hi_ = 0;
    {
      std::lock_guard<std::mutex> rlk(reasoning_mu_);
      reasoning_cache_.clear();
    }
    {
      std::lock_guard<std::mutex> tlk(tok_mu_);
      tok_cache_text_.clear();
      tok_cache_tokens_.clear();
      tok_cache_bounds_.clear();
    }
  }

  std::fprintf(stderr,
               "[req %d] kind=%s prompt=%d lcp=%zu reused=%d feed=%d chunks=%zu gen=%d think=%d forceclose=%d repguard=%d "
               "finish=%s tok=%.1fms clr=%.1fms pf=%.1fms dc=%.1fms ret=%d (rstate pf=%llu dc=%llu total=%llu)\n",
               req_id, kv_match_kind_str(plan.kind), stats.prompt_tokens, plan.lcp_tokens, stats.reused_tokens,
               stats.prefill_tokens, prefill_slices.size(), stats.completion_tokens, stats.thinking_tokens,
               stats.forced_answer_close ? 1 : 0, stats.guard_triggered ? 1 : 0,
               stats.finish_reason.c_str(),
               stats.tokenize_ms, stats.clear_kv_ms, stats.prefill_ms, stats.decode_ms, stats.ret,
               static_cast<unsigned long long>(rstate.n_prefill_tokens),
               static_cast<unsigned long long>(rstate.n_decode_tokens),
               static_cast<unsigned long long>(rstate.n_total_tokens));

#if defined(__linux__) && defined(__GLIBC__)
  if (actual_feed_tokens >= 4096) {
    malloc_trim(0);
  }
#endif

  release_gate();
  return stats;
}

int RknnEngine::init_decision_mode() {
  rknn3_input_output_num io_num{};
  int ret = rknn3_query(ctx_, RKNN3_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num));
  if (ret != RKNN3_SUCCESS || io_num.n_output < 1) {
    std::fprintf(stderr, "[decision] RKNN3_QUERY_IN_OUT_NUM failed ret=%d out=%u\n",
                 ret, io_num.n_output);
    return ret != RKNN3_SUCCESS ? ret : -1;
  }

  rknn3_tensor_attr out_attr{};
  out_attr.index = 0;
  ret = rknn3_query(ctx_, RKNN3_QUERY_OUTPUT_ATTR, &out_attr, sizeof(out_attr));
  if (ret != RKNN3_SUCCESS) {
    std::fprintf(stderr, "[decision] RKNN3_QUERY_OUTPUT_ATTR[0] failed ret=%d\n", ret);
    return ret;
  }
  if (out_attr.n_elems != kMaxDecisionOptions) {
    std::fprintf(stderr, "[decision] unexpected output n_elems=%u (expected %zu)\n",
                 out_attr.n_elems, kMaxDecisionOptions);
    return -1;
  }
  detected_logits_name_ = out_attr.name;

  decision_output_tensor_.attr =
      static_cast<rknn3_tensor_attr*>(std::calloc(1, sizeof(rknn3_tensor_attr)));
  *decision_output_tensor_.attr = out_attr;
  decision_output_tensor_.mem = rknn3_create_mem(
      ctx_, out_attr.aligned_size, out_attr.core_id, RKNN3_FLAG_MEMORY_CACHEABLE);
  if (!decision_output_tensor_.mem) {
    std::free(decision_output_tensor_.attr);
    decision_output_tensor_.attr = nullptr;
    std::fprintf(stderr, "[decision] rknn3_create_mem output failed\n");
    return -1;
  }
  has_decision_output_tensor_ = true;

  int32_t marker_tok = -1;
  if (tokenizer_->Tokenize("<decision>", 10, &marker_tok, 1) != 1 || marker_tok < 0) {
    std::fprintf(stderr, "[decision] tokenizer failed to map '<decision>' to a single token\n");
    return -1;
  }
  decision_token_id_ = marker_tok;

  // Validate optional Vision files without loading them into RAM unless --keep-vision on.
  if (!cfg_.vision_path.empty()) {
    if (access(cfg_.vision_path.c_str(), R_OK) != 0) {
      std::fprintf(stderr, "[decision] vision model unreadable: %s\n", cfg_.vision_path.c_str());
      return -1;
    }
    if (!cfg_.vision_weight_path.empty() && access(cfg_.vision_weight_path.c_str(), R_OK) != 0) {
      std::fprintf(stderr, "[decision] vision weight unreadable: %s\n",
                   cfg_.vision_weight_path.c_str());
      return -1;
    }
    has_vision_ = true;
    if (cfg_.keep_vision) {
      ret = load_decision_vision();
      if (ret != 0) {
        return ret;
      }
    }
  }

  if (cfg_.decision_incremental) {
    rknn3_llm_param params{};
    params.logits_name = const_cast<char*>(detected_logits_name_.c_str());
    params.max_context_len = max_ctx_;
    params.vocab_info.vocab_size = vocab_size_;
    params.vocab_info.n_special_bos_id = vocab_.n_special_bos_id;
    params.vocab_info.n_special_eos_id = vocab_.n_special_eos_id;
    std::memcpy(params.vocab_info.special_bos_id, vocab_.special_bos_id,
                sizeof(vocab_.special_bos_id));
    std::memcpy(params.vocab_info.special_eos_id, vocab_.special_eos_id,
                sizeof(vocab_.special_eos_id));
    params.sampling_param.temperature = 1.0f;
    params.sampling_param.repeat_penalty = 1.0f;
    params.sampling_param.top_k = 1;
    params.sampling_param.top_p = 1.0f;
    base_llm_params_ = params;

    sess_ = rknn3_session_init(ctx_, &params, 1);
    if (!sess_) {
      std::fprintf(stderr, "[decision] persistent rknn3_session_init failed\n");
      return -1;
    }
    RKLLMCallback callbacks{};
    callbacks.embed_callback = RknnEngine::cb_embed;
    callbacks.embed_userdata = this;
    callbacks.tokenizer_callback = RknnEngine::cb_tokenizer;
    callbacks.tokenizer_userdata = this;
    callbacks.output_callback = RknnEngine::cb_decision_output;
    callbacks.output_userdata = this;
    callbacks.output_tensors = &decision_output_tensor_;
    callbacks.n_output_tensors = 1;
    callbacks.result_callback = RknnEngine::cb_decision_result;
    callbacks.result_userdata = this;
    ret = rknn3_session_set_callback(sess_, &callbacks);
    if (ret != RKNN3_SUCCESS) {
      std::fprintf(stderr, "[decision] rknn3_session_set_callback failed ret=%d\n", ret);
      rknn3_session_destroy(sess_);
      sess_ = nullptr;
      return ret;
    }
    ret = rknn3_session_set_chat_template(sess_, "", "", "");
    if (ret != RKNN3_SUCCESS) {
      std::fprintf(stderr, "[decision] rknn3_session_set_chat_template failed ret=%d\n", ret);
      rknn3_session_destroy(sess_);
      sess_ = nullptr;
      return ret;
    }
  }

  uses_chatml_ = true;
  std::fprintf(stderr,
               "[decision] ready alias=%s device=%s core_mask=0x%x ctx=%d dim=%d "
               "decision_token=%d logits=%s temp=%.4f vision=%s keep_vision=%s incremental=%s\n",
               cfg_.model_alias.c_str(), resolved_device_id_.c_str(), llm_core_mask_,
               max_ctx_, embedding_dim_, decision_token_id_, detected_logits_name_.c_str(),
               cfg_.decision_temp, has_vision_ ? "yes" : "no", cfg_.keep_vision ? "yes" : "no",
               cfg_.decision_incremental ? "yes" : "no");
  return 0;
}

int RknnEngine::load_decision_vision() {
  if (decision_vision_loaded_ && vision_ctx_) {
    return 0;
  }
  rknn3_init_extend ext{};
  char dev_buf[RKNN3_MAX_DEV_LEN]{};
  rknn3_init_extend* ext_ptr = nullptr;
  if (!use_native_device_ && !resolved_device_id_.empty()) {
    std::strncpy(dev_buf, resolved_device_id_.c_str(), sizeof(dev_buf) - 1);
    ext.device_id = dev_buf;
    ext_ptr = &ext;
  }
  int ret = rknn3_init(&vision_ctx_, ext_ptr);
  if (ret != RKNN3_SUCCESS) {
    std::fprintf(stderr, "[decision-vision] rknn3_init failed ret=%d\n", ret);
    vision_ctx_ = 0;
    return ret;
  }
  const char* vweight = cfg_.vision_weight_path.empty() ? nullptr : cfg_.vision_weight_path.c_str();
  ret = rknn3_load_model_from_path(vision_ctx_, cfg_.vision_path.c_str(), vweight);
  if (ret != RKNN3_SUCCESS) {
    std::fprintf(stderr, "[decision-vision] load failed ret=%d\n", ret);
    release_decision_vision();
    return ret;
  }
  rknn3_config vrc{};
  uint32_t vmask = cfg_.vision_core_mask;
  if (vmask == 0) {
    vmask = use_native_device_ ? 0x1u : cfg_.core_mask;
  }
  vision_core_mask_ = vmask;
  vrc.run_core_mask = vmask;
  vrc.user_mem_internal = 0;  // Independent lifecycle for on-demand load/release.
  ret = rknn3_model_init(vision_ctx_, &vrc);
  if (ret != RKNN3_SUCCESS) {
    std::fprintf(stderr, "[decision-vision] model_init failed ret=%d\n", ret);
    release_decision_vision();
    return ret;
  }
  ret = init_vision_io();
  if (ret != 0) {
    std::fprintf(stderr, "[decision-vision] init_vision_io failed ret=%d\n", ret);
    release_decision_vision();
    return ret;
  }
  decision_vision_loaded_ = true;
  return 0;
}

void RknnEngine::release_decision_vision() {
  if (!vision_ctx_ && !vision_inputs_ && !vision_outputs_) {
    decision_vision_loaded_ = false;
    return;
  }
  if (vision_inputs_) {
    for (int i = 0; i < n_vision_inputs_; ++i) {
      if (vision_inputs_[i].mem && vision_ctx_) {
        rknn3_destroy_mem(vision_ctx_, vision_inputs_[i].mem);
      }
      std::free(vision_inputs_[i].attr);
    }
    std::free(vision_inputs_);
    vision_inputs_ = nullptr;
    n_vision_inputs_ = 0;
  }
  if (vision_outputs_) {
    for (int i = 0; i < n_vision_outputs_; ++i) {
      if (vision_outputs_[i].mem && vision_ctx_) {
        rknn3_destroy_mem(vision_ctx_, vision_outputs_[i].mem);
      }
      std::free(vision_outputs_[i].attr);
    }
    std::free(vision_outputs_);
    vision_outputs_ = nullptr;
    n_vision_outputs_ = 0;
  }
  if (vision_ctx_) {
    rknn3_destroy(vision_ctx_);
    vision_ctx_ = 0;
  }
  decision_vision_loaded_ = false;
  // Preserve `has_vision_ = true` when vision model files remain configured on disk.
  if (!cfg_.vision_path.empty() && is_decision_mode()) {
    has_vision_ = true;
  }
}

int RknnEngine::cb_decision_output(
    void* ud,
    rknn3_tensor* out_tensors,
    uint32_t n_out,
    LLMOutputCallbackState state) {
  auto* self = static_cast<RknnEngine*>(ud);
  if (state != RKLLM_OUTPUT_CALLBACK_PREFILL_FINISHED) {
    return 0;
  }
  if (n_out != 1 || !out_tensors || !out_tensors[0].attr || !out_tensors[0].mem ||
      out_tensors[0].attr->n_elems != kMaxDecisionOptions) {
    self->decision_callback_error_ = true;
    return -1;
  }
  for (size_t i = 0; i < kMaxDecisionOptions; ++i) {
    float v = 0.0f;
    if (out_tensors[0].attr->dtype == RKNN3_TENSOR_FLOAT16) {
      v = fp16_to_fp32(static_cast<const float16*>(out_tensors[0].mem->virt_addr)[i]);
    } else if (out_tensors[0].attr->dtype == RKNN3_TENSOR_FLOAT32) {
      v = static_cast<const float*>(out_tensors[0].mem->virt_addr)[i];
    } else {
      self->decision_callback_error_ = true;
      return -1;
    }
    if (!std::isfinite(v)) {
      self->decision_callback_error_ = true;
      return -1;
    }
    self->decision_logits_[i] = v;
  }
  self->decision_received_ = true;
  return 0;
}

int RknnEngine::cb_decision_result(void* ud, RKLLMResult* result, LLMCallState state) {
  (void)result;
  if (state == RKLLM_RUN_ERROR) {
    static_cast<RknnEngine*>(ud)->decision_callback_error_ = true;
  }
  return 0;
}

DecisionRunResult RknnEngine::run_decision(
    const nlohmann::ordered_json& req_body,
    const std::function<bool()>& is_aborted) {
  if (d1_decision_mode_) {
    return run_d1_decision(req_body, is_aborted);
  }
  DecisionRunResult res;
  if (!is_decision_mode()) {
    res.http_status = 501;
    res.error = "server is not running in decision mode";
    return res;
  }

  const int64_t t_start_us = now_us();
  ParsedDecisionRequest parsed;
  std::string err;
  if (!parse_systemone_request(req_body, cfg_.decision_temp, parsed, err)) {
    res.http_status = 400;
    res.error = std::move(err);
    return res;
  }
  if (!parsed.image_data_urls.empty() && !has_vision_) {
    res.http_status = 400;
    res.error = "vision model not configured on this decision server";
    return res;
  }

  // Decode base64 images on CPU before acquiring the NPU gate (with LRU cache lookup).
  struct RawDecodedImage {
    int w = 0;
    int h = 0;
    ImageCacheKey key{};
    bool cached = false;
    std::vector<uint16_t> embeds;
    unsigned char* pixels = nullptr;
    RawDecodedImage() = default;
    RawDecodedImage(const RawDecodedImage&) = delete;
    RawDecodedImage& operator=(const RawDecodedImage&) = delete;
    RawDecodedImage(RawDecodedImage&& o) noexcept
        : w(o.w),
          h(o.h),
          key(o.key),
          cached(o.cached),
          embeds(std::move(o.embeds)),
          pixels(o.pixels) {
      o.pixels = nullptr;
    }
    RawDecodedImage& operator=(RawDecodedImage&& o) noexcept {
      if (this != &o) {
        if (pixels) stbi_image_free(pixels);
        w = o.w;
        h = o.h;
        key = o.key;
        cached = o.cached;
        embeds = std::move(o.embeds);
        pixels = o.pixels;
        o.pixels = nullptr;
      }
      return *this;
    }
    ~RawDecodedImage() {
      if (pixels) stbi_image_free(pixels);
    }
  };
  const bool use_vis_cache = !vision_fixture_active();
  bool any_uncached_img = false;
  std::vector<RawDecodedImage> decoded_images;
  decoded_images.reserve(parsed.image_data_urls.size());
  for (const auto& img_url : parsed.image_data_urls) {
    RawDecodedImage raw;
    raw.key = hash_image_key(img_url.data(), img_url.size());
    if (use_vis_cache && vision_cache_.get(raw.key, raw.embeds) &&
        !raw.embeds.empty() &&
        (vision_output_elems_ == 0 || raw.embeds.size() == vision_output_elems_)) {
      raw.cached = true;
      decoded_images.push_back(std::move(raw));
      continue;
    }
    std::vector<uint8_t> encoded;
    if (!base64_decode(img_url, encoded)) {
      res.http_status = 400;
      res.error = "failed to decode base64 image payload";
      return res;
    }
    int iw = 0, ih = 0, ich = 0;
    if (!stbi_info_from_memory(encoded.data(), static_cast<int>(encoded.size()), &iw, &ih, &ich) ||
        iw <= 0 || ih <= 0) {
      res.http_status = 400;
      res.error = "invalid image payload (unsupported or corrupt)";
      return res;
    }
    if (static_cast<int64_t>(iw) * static_cast<int64_t>(ih) > cfg_.max_image_pixels) {
      res.http_status = 400;
      res.error = "image resolution exceeds max allowed pixel budget";
      return res;
    }
    unsigned char* pixels =
        stbi_load_from_memory(encoded.data(), static_cast<int>(encoded.size()), &iw, &ih, &ich, 3);
    if (!pixels || iw <= 0 || ih <= 0) {
      if (pixels) stbi_image_free(pixels);
      res.http_status = 400;
      res.error = "failed to decode image pixels";
      return res;
    }
    raw.w = iw;
    raw.h = ih;
    raw.pixels = pixels;
    any_uncached_img = true;
    decoded_images.push_back(std::move(raw));
  }

  if (shutting_down_.load(std::memory_order_acquire)) {
    res.http_status = 503;
    res.error = "server is shutting down";
    return res;
  }
  if (queue_depth_.fetch_add(1, std::memory_order_acq_rel) >= cfg_.max_queue) {
    queue_depth_.fetch_sub(1, std::memory_order_acq_rel);
    res.http_status = 503;
    res.error = "server busy: request queue full";
    return res;
  }

  std::unique_lock<std::mutex> lk(gate_mu_);
  const uint64_t my_ticket = next_ticket_++;
  wait_queue_.push_back(my_ticket);
  bool cancelled_waiting = false;
  while ((engine_busy_ || wait_queue_.front() != my_ticket) &&
         !shutting_down_.load(std::memory_order_acquire)) {
    if (is_aborted && is_aborted()) {
      cancelled_waiting = true;
      break;
    }
    gate_cv_.wait_for(lk, std::chrono::milliseconds(50));
  }
  if (cancelled_waiting || shutting_down_.load(std::memory_order_acquire)) {
    wait_queue_.erase(std::remove(wait_queue_.begin(), wait_queue_.end(), my_ticket),
                      wait_queue_.end());
    queue_depth_.fetch_sub(1, std::memory_order_acq_rel);
    lk.unlock();
    gate_cv_.notify_all();
    res.http_status = shutting_down_.load(std::memory_order_acquire) ? 503 : 499;
    res.error = shutting_down_.load(std::memory_order_acquire) ? "server shutting down"
                                                               : "client disconnected";
    return res;
  }
  wait_queue_.pop_front();
  engine_busy_ = true;
  is_busy_flag_.store(true, std::memory_order_relaxed);
  lk.unlock();

  auto release_gate = [&]() {
    std::lock_guard<std::mutex> glk(gate_mu_);
    engine_busy_ = false;
    is_busy_flag_.store(false, std::memory_order_relaxed);
    queue_depth_.fetch_sub(1, std::memory_order_acq_rel);
    gate_cv_.notify_all();
  };

  double vision_load_ms = 0.0;
  double vision_run_ms = 0.0;
  double prefill_ms = 0.0;
  std::vector<float16> all_img_embeds;

  const auto npu_lock_abort = [&]() {
    return shutting_down_.load(std::memory_order_acquire) ||
           (is_aborted && is_aborted());
  };

  if (!decoded_images.empty()) {
    if (any_uncached_img) {
      const int64_t tv0 = now_us();
      const bool was_loaded = decision_vision_loaded_;
      if (load_decision_vision() != 0) {
        release_gate();
        res.http_status = 500;
        res.error = "failed to load vision model";
        return res;
      }
      if (!was_loaded) {
        vision_load_ms = static_cast<double>(now_us() - tv0) / 1000.0;
      }
      if (static_cast<int>(vision_embed_dim_) != embedding_dim_) {
        if (!cfg_.keep_vision) release_decision_vision();
        release_gate();
        res.http_status = 500;
        res.error = "vision embedding dim does not match llm embedding dim";
        return res;
      }
    }
    const int64_t tvr0 = now_us();
    size_t per_img_elems = vision_output_elems_;
    if (per_img_elems == 0) {
      for (const auto& raw : decoded_images) {
        if (raw.cached && !raw.embeds.empty()) {
          per_img_elems = raw.embeds.size();
          break;
        }
      }
    }
    all_img_embeds.reserve(decoded_images.size() * per_img_elems);
    for (const auto& raw : decoded_images) {
      if (raw.cached && (vision_output_elems_ == 0 || raw.embeds.size() == vision_output_elems_)) {
        append_u16_as_fp16(all_img_embeds, raw.embeds);
        continue;
      }
      std::vector<uint16_t> hit_embeds;
      if (use_vis_cache && vision_cache_.get(raw.key, hit_embeds) &&
          hit_embeds.size() == vision_output_elems_) {
        append_u16_as_fp16(all_img_embeds, hit_embeds);
        continue;
      }
      PreparedImage pimg;
      pimg.orig_w = raw.w;
      pimg.orig_h = raw.h;
      pimg.rgb.resize(static_cast<size_t>(vision_w_) * static_cast<size_t>(vision_h_) * 3u);
      resize_rgb_bilinear(raw.pixels, raw.w, raw.h, pimg.rgb.data(), vision_w_, vision_h_);
      const size_t before_off = all_img_embeds.size();
      bool vis_aborted = false;
      bool vis_failed = false;
      {
        ScopedNpuLock npu_lk(native_npu_lock_fd_, use_native_device_ && cfg_.npu_lock,
                             npu_lock_abort);
        if (npu_lk.aborted()) {
          vis_aborted = true;
        } else {
          ScopedDmcBoost dmc_boost(dmc_booster_);
          if (encode_prepared_image(pimg, all_img_embeds) != 0) {
            vis_failed = true;
          }
        }
      }
      if (vis_aborted) {
        if (any_uncached_img && !cfg_.keep_vision) release_decision_vision();
        release_gate();
        const bool down = shutting_down_.load(std::memory_order_acquire);
        res.http_status = down ? 503 : 499;
        res.error = down ? "server shutting down" : "client disconnected";
        return res;
      }
      if (vis_failed) {
        if (any_uncached_img && !cfg_.keep_vision) release_decision_vision();
        release_gate();
        res.http_status = 500;
        res.error = "failed to encode decision image";
        return res;
      }
      if (use_vis_cache && all_img_embeds.size() - before_off == vision_output_elems_) {
        vision_cache_.put(raw.key, slice_fp16_to_u16(all_img_embeds, before_off));
      }
    }
    vision_run_ms = static_cast<double>(now_us() - tvr0) / 1000.0;
    if (any_uncached_img && !cfg_.keep_vision) {
      release_decision_vision();
    }
  }

  std::string prompt;
  if (!build_intern_decision_prompt(parsed, static_cast<uint32_t>(vision_n_tokens_), prompt, err)) {
    release_gate();
    res.http_status = 400;
    res.error = std::move(err);
    return res;
  }

  std::vector<int32_t> tokens(static_cast<size_t>(max_ctx_), 0);
  int count = 0;
  {
    std::lock_guard<std::mutex> tlk(tok_mu_);
    count = tokenizer_->Tokenize(prompt.c_str(), static_cast<int32_t>(prompt.size()),
                                 tokens.data(), max_ctx_);
  }
  if (count <= 0 || count > max_ctx_) {
    release_gate();
    res.http_status = 400;
    res.error = "decision prompt exceeds max context length (" + std::to_string(max_ctx_) + ")";
    return res;
  }

  std::vector<int> positions;
  for (int i = 0; i < count; ++i) {
    if (tokens[static_cast<size_t>(i)] == decision_token_id_) {
      positions.push_back(i);
    }
  }
  if (positions.size() != parsed.fields.size()) {
    release_gate();
    res.http_status = 500;
    res.error = "decision token count mismatch (" + std::to_string(positions.size()) +
                " != " + std::to_string(parsed.fields.size()) + ")";
    return res;
  }

  nlohmann::ordered_json answers = nlohmann::ordered_json::object();
  if (cfg_.decision_incremental && sess_) {
    std::vector<DecisionPrefillSlice> slices;
    if (!plan_decision_slices(positions, count, slices, err)) {
      release_gate();
      res.http_status = 500;
      res.error = std::move(err);
      return res;
    }
    const bool multi_field = parsed.fields.size() > 1;
    bool kv_dirty = false;
    struct KvClearGuard {
      rknn3_session* sess;
      bool* dirty;
      ~KvClearGuard() {
        if (sess && dirty && *dirty) {
          rknn3_session_clear_kvcache(sess, RKNN3_KVCACHE_CLEAR_ALL, nullptr);
          *dirty = false;
        }
      }
    };
    int inc_err_status = 0;
    std::string inc_err_msg;
    {
      ScopedNpuLock npu_lk(native_npu_lock_fd_, use_native_device_ && cfg_.npu_lock, npu_lock_abort);
      if (npu_lk.aborted()) {
        const bool down = shutting_down_.load(std::memory_order_acquire);
        inc_err_status = down ? 503 : 499;
        inc_err_msg = down ? "server shutting down" : "client disconnected";
      } else {
        ScopedDmcBoost dmc_boost(dmc_booster_);
        KvClearGuard kv_guard{sess_, &kv_dirty};

        for (size_t fi = 0; fi < parsed.fields.size(); ++fi) {
          if (is_aborted && is_aborted()) {
            inc_err_status = 499;
            inc_err_msg = "client disconnected";
            break;
          }

          const DecisionPrefillSlice& sl = slices[fi];
          decision_received_ = false;
          decision_callback_error_ = false;

          rknn3_llm_input input{};
          if (sl.is_first && !decoded_images.empty()) {
            input.input_type = RKNN3_LLM_INPUT_MULTIMODAL;
            input.multimodal_input.name = "input_embeds";
            input.multimodal_input.tokens = tokens.data();
            input.multimodal_input.n_tokens = sl.count;
            input.multimodal_input.image.image_embed = all_img_embeds.data();
            input.multimodal_input.image.n_image = static_cast<int>(decoded_images.size());
            input.multimodal_input.image.n_image_tokens = vision_n_tokens_;
            input.multimodal_input.image.image_width = static_cast<uint32_t>(vision_w_);
            input.multimodal_input.image.image_height = static_cast<uint32_t>(vision_h_);
            input.multimodal_input.image.image_start = "<|vision_start|>";
            input.multimodal_input.image.image_end = "<|vision_end|>";
            input.multimodal_input.image.image_content = "<|image_pad|>";
          } else {
            input.input_type = RKNN3_LLM_INPUT_TOKEN;
            input.llm_input.name = "input";
            input.llm_input.tokens = tokens.data() + sl.offset;
            input.llm_input.n_tokens = sl.count;
          }

          rknn3_llm_infer_param infer{};
          // Multi-field requests MUST keep_history=1 on every slice (including the last)
          // because RKNN3 discards prior KV chunks when keep_history=0 is passed on a
          // continuation slice; KvClearGuard resets the session KV cache right after.
          infer.keep_history = multi_field ? 1 : 0;
          infer.max_new_tokens = 1;
          infer.prefill_only = true;
          infer.disable_sampling = true;
          if (multi_field) {
            kv_dirty = true;
          }

          const int64_t tf0 = now_us();
          int ret = rknn3_session_run(sess_, &input, 1, &infer);
          prefill_ms += static_cast<double>(now_us() - tf0) / 1000.0;

          if (ret != RKNN3_SUCCESS || !decision_received_ || decision_callback_error_) {
            kv_dirty = true;
            inc_err_status = 500;
            inc_err_msg = "decision incremental inference failed ret=" + std::to_string(ret);
            break;
          }

          nlohmann::ordered_json ans;
          const DecisionAnswerOptions ans_opts{parsed.score_readout, parsed.abstain_below};
          if (!build_systemone_answer(parsed.fields[fi], decision_logits_, parsed.temperature, ans, err, ans_opts)) {
            inc_err_status = 500;
            inc_err_msg = std::move(err);
            break;
          }
          answers[parsed.fields[fi].key] = std::move(ans);
        }
      }
    }
    if (inc_err_status != 0) {
      release_gate();
      res.http_status = inc_err_status;
      res.error = std::move(inc_err_msg);
      return res;
    }
  } else {
    for (size_t fi = 0; fi < parsed.fields.size(); ++fi) {
      if (is_aborted && is_aborted()) {
        release_gate();
        res.http_status = 499;
        res.error = "client disconnected";
        return res;
      }

      rknn3_llm_param params{};
      params.logits_name = const_cast<char*>(detected_logits_name_.c_str());
      params.max_context_len = max_ctx_;
      params.vocab_info.vocab_size = vocab_size_;
      params.vocab_info.n_special_bos_id = vocab_.n_special_bos_id;
      params.vocab_info.n_special_eos_id = vocab_.n_special_eos_id;
      std::memcpy(params.vocab_info.special_bos_id, vocab_.special_bos_id,
                  sizeof(vocab_.special_bos_id));
      std::memcpy(params.vocab_info.special_eos_id, vocab_.special_eos_id,
                  sizeof(vocab_.special_eos_id));
      params.sampling_param.temperature = 1.0f;
      params.sampling_param.repeat_penalty = 1.0f;
      params.sampling_param.top_k = 1;
      params.sampling_param.top_p = 1.0f;

      RKLLMCallback callbacks{};
      callbacks.embed_callback = RknnEngine::cb_embed;
      callbacks.embed_userdata = this;
      callbacks.tokenizer_callback = RknnEngine::cb_tokenizer;
      callbacks.tokenizer_userdata = this;
      callbacks.output_callback = RknnEngine::cb_decision_output;
      callbacks.output_userdata = this;
      callbacks.output_tensors = &decision_output_tensor_;
      callbacks.n_output_tensors = 1;
      callbacks.result_callback = RknnEngine::cb_decision_result;
      callbacks.result_userdata = this;

      decision_received_ = false;
      decision_callback_error_ = false;

      const int64_t tf0 = now_us();
      rknn3_session* s = rknn3_session_init(ctx_, &params, 1);
      if (!s) {
        release_gate();
        res.http_status = 500;
        res.error = "rknn3_session_init failed for decision field";
        return res;
      }
      int ret = rknn3_session_set_callback(s, &callbacks);
      if (ret != RKNN3_SUCCESS) {
        rknn3_session_destroy(s);
        release_gate();
        res.http_status = 500;
        res.error = "rknn3_session_set_callback failed ret=" + std::to_string(ret);
        return res;
      }

      rknn3_llm_input input{};
      if (!decoded_images.empty()) {
        input.input_type = RKNN3_LLM_INPUT_MULTIMODAL;
        input.multimodal_input.name = "input_embeds";
        input.multimodal_input.tokens = tokens.data();
        input.multimodal_input.n_tokens = positions[fi];
        input.multimodal_input.image.image_embed = all_img_embeds.data();
        input.multimodal_input.image.n_image = static_cast<int>(decoded_images.size());
        input.multimodal_input.image.n_image_tokens = vision_n_tokens_;
        input.multimodal_input.image.image_width = static_cast<uint32_t>(vision_w_);
        input.multimodal_input.image.image_height = static_cast<uint32_t>(vision_h_);
        input.multimodal_input.image.image_start = "<|vision_start|>";
        input.multimodal_input.image.image_end = "<|vision_end|>";
        input.multimodal_input.image.image_content = "<|image_pad|>";
      } else {
        input.input_type = RKNN3_LLM_INPUT_TOKEN;
        input.llm_input.name = "input";
        input.llm_input.tokens = tokens.data();
        input.llm_input.n_tokens = positions[fi];
      }

      rknn3_llm_infer_param infer{};
      infer.keep_history = 0;
      infer.max_new_tokens = 1;
      infer.prefill_only = true;
      infer.disable_sampling = true;

      ret = RKNN3_SUCCESS;
      int destroy_ret = RKNN3_SUCCESS;
      bool run_aborted = false;
      {
        ScopedNpuLock npu_lk(native_npu_lock_fd_, use_native_device_ && cfg_.npu_lock,
                             npu_lock_abort);
        if (npu_lk.aborted()) {
          run_aborted = true;
        } else {
          ScopedDmcBoost dmc_boost(dmc_booster_);
          ret = rknn3_session_run(s, &input, 1, &infer);
          destroy_ret = rknn3_session_destroy(s);
        }
      }
      if (run_aborted) {
        rknn3_session_destroy(s);
        release_gate();
        const bool down = shutting_down_.load(std::memory_order_acquire);
        res.http_status = down ? 503 : 499;
        res.error = down ? "server shutting down" : "client disconnected";
        return res;
      }
      prefill_ms += static_cast<double>(now_us() - tf0) / 1000.0;

      if (ret != RKNN3_SUCCESS || destroy_ret != RKNN3_SUCCESS ||
          !decision_received_ || decision_callback_error_) {
        release_gate();
        res.http_status = 500;
        res.error = "decision inference failed ret=" + std::to_string(ret);
        return res;
      }

      nlohmann::ordered_json ans;
      const DecisionAnswerOptions ans_opts{parsed.score_readout, parsed.abstain_below};
      if (!build_systemone_answer(parsed.fields[fi], decision_logits_, parsed.temperature, ans, err, ans_opts)) {
        release_gate();
        res.http_status = 500;
        res.error = std::move(err);
        return res;
      }
      answers[parsed.fields[fi].key] = std::move(ans);
    }
  }

  const uint64_t seq = ++decision_seq_;
  const double total_ms = static_cast<double>(now_us() - t_start_us) / 1000.0;
  std::fprintf(stderr,
               "[sysone %llu] inc=%d fields=%zu images=%zu tokens=%d temp=%.4f vis_load=%.1fms vis_run=%.1fms pf=%.1fms total=%.1fms\n",
               static_cast<unsigned long long>(seq), cfg_.decision_incremental ? 1 : 0,
               parsed.fields.size(), decoded_images.size(),
               count, parsed.temperature, vision_load_ms, vision_run_ms, prefill_ms, total_ms);

#if defined(__linux__) && defined(__GLIBC__)
  if (!decoded_images.empty() && !cfg_.keep_vision) {
    malloc_trim(0);
  }
#endif

  release_gate();

  res.http_status = 200;
  res.body = {
      {"id", "sysone-rk-" + std::to_string(seq)},
      {"model", cfg_.model_alias},
      {"answers", std::move(answers)},
      {"usage", {{"input_tokens", count}, {"output_tokens", 0}}},
      {"timings",
       {
           {"incremental", cfg_.decision_incremental},
           {"n_fields", parsed.fields.size()},
           {"vision_load_ms", vision_load_ms},
           {"vision_run_ms", vision_run_ms},
           {"prefill_ms", prefill_ms},
           {"total_ms", total_ms},
       }},
  };
  return res;
}

std::vector<int> RknnEngine::d1_buckets() const {
  std::vector<int> out;
  out.reserve(d1_text_buckets_.size());
  for (const auto& b : d1_text_buckets_) out.push_back(b.seq_len);
  return out;
}

static bool detect_d1_vision_geometry(const rknn3_tensor_attr& in_attr,
                                      const rknn3_tensor_attr& out_attr,
                                      int& vis_size,
                                      int& vis_patches,
                                      int& img_tokens) {
  const uint32_t np = (in_attr.n_dims == 3) ? in_attr.shape[1] : in_attr.shape[0];
  const uint32_t nt = (out_attr.n_dims == 3) ? out_attr.shape[1] : out_attr.shape[0];
  if (np == 0 || nt == 0) {
    std::fprintf(stderr, "[d1-vis] invalid vision tensor dims np=%u nt=%u\n", np, nt);
    return false;
  }
  const int grid = static_cast<int>(std::llround(std::sqrt(static_cast<double>(np))));
  if (grid <= 0 || grid * grid != static_cast<int>(np) || (grid % 2) != 0 ||
      (grid / 2) * (grid / 2) != static_cast<int>(nt)) {
    std::fprintf(stderr,
                 "[d1-vis] unsupported vision geometry: patches=%u tokens=%u (grid=%d)\n",
                 np, nt, grid);
    return false;
  }
  vis_size = grid * 16;
  vis_patches = static_cast<int>(np);
  img_tokens = static_cast<int>(nt);
  return true;
}

static void d1_log_tensor_attr(const char* prefix, const rknn3_tensor_attr& a) {
  std::fprintf(stderr, "%s name=%s dims=[", prefix, a.name);
  for (uint32_t i = 0; i < a.n_dims; ++i) {
    std::fprintf(stderr, "%s%u", i ? "," : "", a.shape[i]);
  }
  std::fprintf(stderr, "] stride=[");
  for (uint32_t i = 0; i < a.n_stride; ++i) {
    std::fprintf(stderr, "%s%llu", i ? "," : "", static_cast<unsigned long long>(a.stride[i]));
  }
  std::fprintf(stderr, "] layout=%d dtype=%d elems=%u aligned=%llu core=%d\n",
               static_cast<int>(a.layout), static_cast<int>(a.dtype),
               a.n_elems, static_cast<unsigned long long>(a.aligned_size), a.core_id);
}

int RknnEngine::load_d1_rope_safetensors(const std::string& path) {
  int fd = open(path.c_str(), O_RDONLY);
  if (fd < 0) {
    std::fprintf(stderr, "[d1] failed to open rope safetensors: %s\n", path.c_str());
    return -1;
  }
  struct stat st {};
  if (fstat(fd, &st) < 0 || st.st_size < 16) {
    close(fd);
    std::fprintf(stderr, "[d1] invalid rope safetensors stat: %s\n", path.c_str());
    return -1;
  }
  size_t fsz = static_cast<size_t>(st.st_size);
  void* map = mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
  close(fd);
  if (map == MAP_FAILED) {
    std::fprintf(stderr, "[d1] mmap rope safetensors failed: %s\n", path.c_str());
    return -1;
  }
  uint64_t hdr_len = 0;
  std::memcpy(&hdr_len, map, sizeof(hdr_len));
  if (hdr_len == 0 || hdr_len > fsz - sizeof(hdr_len)) {
    munmap(map, fsz);
    std::fprintf(stderr, "[d1] invalid rope safetensors header len\n");
    return -1;
  }
  const char* hdr_json = static_cast<const char*>(map) + sizeof(hdr_len);
  const uint8_t* data_base = static_cast<const uint8_t*>(map) + sizeof(hdr_len) + hdr_len;
  const char* kNames[4] = {"cos_full", "sin_full", "cos_sliding", "sin_sliding"};
  constexpr size_t kRowBytes = 128u * 2u;  // FP16 [128]
  d1_rope_bufs_.assign(4, {});
  try {
    auto j = nlohmann::json::parse(hdr_json, hdr_json + hdr_len);
    size_t ref_bytes = 0;
    for (int i = 0; i < 4; ++i) {
      const auto& entry = j.at(kNames[i]);
      auto offsets = entry.at("data_offsets").get<std::vector<int64_t>>();
      if (offsets.size() != 2 || offsets[0] < 0 || offsets[1] < offsets[0]) {
        throw std::runtime_error(std::string("bad data_offsets for ") + kNames[i]);
      }
      size_t nbytes = static_cast<size_t>(offsets[1] - offsets[0]);
      if (nbytes == 0 || (nbytes % kRowBytes) != 0 ||
          static_cast<size_t>(offsets[1]) > fsz - sizeof(hdr_len) - hdr_len) {
        throw std::runtime_error(std::string("unexpected size for ") + kNames[i]);
      }
      if (i == 0) ref_bytes = nbytes;
      else if (nbytes != ref_bytes) {
        throw std::runtime_error(std::string("mismatched rope table size for ") + kNames[i]);
      }
      d1_rope_bufs_[static_cast<size_t>(i)].assign(data_base + offsets[0], data_base + offsets[1]);
    }
  } catch (const std::exception& e) {
    munmap(map, fsz);
    std::fprintf(stderr, "[d1] failed parsing rope safetensors: %s\n", e.what());
    return -1;
  }
  munmap(map, fsz);
  return 0;
}

static int d1_mem_sync_bucket(rknn3_context ctx,
                              rknn3_tensor_mem* mem,
                              rknn3_mem_sync_mode mode,
                              uint64_t active_bytes) {
  using MemSyncRangeFn = int (*)(rknn3_context, rknn3_tensor_mem*, rknn3_mem_sync_mode,
                                 uint64_t, uint64_t);
  static MemSyncRangeFn s_range_fn = []() -> MemSyncRangeFn {
    return reinterpret_cast<MemSyncRangeFn>(dlsym(RTLD_DEFAULT, "rknn3_mem_sync_range"));
  }();
  if (s_range_fn && mem) {
    const uint64_t len = (active_bytes + 63u) & ~uint64_t{63u};
    if (len > 0 && len < mem->size) {
      int rc = s_range_fn(ctx, mem, mode, 0, len);
      if (rc == RKNN3_SUCCESS) return rc;
    }
  }
  return rknn3_mem_sync(ctx, mem, mode);
}

static int d1_query_io_attrs(rknn3_context ctx,
                             const char* tag,
                             std::vector<rknn3_tensor_attr>& in_attrs,
                             std::vector<rknn3_tensor_attr>& out_attrs) {
  rknn3_input_output_num io_num{};
  int ret = rknn3_query(ctx, RKNN3_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num));
  if (ret != RKNN3_SUCCESS || io_num.n_input == 0 || io_num.n_output == 0) {
    std::fprintf(stderr, "[d1-%s] RKNN3_QUERY_IN_OUT_NUM failed ret=%d in=%u out=%u\n",
                 tag, ret, io_num.n_input, io_num.n_output);
    return ret != RKNN3_SUCCESS ? ret : -1;
  }
  in_attrs.resize(io_num.n_input);
  out_attrs.resize(io_num.n_output);
  for (uint32_t i = 0; i < io_num.n_input; ++i) {
    in_attrs[i] = {};
    in_attrs[i].index = i;
    ret = rknn3_query(ctx, RKNN3_QUERY_INPUT_ATTR, &in_attrs[i], sizeof(rknn3_tensor_attr));
    if (ret != RKNN3_SUCCESS) {
      std::fprintf(stderr, "[d1-%s] RKNN3_QUERY_INPUT_ATTR[%u] failed ret=%d\n", tag, i, ret);
      return ret;
    }
  }
  for (uint32_t i = 0; i < io_num.n_output; ++i) {
    out_attrs[i] = {};
    out_attrs[i].index = i;
    ret = rknn3_query(ctx, RKNN3_QUERY_OUTPUT_ATTR, &out_attrs[i], sizeof(rknn3_tensor_attr));
    if (ret != RKNN3_SUCCESS) {
      std::fprintf(stderr, "[d1-%s] RKNN3_QUERY_OUTPUT_ATTR[%u] failed ret=%d\n", tag, i, ret);
      return ret;
    }
  }
  return 0;
}

int RknnEngine::load_d1_vision_on_demand() {
  if (decision_vision_loaded_ && vision_ctx_) return 0;
  rknn3_init_extend ext{};
  char dev_buf[RKNN3_MAX_DEV_LEN]{};
  rknn3_init_extend* ext_ptr = nullptr;
  if (!use_native_device_ && !resolved_device_id_.empty()) {
    std::strncpy(dev_buf, resolved_device_id_.c_str(), sizeof(dev_buf) - 1);
    ext.device_id = dev_buf;
    ext_ptr = &ext;
  }
  int ret = rknn3_init(&vision_ctx_, ext_ptr);
  if (ret != RKNN3_SUCCESS) {
    std::fprintf(stderr, "[d1-vis] rknn3_init failed ret=%d\n", ret);
    vision_ctx_ = 0;
    return ret;
  }
  const char* vweight = cfg_.vision_weight_path.empty() ? nullptr : cfg_.vision_weight_path.c_str();
  ret = rknn3_load_model_from_path(vision_ctx_, cfg_.vision_path.c_str(), vweight);
  if (ret != RKNN3_SUCCESS) {
    std::fprintf(stderr, "[d1-vis] load failed ret=%d\n", ret);
    release_d1_vision();
    return ret;
  }
  rknn3_config vrc{};
  uint32_t vmask = cfg_.vision_core_mask;
  if (vmask == 0) vmask = use_native_device_ ? 0x1u : cfg_.core_mask;
  vision_core_mask_ = vmask;
  vrc.run_core_mask = vmask;
  vrc.user_mem_internal = 0;
  ret = rknn3_model_init(vision_ctx_, &vrc);
  if (ret != RKNN3_SUCCESS) {
    std::fprintf(stderr, "[d1-vis] model_init failed ret=%d\n", ret);
    release_d1_vision();
    return ret;
  }
  if (d1_query_io_attrs(vision_ctx_, "vis", d1_vis_in_attrs_, d1_vis_out_attrs_) != 0) {
    release_d1_vision();
    return -1;
  }
  int det_size = 0, det_patches = 0, det_tokens = 0;
  if (!detect_d1_vision_geometry(d1_vis_in_attrs_[0], d1_vis_out_attrs_[0],
                                 det_size, det_patches, det_tokens)) {
    release_d1_vision();
    return -1;
  }
  if (d1_vis_size_ > 0 && d1_vis_patches_ > 0 && d1_image_tokens_ > 0 &&
      (det_size != d1_vis_size_ || det_patches != d1_vis_patches_ || det_tokens != d1_image_tokens_)) {
    std::fprintf(stderr,
                 "[d1-vis] vision geometry changed across reload: got %d/%d/%d expected %d/%d/%d\n",
                 det_size, det_patches, det_tokens,
                 d1_vis_size_, d1_vis_patches_, d1_image_tokens_);
    release_d1_vision();
    return -1;
  }
  d1_vis_size_ = det_size;
  d1_vis_patches_ = det_patches;
  d1_image_tokens_ = det_tokens;
  d1_vis_ins_.resize(1);
  d1_vis_ins_[0].attr = &d1_vis_in_attrs_[0];
  d1_vis_ins_[0].mem = rknn3_create_mem(vision_ctx_, d1_vis_in_attrs_[0].aligned_size,
                                        d1_vis_in_attrs_[0].core_id, RKNN3_FLAG_MEMORY_CACHEABLE);
  d1_vis_outs_.resize(1);
  d1_vis_outs_[0].attr = &d1_vis_out_attrs_[0];
  d1_vis_outs_[0].mem = rknn3_create_mem(vision_ctx_, d1_vis_out_attrs_[0].aligned_size,
                                         d1_vis_out_attrs_[0].core_id, RKNN3_FLAG_MEMORY_CACHEABLE);
  if (!d1_vis_ins_[0].mem || !d1_vis_outs_[0].mem) {
    std::fprintf(stderr, "[d1-vis] rknn3_create_mem failed\n");
    release_d1_vision();
    return -1;
  }
  d1_vis_io_aliased_ = false;
  decision_vision_loaded_ = true;
  return 0;
}

void RknnEngine::release_d1_vision() {
  if (d1_vis_io_aliased_) return;  // Resident shared-IO vision stays alive until shutdown().
  if (vision_ctx_) {
    for (auto& t : d1_vis_ins_) {
      if (t.mem) rknn3_destroy_mem(vision_ctx_, t.mem);
      t.mem = nullptr;
    }
    for (auto& t : d1_vis_outs_) {
      if (t.mem) rknn3_destroy_mem(vision_ctx_, t.mem);
      t.mem = nullptr;
    }
    rknn3_destroy(vision_ctx_);
    vision_ctx_ = 0;
  }
  d1_vis_ins_.clear();
  d1_vis_outs_.clear();
  decision_vision_loaded_ = false;
}

int RknnEngine::init_d1_decision_mode() {
#ifndef NEOMIND_HAS_HF_TOKENIZER
  std::fprintf(stderr, "[d1] binary was built without tokenizers-cpp HF tokenizer support\n");
  return -1;
#else
  d1_decision_mode_ = true;
  // 1) Load HF tokenizer.json + extract special tokens for d1_plain().
  std::string tok_json;
  {
    std::ifstream ifs(cfg_.tokenizer_path, std::ios::binary);
    if (!ifs.is_open()) {
      std::fprintf(stderr, "[d1] cannot open tokenizer.json: %s\n", cfg_.tokenizer_path.c_str());
      return -1;
    }
    tok_json.assign((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
  }
  if (tok_json.empty()) {
    std::fprintf(stderr, "[d1] empty tokenizer.json: %s\n", cfg_.tokenizer_path.c_str());
    return -1;
  }
  TokenizerHandle th = tokenizers_new_from_str(tok_json.data(), tok_json.size());
  if (!th) {
    std::fprintf(stderr, "[d1] tokenizers_new_from_str failed for %s\n", cfg_.tokenizer_path.c_str());
    return -1;
  }
  d1_hf_tok_handle_ = th;
  size_t tok_vocab = 0;
  tokenizers_get_vocab_size(th, &tok_vocab);
  try {
    auto tj = nlohmann::json::parse(tok_json);
    std::unordered_set<std::string> sp_set;
    if (tj.contains("added_tokens") && tj["added_tokens"].is_array()) {
      for (const auto& at : tj["added_tokens"]) {
        if (at.is_object() && at.value("special", false) && at.contains("content") &&
            at["content"].is_string()) {
          std::string c = at["content"].get<std::string>();
          if (c.size() > 1) sp_set.insert(std::move(c));
        }
      }
    }
    d1_special_tokens_.assign(sp_set.begin(), sp_set.end());
    std::sort(d1_special_tokens_.begin(), d1_special_tokens_.end(),
              [](const std::string& a, const std::string& b) {
                if (a.size() != b.size()) return a.size() > b.size();
                return a < b;
              });
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[d1] warning: failed parsing added_tokens for special list: %s\n", e.what());
  }
  int32_t img_tid = -1, bos_tid = -1;
  tokenizers_token_to_id(th, "<|image|>", 9, &img_tid);
  tokenizers_token_to_id(th, "<|startoftext|>", 15, &bos_tid);
  if (img_tid != kD1ImageTokenId || bos_tid != kD1BosTokenId) {
    std::fprintf(stderr, "[d1] warning: unexpected special ids <|image|>=%d <|startoftext|>=%d (expected %d/%d)\n",
                 img_tid, bos_tid, kD1ImageTokenId, kD1BosTokenId);
  }
  std::fprintf(stderr, "[d1] HF tokenizer loaded vocab=%zu specials=%zu <|image|>=%d\n",
               tok_vocab, d1_special_tokens_.size(), img_tid);

  // 2) Load calibration.json (explicit path or sibling next to model.rknn).
  d1_cal_ = D1Calibration{};
  std::string cal_path = cfg_.calibration_path;
  if (cal_path.empty()) {
    std::string sibling = dirname_of(cfg_.model_path) + "/calibration.json";
    if (access(sibling.c_str(), R_OK) == 0) cal_path = sibling;
  }
  if (!cal_path.empty()) {
    std::string cal_err;
    if (!load_d1_calibration_file(cal_path, d1_cal_, cal_err)) {
      std::fprintf(stderr, "[d1] failed to load calibration %s: %s\n", cal_path.c_str(), cal_err.c_str());
      return -1;
    }
    std::fprintf(stderr, "[d1] loaded calibration %s (default_temp=%.4f tables=%zu)\n",
                 cal_path.c_str(), d1_cal_.default_temp, d1_cal_.tables.size());
  } else {
    std::fprintf(stderr, "[d1] no calibration.json found; using default_temp=%.4f\n", d1_cal_.default_temp);
  }
  if (cfg_.decision_temp_explicit) {
    d1_cal_.default_temp = cfg_.decision_temp;
  } else {
    cfg_.decision_temp = d1_cal_.default_temp;
  }

  // 3) Memory-map FP16 tied embedding/lm_head table [128000, 2048] (0 NPU DDR).
  vocab_size_ = kD1VocabSize;
  if (load_embedding(cfg_.embed_path) != 0) return -1;
  if (!embed_map_) {
    std::fprintf(stderr, "[d1] embed mmap required for sparse readout\n");
    return -1;
  }
  if (embedding_dim_ != kD1HiddenDim ||
      embed_size_ != static_cast<size_t>(kD1VocabSize) * kD1HiddenDim * sizeof(uint16_t)) {
    std::fprintf(stderr, "[d1] unexpected embed dimensions: vocab=%d dim=%d bytes=%zu\n",
                 vocab_size_, embedding_dim_, embed_size_);
    return -1;
  }

  // Pre-warm short-token encode cache and touch embed pages for common readout tokens
  // (~2,030 rows ~= 8 MB) to eliminate first-request FFI tokenize + MADV_RANDOM page faults.
  {
    HfTokenizerAdapter warm_tok(static_cast<TokenizerHandle>(d1_hf_tok_handle_),
                                d1_special_tokens_, tok_mu_, &d1_short_tok_cache_);
    const uint8_t* emb_bytes = static_cast<const uint8_t*>(embed_map_);
    constexpr size_t kRowBytes = static_cast<size_t>(kD1HiddenDim) * sizeof(uint16_t);
    volatile uint8_t sink = 0;
    auto warm_word = [&](const std::string& w) {
      auto ids = warm_tok.encode(w);
      if (ids.size() == 1 && ids[0] >= 0 && ids[0] < kD1VocabSize) {
        sink ^= emb_bytes[static_cast<size_t>(ids[0]) * kRowBytes];
      }
    };
    for (const char* w : {"yes", "no", "Yes", "No", " yes", " no", " Yes", " No"}) {
      warm_word(w);
    }
    for (int i = 0; i < 1000; ++i) {
      std::string s = std::to_string(i);
      warm_word(s);
      warm_word(" " + s);
    }
    for (char c = 'A'; c <= 'Z'; ++c) {
      std::string s(1, c);
      warm_word(s);
      warm_word(" " + s);
    }
    (void)sink;
    std::fprintf(stderr, "[d1] pre-warmed short token cache entries=%zu\n",
                 d1_short_tok_cache_.size());
  }

  // 4) Load precomputed FP16 RoPE tables (explicit --rope or sibling d1-2B-s512-rope.safetensors).
  std::string rope_path = cfg_.rope_safetensors_path;
  if (rope_path.empty()) {
    std::string sibling = dirname_of(cfg_.model_path) + "/d1-2B-s512-rope.safetensors";
    if (access(sibling.c_str(), R_OK) == 0) rope_path = sibling;
  }
  if (rope_path.empty() || load_d1_rope_safetensors(rope_path) != 0) {
    std::fprintf(stderr, "[d1] missing or invalid rope safetensors (pass --rope): %s\n", rope_path.c_str());
    return -1;
  }

  // 5) Initialize RKNN3 Vision + Text contexts.
  const bool have_vis_files = !cfg_.vision_path.empty() && access(cfg_.vision_path.c_str(), R_OK) == 0 &&
                              (cfg_.vision_weight_path.empty() || access(cfg_.vision_weight_path.c_str(), R_OK) == 0);
  if (!cfg_.vision_path.empty() && !have_vis_files) {
    std::fprintf(stderr, "[d1] vision file unreadable: %s\n", cfg_.vision_path.c_str());
    return -1;
  }
  has_vision_ = have_vis_files;
  const bool resident_shared = have_vis_files && cfg_.keep_vision;

  auto make_ext = [&](rknn3_init_extend& ext, char* buf) -> rknn3_init_extend* {
    if (use_native_device_ || resolved_device_id_.empty()) return nullptr;
    std::strncpy(buf, resolved_device_id_.c_str(), RKNN3_MAX_DEV_LEN - 1);
    ext.device_id = buf;
    return &ext;
  };

  int ret = RKNN3_SUCCESS;
  llm_core_mask_ = (use_native_device_ && !cfg_.core_mask_explicit) ? 0x1u : cfg_.core_mask;
  vision_core_mask_ = (cfg_.vision_core_mask != 0)
                          ? cfg_.vision_core_mask
                          : (use_native_device_ ? 0x1u : llm_core_mask_);

  // Load Vision FIRST with user_mem_internal=1 when co-residing with Spark-X2.6-1.7B (64K).
  d1_vis_size_ = 0;
  d1_vis_patches_ = 0;
  d1_image_tokens_ = 0;
  if (resident_shared) {
    rknn3_init_extend vext{};
    char vdev[RKNN3_MAX_DEV_LEN]{};
    ret = rknn3_init(&vision_ctx_, make_ext(vext, vdev));
    if (ret != RKNN3_SUCCESS) {
      std::fprintf(stderr, "[d1-vis] rknn3_init failed ret=%d\n", ret);
      vision_ctx_ = 0;
      return ret;
    }
    const char* vweight = cfg_.vision_weight_path.empty() ? nullptr : cfg_.vision_weight_path.c_str();
    ret = rknn3_load_model_from_path(vision_ctx_, cfg_.vision_path.c_str(), vweight);
    if (ret != RKNN3_SUCCESS) {
      std::fprintf(stderr, "[d1-vis] load failed ret=%d\n", ret);
      return ret;
    }
    rknn3_config vrc{};
    vrc.run_core_mask = vision_core_mask_;
    vrc.user_mem_internal = 1;
    ret = rknn3_model_init(vision_ctx_, &vrc);
    if (ret != RKNN3_SUCCESS) {
      std::fprintf(stderr, "[d1-vis] model_init failed ret=%d\n", ret);
      return ret;
    }
    if (d1_query_io_attrs(vision_ctx_, "vis", d1_vis_in_attrs_, d1_vis_out_attrs_) != 0) return -1;
    if (!detect_d1_vision_geometry(d1_vis_in_attrs_[0], d1_vis_out_attrs_[0],
                                   d1_vis_size_, d1_vis_patches_, d1_image_tokens_)) {
      return -1;
    }
  } else if (have_vis_files) {
    // Probe vision grid geometry once so /props and pack_d1_passes know 16x16 vs 24x24
    // immediately while leaving zero vision memory resident at idle.
    ScopedNpuLock npu_lk(native_npu_lock_fd_, use_native_device_ && cfg_.npu_lock,
                         []() { return false; });
    if (load_d1_vision_on_demand() != 0) {
      std::fprintf(stderr, "[d1-vis] one-time geometry probe failed\n");
      return -1;
    }
    release_d1_vision();
  }

  rknn3_init_extend text_ext{};
  char tdev[RKNN3_MAX_DEV_LEN]{};
  ret = rknn3_init(&ctx_, make_ext(text_ext, tdev));
  if (ret != RKNN3_SUCCESS) {
    std::fprintf(stderr, "[d1-text] rknn3_init failed ret=%d\n", ret);
    ctx_ = 0;
    return ret;
  }
  const char* lweight = cfg_.weight_path.empty() ? nullptr : cfg_.weight_path.c_str();
  ret = rknn3_load_model_from_path(ctx_, cfg_.model_path.c_str(), lweight);
  if (ret != RKNN3_SUCCESS) {
    std::fprintf(stderr, "[d1-text] load failed ret=%d\n", ret);
    return ret;
  }
  rknn3_config trc{};
  trc.run_core_mask = llm_core_mask_;
  trc.user_mem_internal = resident_shared ? 1 : 0;
  ret = rknn3_model_init(ctx_, &trc);
  if (ret != RKNN3_SUCCESS) {
    std::fprintf(stderr, "[d1-text] model_init failed ret=%d\n", ret);
    return ret;
  }

  // Query static or dynamic-bucket text shapes.
  d1_text_buckets_.clear();
  d1_text_is_dynamic_ = false;
  d1_active_shape_id_ = -1;
  d1_text_num_inputs_ = 8;
  d1_text_has_slot_gather_ = true;
  d1_mask_transposed_ = false;
  auto classify_d1_mask_attr = [](const rknn3_tensor_attr& a, int seq_len, bool& out_transposed) -> bool {
    if (seq_len <= 0 || a.n_dims != 4 || a.shape[0] != 1u ||
        a.dtype != RKNN3_TENSOR_FLOAT16 || a.layout != RKNN3_TENSOR_NCHW) {
      return false;
    }
    const uint64_t expected_elems = static_cast<uint64_t>(seq_len) * static_cast<uint64_t>(seq_len);
    if (a.n_elems != expected_elems || a.aligned_size < expected_elems * 2u) {
      return false;
    }
    if (a.shape[1] == 1u && static_cast<int>(a.shape[2]) == seq_len &&
        static_cast<int>(a.shape[3]) == seq_len) {
      out_transposed = false;
      return true;
    }
    if (static_cast<int>(a.shape[1]) == seq_len && a.shape[2] == 1u &&
        static_cast<int>(a.shape[3]) == seq_len) {
      if (a.n_stride >= 4 &&
          (a.stride[1] != static_cast<uint32_t>(seq_len) || a.stride[3] != 1u)) {
        return false;
      }
      out_transposed = true;
      return true;
    }
    return false;
  };
  {
    rknn3_input_output_num io_num{};
    ret = rknn3_query(ctx_, RKNN3_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num));
    if (ret != RKNN3_SUCCESS || (io_num.n_input != 7 && io_num.n_input != 8) || io_num.n_output != 1) {
      std::fprintf(stderr, "[d1-text] unexpected IO count: ret=%d in=%u out=%u (expected 7 or 8 / 1)\n",
                   ret, io_num.n_input, io_num.n_output);
      return ret != RKNN3_SUCCESS ? ret : -1;
    }
    d1_text_num_inputs_ = io_num.n_input;
    d1_text_has_slot_gather_ = (io_num.n_input == 8);
    rknn3_shape_config sc{};
    if (rknn3_query(ctx_, RKNN3_QUERY_DYNAMIC_SHAPE_CONFIG, &sc, sizeof(sc)) == RKNN3_SUCCESS &&
        sc.n_shapes > 0) {
      const uint32_t n_total = io_num.n_input + io_num.n_output;
      std::vector<rknn3_tensor_attr> all_attrs(static_cast<size_t>(sc.n_shapes) * n_total);
      std::vector<rknn3_shape_info> infos(sc.n_shapes);
      for (uint32_t s = 0; s < sc.n_shapes; ++s) {
        infos[s] = {};
        infos[s].shape_id = static_cast<int32_t>(s);
        infos[s].input_attrs = all_attrs.data() + static_cast<size_t>(s) * n_total;
        infos[s].output_attrs = infos[s].input_attrs + io_num.n_input;
      }
      ret = rknn3_query(ctx_, RKNN3_QUERY_DYNAMIC_SHAPE_INFO, infos.data(),
                        static_cast<uint32_t>(sizeof(rknn3_shape_info) * sc.n_shapes));
      if (ret != RKNN3_SUCCESS) {
        std::fprintf(stderr, "[d1-text] RKNN3_QUERY_DYNAMIC_SHAPE_INFO failed ret=%d\n", ret);
        return ret;
      }
      bool mask_mode_set = false;
      for (uint32_t s = 0; s < sc.n_shapes; ++s) {
        D1TextBucket b;
        b.shape_id = infos[s].shape_id;
        b.in_attrs.assign(infos[s].input_attrs, infos[s].input_attrs + io_num.n_input);
        b.out_attrs.assign(infos[s].output_attrs, infos[s].output_attrs + io_num.n_output);
        b.seq_len = static_cast<int>(b.in_attrs[0].shape[1]);
        bool t1 = false, t2 = false;
        if (b.seq_len <= 0 ||
            !classify_d1_mask_attr(b.in_attrs[1], b.seq_len, t1) ||
            !classify_d1_mask_attr(b.in_attrs[2], b.seq_len, t2) ||
            t1 != t2) {
          std::fprintf(stderr,
                       "[d1-text] invalid dynamic bucket shape_id=%d seq=%d "
                       "mask1=[%u,%u,%u,%u] layout=%d mask2=[%u,%u,%u,%u] layout=%d\n",
                       b.shape_id, b.seq_len,
                       b.in_attrs[1].shape[0], b.in_attrs[1].shape[1],
                       b.in_attrs[1].shape[2], b.in_attrs[1].shape[3],
                       static_cast<int>(b.in_attrs[1].layout),
                       b.in_attrs[2].shape[0], b.in_attrs[2].shape[1],
                       b.in_attrs[2].shape[2], b.in_attrs[2].shape[3],
                       static_cast<int>(b.in_attrs[2].layout));
          return -1;
        }
        if (!mask_mode_set) {
          d1_mask_transposed_ = t1;
          mask_mode_set = true;
        } else if (d1_mask_transposed_ != t1) {
          std::fprintf(stderr, "[d1-text] mask layout mismatch across buckets at shape_id=%d\n",
                       b.shape_id);
          return -1;
        }
        d1_text_buckets_.push_back(std::move(b));
      }
      std::sort(d1_text_buckets_.begin(), d1_text_buckets_.end(),
                [](const D1TextBucket& a, const D1TextBucket& b) { return a.seq_len < b.seq_len; });
      d1_text_is_dynamic_ = true;
    } else {
      std::vector<rknn3_tensor_attr> in_a, out_a;
      if (d1_query_io_attrs(ctx_, "text", in_a, out_a) != 0) return -1;
      D1TextBucket b;
      b.shape_id = -1;
      b.seq_len = static_cast<int>(in_a[0].shape[1]);
      bool t1 = false, t2 = false;
      if (b.seq_len <= 0 ||
          !classify_d1_mask_attr(in_a[1], b.seq_len, t1) ||
          !classify_d1_mask_attr(in_a[2], b.seq_len, t2) ||
          t1 != t2) {
        std::fprintf(stderr,
                     "[d1-text] invalid static shape seq=%d "
                     "mask1=[%u,%u,%u,%u] layout=%d mask2=[%u,%u,%u,%u] layout=%d\n",
                     b.seq_len,
                     in_a[1].shape[0], in_a[1].shape[1], in_a[1].shape[2], in_a[1].shape[3],
                     static_cast<int>(in_a[1].layout),
                     in_a[2].shape[0], in_a[2].shape[1], in_a[2].shape[2], in_a[2].shape[3],
                     static_cast<int>(in_a[2].layout));
        return -1;
      }
      d1_mask_transposed_ = t1;
      b.in_attrs = std::move(in_a);
      b.out_attrs = std::move(out_a);
      d1_text_buckets_.push_back(std::move(b));
      d1_text_is_dynamic_ = false;
    }
  }
  d1_max_bucket_len_ = d1_text_buckets_.back().seq_len;
  const size_t min_rope_bytes = static_cast<size_t>(d1_max_bucket_len_) * 128u * 2u;
  for (size_t r = 0; r < 4; ++r) {
    if (d1_rope_bufs_[r].size() < min_rope_bytes) {
      std::fprintf(stderr, "[d1] rope table[%zu] too small: %zu < %zu bytes (max bucket %d)\n",
                   r, d1_rope_bufs_[r].size(), min_rope_bytes, d1_max_bucket_len_);
      return -1;
    }
  }

  // Log all discovered buckets and verify cross-bucket core_id, output layout & RoPE prefix layout.
  d1_rope_prefix_compatible_ = true;
  std::vector<uint64_t> max_in_aligned(d1_text_num_inputs_, 0);
  uint64_t max_out_aligned = 0;
  for (const auto& b : d1_text_buckets_) {
    std::fprintf(stderr, "[d1-text] bucket shape_id=%d seq_len=%d dynamic=%s gather=%s\n",
                 b.shape_id, b.seq_len, d1_text_is_dynamic_ ? "yes" : "no",
                 d1_text_has_slot_gather_ ? "npu" : "cpu");
    d1_log_tensor_attr("  IN[0]", b.in_attrs[0]);
    d1_log_tensor_attr("  IN[1]", b.in_attrs[1]);
    d1_log_tensor_attr("  IN[3]", b.in_attrs[3]);
    d1_log_tensor_attr("  OUT[0]", b.out_attrs[0]);
    if (b.out_attrs[0].dtype != RKNN3_TENSOR_FLOAT16) {
      std::fprintf(stderr, "[d1-text] unsupported OUT[0] dtype=%d (expected FLOAT16=%d)\n",
                   static_cast<int>(b.out_attrs[0].dtype), static_cast<int>(RKNN3_TENSOR_FLOAT16));
      return -1;
    }
    if (!d1_text_has_slot_gather_) {
      const auto& oa = b.out_attrs[0];
      const bool shape_ok =
          (oa.n_dims == 3 && oa.shape[0] == 1u &&
           static_cast<int>(oa.shape[1]) == b.seq_len &&
           static_cast<int>(oa.shape[2]) == kD1HiddenDim) ||
          (oa.n_dims == 2 &&
           static_cast<int>(oa.shape[0]) == b.seq_len &&
           static_cast<int>(oa.shape[1]) == kD1HiddenDim);
      const bool layout_ok =
          (oa.layout == RKNN3_TENSOR_NCHW || oa.layout == RKNN3_TENSOR_UNDEFINED);
      if (!shape_ok || !layout_ok) {
        std::fprintf(stderr,
                     "[d1-text] invalid no-gather OUT[0] shape/layout (n_dims=%u layout=%d seq=%d hidden=%d)\n",
                     oa.n_dims, static_cast<int>(oa.layout), b.seq_len, kD1HiddenDim);
        return -1;
      }
    }
    for (size_t i = 0; i < d1_text_num_inputs_; ++i) {
      if (b.in_attrs[i].core_id != d1_text_buckets_[0].in_attrs[i].core_id) {
        std::fprintf(stderr, "[d1-text] core_id mismatch on IN[%zu] across buckets\n", i);
        return -1;
      }
      max_in_aligned[i] = std::max(max_in_aligned[i], b.in_attrs[i].aligned_size);
    }
    if (b.out_attrs[0].core_id != d1_text_buckets_[0].out_attrs[0].core_id) {
      std::fprintf(stderr, "[d1-text] core_id mismatch on OUT[0] across buckets\n");
      return -1;
    }
    max_out_aligned = std::max(max_out_aligned, b.out_attrs[0].aligned_size);
    const uint64_t expected_rope_elems = static_cast<uint64_t>(b.seq_len) * 128u;
    for (size_t idx = 3; idx <= 6; ++idx) {
      const auto& a = b.in_attrs[idx];
      bool row_contig = (a.n_stride >= 2 && a.stride[a.n_stride - 2] == 128u) ||
                        (a.aligned_size == expected_rope_elems * 2u);
      if (a.layout != RKNN3_TENSOR_NCHW || a.n_elems != expected_rope_elems || !row_contig) {
        d1_rope_prefix_compatible_ = false;
      }
    }
  }
  d1_text_in_attrs_ = d1_text_buckets_.back().in_attrs;
  d1_text_out_attrs_ = d1_text_buckets_.back().out_attrs;

  if (resident_shared) {
    if (init_internal_share() != 0) {
      std::fprintf(stderr, "[d1] init_internal_share failed\n");
      return -1;
    }
    // Alias Vision IN[0]/OUT[0] onto Text IN[0]/IN[1] so RK1828 core 0 IO stays compact.
    d1_text_ins_.resize(d1_text_num_inputs_);
    for (size_t i = 0; i < d1_text_num_inputs_; ++i) {
      d1_text_ins_[i].attr = &d1_text_buckets_.back().in_attrs[i];
      uint64_t alloc_sz = max_in_aligned[i];
      if (i == 0) alloc_sz = std::max(alloc_sz, d1_vis_in_attrs_[0].aligned_size);
      if (i == 1) alloc_sz = std::max(alloc_sz, d1_vis_out_attrs_[0].aligned_size);
      d1_text_ins_[i].mem = rknn3_create_mem(ctx_, alloc_sz, d1_text_buckets_.back().in_attrs[i].core_id,
                                             RKNN3_FLAG_MEMORY_CACHEABLE);
      if (!d1_text_ins_[i].mem) {
        std::fprintf(stderr, "[d1] shared IO alloc failed for text IN[%zu] (%llu B)\n",
                     i, static_cast<unsigned long long>(alloc_sz));
        return -1;
      }
    }
    d1_text_outs_.resize(1);
    d1_text_outs_[0].attr = &d1_text_buckets_.back().out_attrs[0];
    d1_text_outs_[0].mem = rknn3_create_mem(ctx_, max_out_aligned,
                                            d1_text_buckets_.back().out_attrs[0].core_id,
                                            RKNN3_FLAG_MEMORY_CACHEABLE);
    if (!d1_text_outs_[0].mem) {
      std::fprintf(stderr, "[d1] shared IO alloc failed for text OUT[0]\n");
      return -1;
    }
    d1_vis_ins_.resize(1);
    d1_vis_ins_[0].attr = &d1_vis_in_attrs_[0];
    d1_vis_ins_[0].mem = d1_text_ins_[0].mem;
    d1_vis_outs_.resize(1);
    d1_vis_outs_[0].attr = &d1_vis_out_attrs_[0];
    d1_vis_outs_[0].mem = d1_text_ins_[1].mem;
    d1_vis_io_aliased_ = true;
    decision_vision_loaded_ = true;
  } else {
    d1_text_ins_.resize(d1_text_num_inputs_);
    for (size_t i = 0; i < d1_text_num_inputs_; ++i) {
      d1_text_ins_[i].attr = &d1_text_buckets_.back().in_attrs[i];
      d1_text_ins_[i].mem = rknn3_create_mem(ctx_, max_in_aligned[i],
                                             d1_text_buckets_.back().in_attrs[i].core_id,
                                             RKNN3_FLAG_MEMORY_CACHEABLE);
      if (!d1_text_ins_[i].mem) {
        std::fprintf(stderr, "[d1] IO alloc failed for text IN[%zu] (%llu B)\n",
                     i, static_cast<unsigned long long>(max_in_aligned[i]));
        return -1;
      }
    }
    d1_text_outs_.resize(1);
    d1_text_outs_[0].attr = &d1_text_buckets_.back().out_attrs[0];
    d1_text_outs_[0].mem = rknn3_create_mem(ctx_, max_out_aligned,
                                            d1_text_buckets_.back().out_attrs[0].core_id,
                                            RKNN3_FLAG_MEMORY_CACHEABLE);
    if (!d1_text_outs_[0].mem) {
      std::fprintf(stderr, "[d1] IO alloc failed for text OUT[0]\n");
      return -1;
    }
  }

  if (d1_text_is_dynamic_) {
    const int32_t init_shape_id = d1_text_buckets_.back().shape_id;
    ret = rknn3_set_shape(ctx_, init_shape_id);
    if (ret != RKNN3_SUCCESS) {
      std::fprintf(stderr, "[d1-text] initial rknn3_set_shape(%d) failed ret=%d\n",
                   init_shape_id, ret);
      return ret;
    }
    d1_active_shape_id_ = init_shape_id;
  }

  // Upload static RoPE tables (cos_full, sin_full, cos_sliding, sin_sliding) once to IN[3..6].
  const size_t init_rope_bytes = static_cast<size_t>(d1_max_bucket_len_) * 128u * 2u;
  for (size_t r = 0; r < 4; ++r) {
    size_t idx = 3 + r;
    if (!d1_text_ins_[idx].mem || d1_text_ins_[idx].mem->size < init_rope_bytes ||
        max_in_aligned[idx] < init_rope_bytes) {
      std::fprintf(stderr,
                   "[d1] RoPE IN[%zu] buffer too small: mem=%llu aligned=%llu need=%zu\n",
                   idx,
                   static_cast<unsigned long long>(d1_text_ins_[idx].mem ? d1_text_ins_[idx].mem->size : 0),
                   static_cast<unsigned long long>(max_in_aligned[idx]),
                   init_rope_bytes);
      return -1;
    }
    std::memset(d1_text_ins_[idx].mem->virt_addr, 0, max_in_aligned[idx]);
    std::memcpy(d1_text_ins_[idx].mem->virt_addr, d1_rope_bufs_[r].data(), init_rope_bytes);
    ret = rknn3_mem_sync(ctx_, d1_text_ins_[idx].mem, RKNN3_MEMORY_SYNC_TO_DEVICE);
    if (ret != RKNN3_SUCCESS) {
      std::fprintf(stderr, "[d1] failed syncing RoPE IN[%zu] ret=%d\n", idx, ret);
      return ret;
    }
  }

  max_ctx_ = d1_max_bucket_len_;
  llm_cfg_.max_ctx_len = d1_max_bucket_len_;
  vision_w_ = d1_vis_size_;
  vision_h_ = d1_vis_size_;
  vision_n_tokens_ = d1_image_tokens_;
  vision_embed_dim_ = kD1HiddenDim;
  uses_chatml_ = true;

  std::string buckets_str;
  for (size_t i = 0; i < d1_text_buckets_.size(); ++i) {
    if (i > 0) buckets_str += ",";
    buckets_str += std::to_string(d1_text_buckets_[i].seq_len);
  }
  std::fprintf(stderr,
               "[d1] ready alias=%s device=%s core_mask=0x%x buckets=[%s] dynamic=%s gather=%s "
               "rope_prefix=%s mask_layout=%s max_slots=%d vision=%s vis_size=%d vis_tok=%d keep_vision=%s "
               "shared_io=%s default_temp=%.4f\n",
               cfg_.model_alias.c_str(), resolved_device_id_.c_str(), llm_core_mask_,
               buckets_str.c_str(), d1_text_is_dynamic_ ? "yes" : "no",
               d1_text_has_slot_gather_ ? "npu" : "cpu",
               d1_rope_prefix_compatible_ ? "yes" : "no",
               d1_mask_transposed_ ? "1xSx1xS" : "1x1xSxS", kD1MaxSlots,
               has_vision_ ? "yes" : "no", d1_vis_size_, d1_image_tokens_,
               cfg_.keep_vision ? "yes" : "no", d1_vis_io_aliased_ ? "yes" : "no",
               d1_cal_.default_temp);
  return 0;
#endif
}

DecisionRunResult RknnEngine::run_d1_decision(
    const nlohmann::ordered_json& req_body,
    const std::function<bool()>& is_aborted) {
  DecisionRunResult res;
#ifndef NEOMIND_HAS_HF_TOKENIZER
  (void)req_body;
  (void)is_aborted;
  res.http_status = 500;
  res.error = "d1 HF tokenizer support not compiled in";
  return res;
#else
  const int64_t t_start_us = now_us();
  ParsedD1Request parsed;
  std::string err;
  if (!parse_d1_systemone_request(req_body, parsed, err)) {
    res.http_status = 400;
    res.error = std::move(err);
    return res;
  }
  if (!parsed.image_data_urls.empty() && !has_vision_) {
    res.http_status = 400;
    res.error = "vision model not configured on this d1 decision server";
    return res;
  }

  // Pre-decode vision cache lookup on raw data: URL bytes to skip base64 + JPEG decode on hits.
  struct DecodedImg {
    int w = 0;
    int h = 0;
    ImageCacheKey key{};
    bool cached = false;
    unsigned char* pixels = nullptr;
    DecodedImg() = default;
    DecodedImg(const DecodedImg&) = delete;
    DecodedImg& operator=(const DecodedImg&) = delete;
    DecodedImg(DecodedImg&& o) noexcept
        : w(o.w), h(o.h), key(o.key), cached(o.cached), pixels(o.pixels) {
      o.pixels = nullptr;
    }
    ~DecodedImg() {
      if (pixels) stbi_image_free(pixels);
    }
  };
  const size_t n_imgs = parsed.image_data_urls.size();
  const size_t img_embed_elems = static_cast<size_t>(d1_image_tokens_) * kD1HiddenDim;
  const bool use_vis_cache = !vision_fixture_active();
  std::vector<DecodedImg> decoded_imgs;
  decoded_imgs.reserve(n_imgs);
  std::vector<std::vector<uint16_t>> owned_embeds(n_imgs);
  int cache_hits = 0;

  for (size_t im = 0; im < n_imgs; ++im) {
    const auto& url = parsed.image_data_urls[im];
    const ImageCacheKey key = hash_image_key(url.data(), url.size());
    bool hit = false;
    if (use_vis_cache && vision_cache_.get(key, owned_embeds[im])) {
      if (owned_embeds[im].size() == img_embed_elems) {
        hit = true;
      } else {
        owned_embeds[im].clear();
      }
    }
    DecodedImg d;
    d.key = key;
    if (hit) {
      d.cached = true;
      ++cache_hits;
      decoded_imgs.push_back(std::move(d));
      continue;
    }

    std::vector<uint8_t> encoded;
    if (!base64_decode(url, encoded)) {
      res.http_status = 400;
      res.error = "failed to decode base64 image payload";
      return res;
    }
    int iw = 0, ih = 0, ich = 0;
    if (!stbi_info_from_memory(encoded.data(), static_cast<int>(encoded.size()), &iw, &ih, &ich) ||
        iw <= 0 || ih <= 0) {
      res.http_status = 400;
      res.error = "invalid image payload (unsupported or corrupt)";
      return res;
    }
    if (static_cast<int64_t>(iw) * static_cast<int64_t>(ih) > cfg_.max_image_pixels) {
      res.http_status = 400;
      res.error = "image resolution exceeds max allowed pixel budget";
      return res;
    }
    unsigned char* pixels = stbi_load_from_memory(
        encoded.data(), static_cast<int>(encoded.size()), &iw, &ih, &ich, 3);
    if (!pixels) {
      res.http_status = 400;
      res.error = "failed to decode image pixels";
      return res;
    }
    d.w = iw;
    d.h = ih;
    d.pixels = pixels;
    decoded_imgs.push_back(std::move(d));
  }

  // Tokenize & pack passes on CPU before acquiring NPU gate.
  HfTokenizerAdapter tok_view(static_cast<TokenizerHandle>(d1_hf_tok_handle_),
                              d1_special_tokens_, tok_mu_, &d1_short_tok_cache_);
  std::vector<D1Pass> passes;
  if (!pack_d1_passes(tok_view, parsed, passes, err, d1_max_bucket_len_, d1_image_tokens_)) {
    res.http_status = 400;
    res.error = std::move(err);
    return res;
  }

  if (shutting_down_.load(std::memory_order_acquire)) {
    res.http_status = 503;
    res.error = "server is shutting down";
    return res;
  }
  if (queue_depth_.fetch_add(1, std::memory_order_acq_rel) >= cfg_.max_queue) {
    queue_depth_.fetch_sub(1, std::memory_order_acq_rel);
    res.http_status = 503;
    res.error = "server busy: request queue full";
    return res;
  }

  std::unique_lock<std::mutex> lk(gate_mu_);
  const uint64_t my_ticket = next_ticket_++;
  wait_queue_.push_back(my_ticket);
  bool cancelled = false;
  while ((engine_busy_ || wait_queue_.front() != my_ticket) &&
         !shutting_down_.load(std::memory_order_acquire)) {
    if (is_aborted && is_aborted()) {
      cancelled = true;
      break;
    }
    gate_cv_.wait_for(lk, std::chrono::milliseconds(50));
  }
  if (cancelled || shutting_down_.load(std::memory_order_acquire)) {
    wait_queue_.erase(std::remove(wait_queue_.begin(), wait_queue_.end(), my_ticket),
                      wait_queue_.end());
    queue_depth_.fetch_sub(1, std::memory_order_acq_rel);
    lk.unlock();
    gate_cv_.notify_all();
    res.http_status = shutting_down_.load(std::memory_order_acquire) ? 503 : 499;
    res.error = shutting_down_.load(std::memory_order_acquire) ? "server shutting down"
                                                               : "client disconnected";
    return res;
  }
  wait_queue_.pop_front();
  engine_busy_ = true;
  is_busy_flag_.store(true, std::memory_order_relaxed);
  lk.unlock();

  auto release_gate = [&]() {
    std::lock_guard<std::mutex> glk(gate_mu_);
    engine_busy_ = false;
    is_busy_flag_.store(false, std::memory_order_relaxed);
    queue_depth_.fetch_sub(1, std::memory_order_acq_rel);
    gate_cv_.notify_all();
  };

  double vision_run_ms = 0.0;
  double text_run_ms = 0.0;
  double readout_ms = 0.0;
  double sync_ms = 0.0;

  // Step 1: Encode uncached images directly into vision input tensor buffer.
  std::vector<const std::vector<uint16_t>*> img_embeds(n_imgs, nullptr);
  const size_t img_embed_bytes = img_embed_elems * sizeof(uint16_t);
  const size_t vis_input_bytes =
      static_cast<size_t>(d1_vis_patches_) * kD1VisionPatchDim * sizeof(uint16_t);
  const auto npu_lock_abort = [&]() {
    return shutting_down_.load(std::memory_order_acquire) ||
           (is_aborted && is_aborted());
  };

  for (size_t im = 0; im < n_imgs; ++im) {
    const auto& di = decoded_imgs[im];
    if (di.cached) {
      img_embeds[im] = &owned_embeds[im];
      continue;
    }
    // Re-check cache in case a concurrent request populated this entry while we waited.
    if (use_vis_cache && vision_cache_.get(di.key, owned_embeds[im])) {
      if (owned_embeds[im].size() == img_embed_elems) {
        ++cache_hits;
        img_embeds[im] = &owned_embeds[im];
        continue;
      }
      owned_embeds[im].clear();
    }

    const int64_t tv0 = now_us();
    int ret = RKNN3_SUCCESS;
    bool vis_aborted = false;
    bool load_failed = false;
    bool preproc_failed = false;
    {
      ScopedNpuLock npu_lk(native_npu_lock_fd_, use_native_device_ && cfg_.npu_lock,
                           npu_lock_abort);
      if (npu_lk.aborted()) {
        vis_aborted = true;
      } else {
        ScopedDmcBoost dmc_boost(dmc_booster_);
        if (!decision_vision_loaded_ && load_d1_vision_on_demand() != 0) {
          load_failed = true;
        } else {
          uint8_t* vis_dst = static_cast<uint8_t*>(d1_vis_ins_[0].mem->virt_addr);
          if (!d1_preprocess_image_fp16(di.pixels, di.w, di.h, d1_vis_size_,
                                        reinterpret_cast<uint16_t*>(vis_dst))) {
            if (!cfg_.keep_vision) release_d1_vision();
            preproc_failed = true;
          } else {
            if (d1_vis_in_attrs_[0].aligned_size > vis_input_bytes) {
              std::memset(vis_dst + vis_input_bytes, 0,
                          d1_vis_in_attrs_[0].aligned_size - vis_input_bytes);
            }
            rknn3_context sync_owner = d1_vis_io_aliased_ ? ctx_ : vision_ctx_;
            ret = rknn3_mem_sync(vision_ctx_, d1_vis_ins_[0].mem, RKNN3_MEMORY_SYNC_TO_DEVICE);
            if (ret != RKNN3_SUCCESS && sync_owner != vision_ctx_) {
              ret = rknn3_mem_sync(sync_owner, d1_vis_ins_[0].mem, RKNN3_MEMORY_SYNC_TO_DEVICE);
            }
            if (ret == RKNN3_SUCCESS) {
              ret = rknn3_run(vision_ctx_, d1_vis_ins_.data(), 1, d1_vis_outs_.data(), 1);
            }
            if (ret == RKNN3_SUCCESS) {
              ret = rknn3_mem_sync(vision_ctx_, d1_vis_outs_[0].mem, RKNN3_MEMORY_SYNC_FROM_DEVICE);
              if (ret != RKNN3_SUCCESS && sync_owner != vision_ctx_) {
                ret = rknn3_mem_sync(sync_owner, d1_vis_outs_[0].mem, RKNN3_MEMORY_SYNC_FROM_DEVICE);
              }
            }
            if (ret == RKNN3_SUCCESS) {
              owned_embeds[im].resize(img_embed_elems);
              std::memcpy(owned_embeds[im].data(), d1_vis_outs_[0].mem->virt_addr, img_embed_bytes);
            }
            if (!cfg_.keep_vision) release_d1_vision();
          }
        }
      }
    }
    if (vis_aborted) {
      release_gate();
      const bool down = shutting_down_.load(std::memory_order_acquire);
      res.http_status = down ? 503 : 499;
      res.error = down ? "server shutting down" : "client disconnected";
      return res;
    }
    if (load_failed) {
      release_gate();
      res.http_status = 500;
      res.error = "failed to load d1 vision model";
      return res;
    }
    if (preproc_failed) {
      release_gate();
      res.http_status = 500;
      res.error = "failed to preprocess image for d1 vision encoder";
      return res;
    }
    if (ret != RKNN3_SUCCESS) {
      release_gate();
      res.http_status = 500;
      res.error = "d1 vision inference failed ret=" + std::to_string(ret);
      return res;
    }
    vision_run_ms += static_cast<double>(now_us() - tv0) / 1000.0;

    if (use_vis_cache && owned_embeds[im].size() == img_embed_elems) {
      vision_cache_.put(di.key, owned_embeds[im]);
    }
    img_embeds[im] = &owned_embeds[im];
  }

  // Collect per-question slot probabilities across all passes.
  std::vector<std::vector<std::vector<double>>> q_probs(parsed.questions.size());
  for (size_t qi = 0; qi < parsed.questions.size(); ++qi) {
    const auto& q = parsed.questions[qi];
    size_t ns = 1;
    if (q.type == "choice" && q.multiple) ns = q.choice_options.size();
    else if (q.type == "box") ns = 5;
    else if (q.type == "boxes") ns = static_cast<size_t>(q.boxes_max) * 5;
    q_probs[qi].resize(ns);
  }

  int total_input_tokens = 0;
  const uint16_t* embed_table = static_cast<const uint16_t*>(embed_map_);
  double prep_ms = 0.0;
  std::vector<int> pass_buckets;
  pass_buckets.reserve(passes.size());
  const std::vector<int> sorted_buckets = d1_buckets();

  // Step 2: Execute each packed pass using the smallest bucket that fits.
  for (const auto& pass : passes) {
    if (is_aborted && is_aborted()) {
      release_gate();
      res.http_status = 499;
      res.error = "client disconnected";
      return res;
    }
    total_input_tokens += static_cast<int>(pass.token_ids.size());

    const int chosen_len = d1_select_bucket(sorted_buckets, static_cast<int>(pass.token_ids.size()));
    if (chosen_len < 0) {
      release_gate();
      res.http_status = 400;
      res.error = "packed pass exceeds maximum d1 bucket length";
      return res;
    }
    const D1TextBucket* bucket = nullptr;
    for (const auto& b : d1_text_buckets_) {
      if (b.seq_len == chosen_len) {
        bucket = &b;
        break;
      }
    }
    if (!bucket) {
      release_gate();
      res.http_status = 500;
      res.error = "internal error: selected d1 bucket missing";
      return res;
    }
    pass_buckets.push_back(bucket->seq_len);
    const size_t mask_bytes =
        static_cast<size_t>(bucket->seq_len) * static_cast<size_t>(bucket->seq_len) * sizeof(uint16_t);

    // Fill inputs_embeds (IN[0]) from CPU embed.bin mmap, splicing vision token runs.
    uint16_t* ie = static_cast<uint16_t*>(d1_text_ins_[0].mem->virt_addr);
    size_t img_cursor = 0;
    size_t run_len = 0;
    for (size_t t = 0; t < pass.token_ids.size(); ++t) {
      int32_t tid = pass.token_ids[t];
      if (tid == kD1ImageTokenId && img_cursor < img_embeds.size()) {
        const auto& ve = *img_embeds[img_cursor];
        std::memcpy(ie + t * kD1HiddenDim,
                    ve.data() + run_len * kD1HiddenDim,
                    kD1HiddenDim * sizeof(uint16_t));
        ++run_len;
        if (run_len == static_cast<size_t>(d1_image_tokens_)) {
          run_len = 0;
          ++img_cursor;
        }
      } else {
        lookup_embed_row(tid, ie + t * kD1HiddenDim);
      }
    }
    const size_t used_ie_bytes = pass.token_ids.size() * kD1HiddenDim * sizeof(uint16_t);
    if (bucket->in_attrs[0].aligned_size > used_ie_bytes) {
      std::memset(reinterpret_cast<uint8_t*>(ie) + used_ie_bytes, 0,
                  bucket->in_attrs[0].aligned_size - used_ie_bytes);
    }

    // Fill full_attn_mask (IN[1]) and sliding_attn_mask (IN[2]) without redundant full memset.
    uint16_t* fm = static_cast<uint16_t*>(d1_text_ins_[1].mem->virt_addr);
    uint16_t* sm = static_cast<uint16_t*>(d1_text_ins_[2].mem->virt_addr);
    build_d1_masks(pass, fm, sm, bucket->seq_len, d1_mask_transposed_);
    if (bucket->in_attrs[1].aligned_size > mask_bytes) {
      std::memset(reinterpret_cast<uint8_t*>(fm) + mask_bytes, 0,
                  bucket->in_attrs[1].aligned_size - mask_bytes);
    }
    if (bucket->in_attrs[2].aligned_size > mask_bytes) {
      std::memset(reinterpret_cast<uint8_t*>(sm) + mask_bytes, 0,
                  bucket->in_attrs[2].aligned_size - mask_bytes);
    }

    // Fill slot_indices (IN[7]) when the model performs on-NPU gather.
    if (d1_text_has_slot_gather_) {
      int32_t* sidx = static_cast<int32_t*>(d1_text_ins_[7].mem->virt_addr);
      std::memset(sidx, 0, bucket->in_attrs[7].aligned_size);
      for (size_t si = 0; si < pass.slot_positions.size(); ++si) {
        sidx[si] = pass.slot_positions[si];
      }
    }

    // Sync ONLY dynamic inputs (0, 1, 2[, 7]); RoPE tables (3..6) remain resident
    // unless a shape switch requires rewriting non-prefix-compatible layouts.
    int ret = RKNN3_SUCCESS;
    bool sync_failed = false;
    bool pass_aborted = false;
    bool shape_failed = false;
    {
      ScopedNpuLock npu_lk(native_npu_lock_fd_, use_native_device_ && cfg_.npu_lock,
                           npu_lock_abort);
      if (npu_lk.aborted()) {
        pass_aborted = true;
      } else {
        ScopedDmcBoost dmc_boost(dmc_booster_);
        const int64_t ts0 = now_us();
        if (d1_text_is_dynamic_ && bucket->shape_id != d1_active_shape_id_) {
          ret = rknn3_set_shape(ctx_, bucket->shape_id);
          if (ret != RKNN3_SUCCESS) {
            shape_failed = true;
          } else {
            if (!d1_rope_prefix_compatible_) {
              const size_t rbytes = static_cast<size_t>(bucket->seq_len) * 128u * 2u;
              for (size_t r = 0; r < 4; ++r) {
                size_t idx = 3 + r;
                if (!d1_text_ins_[idx].mem || d1_text_ins_[idx].mem->size < rbytes ||
                    d1_text_ins_[idx].mem->size < bucket->in_attrs[idx].aligned_size ||
                    d1_rope_bufs_[r].size() < rbytes) {
                  ret = -1;
                  sync_failed = true;
                  break;
                }
                if (bucket->in_attrs[idx].aligned_size > rbytes) {
                  std::memset(static_cast<uint8_t*>(d1_text_ins_[idx].mem->virt_addr) + rbytes, 0,
                              bucket->in_attrs[idx].aligned_size - rbytes);
                }
                std::memcpy(d1_text_ins_[idx].mem->virt_addr, d1_rope_bufs_[r].data(), rbytes);
                ret = d1_mem_sync_bucket(ctx_, d1_text_ins_[idx].mem, RKNN3_MEMORY_SYNC_TO_DEVICE,
                                         bucket->in_attrs[idx].aligned_size);
                if (ret != RKNN3_SUCCESS) {
                  sync_failed = true;
                  break;
                }
              }
            }
            if (sync_failed) {
              // Force next pass to retry shape + RoPE upload.
              d1_active_shape_id_ = -1;
            } else {
              d1_active_shape_id_ = bucket->shape_id;
            }
          }
        }
        if (!shape_failed && !sync_failed) {
          for (size_t i = 0; i < d1_text_num_inputs_; ++i) {
            d1_text_ins_[i].attr = const_cast<rknn3_tensor_attr*>(&bucket->in_attrs[i]);
          }
          d1_text_outs_[0].attr = const_cast<rknn3_tensor_attr*>(&bucket->out_attrs[0]);

          const size_t kDynIdx[4] = {0, 1, 2, 7};
          const size_t n_dyn = d1_text_has_slot_gather_ ? 4u : 3u;
          for (size_t di = 0; di < n_dyn; ++di) {
            size_t idx = kDynIdx[di];
            ret = d1_mem_sync_bucket(ctx_, d1_text_ins_[idx].mem, RKNN3_MEMORY_SYNC_TO_DEVICE,
                                     bucket->in_attrs[idx].aligned_size);
            if (ret != RKNN3_SUCCESS) {
              sync_failed = true;
              break;
            }
          }
        }
        sync_ms += static_cast<double>(now_us() - ts0) / 1000.0;

        if (!shape_failed && !sync_failed) {
          const int64_t tt0 = now_us();
          ret = rknn3_run(ctx_, d1_text_ins_.data(), d1_text_num_inputs_, d1_text_outs_.data(), 1);
          if (ret == RKNN3_SUCCESS) {
            ret = d1_mem_sync_bucket(ctx_, d1_text_outs_[0].mem, RKNN3_MEMORY_SYNC_FROM_DEVICE,
                                     bucket->out_attrs[0].aligned_size);
          }
          text_run_ms += static_cast<double>(now_us() - tt0) / 1000.0;
        }
      }
    }
    if (pass_aborted) {
      release_gate();
      const bool down = shutting_down_.load(std::memory_order_acquire);
      res.http_status = down ? 503 : 499;
      res.error = down ? "server shutting down" : "client disconnected";
      return res;
    }
    if (shape_failed) {
      release_gate();
      res.http_status = 500;
      res.error = "d1 rknn3_set_shape failed ret=" + std::to_string(ret);
      return res;
    }
    if (sync_failed) {
      release_gate();
      res.http_status = 500;
      res.error = "d1 sync to device failed ret=" + std::to_string(ret);
      return res;
    }
    if (ret != RKNN3_SUCCESS) {
      release_gate();
      res.http_status = 500;
      res.error = "d1 text inference failed ret=" + std::to_string(ret);
      return res;
    }

    // Batched NEON sparse CPU readout on slot_hidden [32, 2048] FP16 (or CPU-gathered from [seq_len, 2048]).
    const int64_t tr0 = now_us();
    const uint16_t* raw_out = static_cast<const uint16_t*>(d1_text_outs_[0].mem->virt_addr);
    const uint16_t* sh = raw_out;
    std::vector<uint16_t> gathered_fp16;
    if (!d1_text_has_slot_gather_) {
      const auto& oa = bucket->out_attrs[0];
      const size_t row_stride =
          (oa.n_stride >= 2 && oa.stride[oa.n_stride - 2] >= static_cast<uint64_t>(kD1HiddenDim))
              ? static_cast<size_t>(oa.stride[oa.n_stride - 2])
              : static_cast<size_t>(kD1HiddenDim);
      if (!d1_gather_slot_hidden_fp16(raw_out, bucket->seq_len, row_stride,
                                      static_cast<size_t>(kD1HiddenDim), pass.slot_positions,
                                      gathered_fp16, err)) {
        release_gate();
        res.http_status = 500;
        res.error = std::move(err);
        return res;
      }
      sh = gathered_fp16.data();
    }
    std::vector<float> temps(pass.slots.size(), 1.0f);
    for (size_t si = 0; si < pass.slots.size(); ++si) {
      temps[si] = parsed.has_temperature_override
                      ? parsed.temperature_override
                      : d1_cal_.temperature_for(pass.slots[si].cal_kind, pass.slots[si].cal_card);
    }
    std::vector<std::vector<double>> slot_probs;
    if (!compute_d1_batch_slot_probs(sh, embed_table, static_cast<size_t>(kD1VocabSize),
                                     static_cast<size_t>(kD1HiddenDim), pass.slots, temps,
                                     slot_probs, err)) {
      release_gate();
      res.http_status = 500;
      res.error = std::move(err);
      return res;
    }
    for (size_t si = 0; si < pass.slots.size(); ++si) {
      const auto& slot = pass.slots[si];
      q_probs[slot.question_index][slot.sub_index] = std::move(slot_probs[si]);
    }
    readout_ms += static_cast<double>(now_us() - tr0) / 1000.0;
  }

  nlohmann::ordered_json answers = nlohmann::ordered_json::object();
  for (size_t qi = 0; qi < parsed.questions.size(); ++qi) {
    nlohmann::ordered_json ans;
    if (!build_d1_answer(parsed.questions[qi], q_probs[qi], d1_cal_,
                         parsed.score_readout, parsed.abstain_below, ans, err)) {
      release_gate();
      res.http_status = 500;
      res.error = std::move(err);
      return res;
    }
    answers[parsed.questions[qi].key] = std::move(ans);
  }

  const uint64_t seq = ++decision_seq_;
  const double total_ms = static_cast<double>(now_us() - t_start_us) / 1000.0;
  prep_ms = std::max(0.0, total_ms - vision_run_ms - sync_ms - text_run_ms - readout_ms);
  const int vis_tokens_used = (n_imgs > 0) ? d1_image_tokens_ : 0;
  std::string buckets_used;
  for (size_t i = 0; i < pass_buckets.size(); ++i) {
    if (i > 0) buckets_used += ",";
    buckets_used += std::to_string(pass_buckets[i]);
  }
  std::fprintf(stderr,
               "[d1-sysone %llu] passes=%zu buckets=[%s] questions=%zu images=%zu vis_tok=%d "
               "cache_hits=%d tokens=%d prep=%.1fms vis=%.1fms sync=%.1fms text=%.1fms "
               "readout=%.1fms total=%.1fms\n",
               static_cast<unsigned long long>(seq), passes.size(), buckets_used.c_str(),
               parsed.questions.size(), decoded_imgs.size(), vis_tokens_used, cache_hits,
               total_input_tokens, prep_ms, vision_run_ms, sync_ms, text_run_ms, readout_ms, total_ms);

  release_gate();

  res.http_status = 200;
  res.body = {
      {"id", "sysone-d1-" + std::to_string(seq)},
      {"model", cfg_.model_alias},
      {"answers", std::move(answers)},
      {"usage", {{"input_tokens", total_input_tokens}, {"output_tokens", 0}}},
      {"timings",
       {
           {"passes", passes.size()},
           {"buckets", pass_buckets},
           {"vision_tokens", vis_tokens_used},
           {"n_fields", parsed.questions.size()},
           {"vision_cache_hits", cache_hits},
           {"prep_ms", prep_ms},
           {"vision_run_ms", vision_run_ms},
           {"sync_ms", sync_ms},
           {"text_run_ms", text_run_ms},
           {"readout_ms", readout_ms},
           {"total_ms", total_ms},
       }},
  };
  return res;
#endif
}

}  // namespace neomind_rkllm
