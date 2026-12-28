// Copyright (c) 2026 CamThink. All rights reserved.
// Licensed under the CamThink NeoMind RKNN3 Runtime License (see LICENSE).
// Commercial use on non-CamThink hardware requires written authorization from CamThink.
#include "http_server.h"

#include <arpa/inet.h>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <nlohmann/json.hpp>
#include <poll.h>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>

#include "chat_prompt.h"
#include "reasoning_cache.h"

namespace neomind_rkllm {

namespace {

bool write_all(int fd, const void* data, size_t len) {
  const uint8_t* p = static_cast<const uint8_t*>(data);
  size_t off = 0;
  while (off < len) {
    ssize_t n = send(fd, p + off, len - off, MSG_NOSIGNAL);
    if (n <= 0) {
      if (n < 0 && errno == EINTR) continue;
      return false;
    }
    off += static_cast<size_t>(n);
  }
  return true;
}

bool send_chunk(int fd, const std::string& payload) {
  char hdr[32];
  int hlen = std::snprintf(hdr, sizeof(hdr), "%zx\r\n", payload.size());
  if (!write_all(fd, hdr, static_cast<size_t>(hlen))) return false;
  if (!payload.empty() && !write_all(fd, payload.data(), payload.size())) return false;
  return write_all(fd, "\r\n", 2);
}

void send_json_response(
    int fd,
    int status,
    const std::string& status_text,
    const nlohmann::json& body,
    bool keep_alive = false) {
  std::string s = body.dump();
  char hdr[512];
  const char* conn_hdr = keep_alive ? "Connection: keep-alive\r\nKeep-Alive: timeout=30\r\n" : "Connection: close\r\n";
  int hlen = std::snprintf(
      hdr, sizeof(hdr),
      "HTTP/1.1 %d %s\r\nContent-Type: application/json; charset=utf-8\r\n"
      "Access-Control-Allow-Origin: *\r\n"
      "Access-Control-Allow-Headers: *\r\n"
      "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
      "Content-Length: %zu\r\n%s\r\n",
      status, status_text.c_str(), s.size(), conn_hdr);
  write_all(fd, hdr, static_cast<size_t>(hlen));
  write_all(fd, s.data(), s.size());
}

void send_ordered_json_response(
    int fd,
    int status,
    const std::string& status_text,
    const nlohmann::ordered_json& body,
    bool keep_alive = false) {
  std::string s = body.dump();
  char hdr[512];
  const char* conn_hdr = keep_alive ? "Connection: keep-alive\r\nKeep-Alive: timeout=30\r\n" : "Connection: close\r\n";
  int hlen = std::snprintf(
      hdr, sizeof(hdr),
      "HTTP/1.1 %d %s\r\nContent-Type: application/json; charset=utf-8\r\n"
      "Access-Control-Allow-Origin: *\r\n"
      "Access-Control-Allow-Headers: *\r\n"
      "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
      "Content-Length: %zu\r\n%s\r\n",
      status, status_text.c_str(), s.size(), conn_hdr);
  write_all(fd, hdr, static_cast<size_t>(hlen));
  write_all(fd, s.data(), s.size());
}

void send_no_content_response(int fd, bool keep_alive = false) {
  std::string hdr = std::string(
      "HTTP/1.1 204 No Content\r\n"
      "Access-Control-Allow-Origin: *\r\n"
      "Access-Control-Allow-Headers: *\r\n"
      "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
      "Content-Length: 0\r\n") +
      (keep_alive ? "Connection: keep-alive\r\nKeep-Alive: timeout=30\r\n\r\n" : "Connection: close\r\n\r\n");
  write_all(fd, hdr.data(), hdr.size());
}

void send_error_response(
    int fd,
    int status,
    const std::string& status_text,
    const std::string& type,
    const std::string& message,
    bool keep_alive = false) {
  send_json_response(
      fd, status, status_text,
      {{"error", {{"message", message}, {"type", type}, {"code", status}}}},
      keep_alive);
}

bool contains_ci(const std::string& hay, const char* needle) {
  size_t nlen = std::strlen(needle);
  if (hay.size() < nlen) return false;
  for (size_t i = 0; i + nlen <= hay.size(); ++i) {
    bool match = true;
    for (size_t j = 0; j < nlen; ++j) {
      char a = hay[i + j];
      if (a >= 'A' && a <= 'Z') a = static_cast<char>(a - 'A' + 'a');
      if (a != needle[j]) {
        match = false;
        break;
      }
    }
    if (match) return true;
  }
  return false;
}

bool decode_chunked_body(
    int fd,
    std::string& rx_buf,
    std::string& out_body,
    size_t max_bytes) {
  out_body.clear();
  char tmp[4096];
  auto ensure_bytes = [&](size_t need) -> bool {
    while (rx_buf.size() < need) {
      ssize_t n = recv(fd, tmp, sizeof(tmp), 0);
      if (n <= 0) {
        if (n < 0 && errno == EINTR) continue;
        return false;
      }
      rx_buf.append(tmp, static_cast<size_t>(n));
      if (rx_buf.size() > max_bytes + 65536) return false;
    }
    return true;
  };
  while (true) {
    size_t crlf = rx_buf.find("\r\n");
    while (crlf == std::string::npos) {
      ssize_t n = recv(fd, tmp, sizeof(tmp), 0);
      if (n <= 0) {
        if (n < 0 && errno == EINTR) continue;
        return false;
      }
      rx_buf.append(tmp, static_cast<size_t>(n));
      if (rx_buf.size() > max_bytes + 65536) return false;
      crlf = rx_buf.find("\r\n");
    }
    std::string size_line = rx_buf.substr(0, crlf);
    size_t semi = size_line.find(';');
    if (semi != std::string::npos) {
      size_line.resize(semi);
    }
    char* endptr = nullptr;
    unsigned long long chunk_sz = std::strtoull(size_line.c_str(), &endptr, 16);
    if (endptr == size_line.c_str()) return false;
    rx_buf.erase(0, crlf + 2);
    if (chunk_sz == 0) {
      // Drain optional trailers ending in \r\n (or immediate \r\n).
      while (true) {
        if (!ensure_bytes(2)) return false;
        if (rx_buf.compare(0, 2, "\r\n") == 0) {
          rx_buf.erase(0, 2);
          return true;
        }
        size_t end_trailers = rx_buf.find("\r\n\r\n");
        if (end_trailers != std::string::npos) {
          rx_buf.erase(0, end_trailers + 4);
          return true;
        }
        ssize_t n = recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) {
          if (n < 0 && errno == EINTR) continue;
          return false;
        }
        rx_buf.append(tmp, static_cast<size_t>(n));
        if (rx_buf.size() > 64 * 1024) return false;
      }
    }
    if (chunk_sz > max_bytes || out_body.size() + chunk_sz > max_bytes) {
      return false;
    }
    size_t need = static_cast<size_t>(chunk_sz) + 2;
    if (!ensure_bytes(need)) return false;
    out_body.append(rx_buf, 0, static_cast<size_t>(chunk_sz));
    if (rx_buf[static_cast<size_t>(chunk_sz)] != '\r' ||
        rx_buf[static_cast<size_t>(chunk_sz) + 1] != '\n') {
      return false;
    }
    rx_buf.erase(0, need);
  }
}

bool read_http_request(
    int fd,
    std::string& rx_buf,
    std::string& method,
    std::string& path,
    std::string& auth_header,
    std::string& body,
    bool& keep_alive,
    int header_timeout_sec,
    int body_timeout_sec) {
  struct timeval tv {};
  tv.tv_sec = header_timeout_sec > 0 ? header_timeout_sec : 30;
  setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  tv.tv_sec = body_timeout_sec > 0 ? body_timeout_sec : 600;
  setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

  body.clear();
  size_t hdr_end = rx_buf.find("\r\n\r\n");
  char buf[4096];

  while (hdr_end == std::string::npos) {
    ssize_t n = recv(fd, buf, sizeof(buf), 0);
    if (n <= 0) {
      if (n < 0 && errno == EINTR) continue;
      return false;
    }
    rx_buf.append(buf, static_cast<size_t>(n));
    hdr_end = rx_buf.find("\r\n\r\n");
    if (rx_buf.size() > 64 * 1024 && hdr_end == std::string::npos) return false;
  }

  tv.tv_sec = body_timeout_sec > 0 ? body_timeout_sec : 600;
  setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

  std::string header_block = rx_buf.substr(0, hdr_end);
  rx_buf.erase(0, hdr_end + 4);

  size_t line_end = header_block.find("\r\n");
  std::string req_line = (line_end == std::string::npos) ? header_block : header_block.substr(0, line_end);
  size_t sp1 = req_line.find(' ');
  size_t sp2 = (sp1 == std::string::npos) ? std::string::npos : req_line.find(' ', sp1 + 1);
  if (sp1 == std::string::npos || sp2 == std::string::npos) {
    return false;
  }
  method = req_line.substr(0, sp1);
  path = req_line.substr(sp1 + 1, sp2 - sp1 - 1);
  std::string http_ver = req_line.substr(sp2 + 1);
  size_t q = path.find('?');
  if (q != std::string::npos) {
    path.resize(q);
  }

  keep_alive = (http_ver.find("1.0") == std::string::npos);
  bool is_chunked = false;
  bool expect_continue = false;
  auth_header.clear();
  size_t content_len = 0;
  size_t pos = (line_end == std::string::npos) ? header_block.size() : line_end + 2;
  while (pos < header_block.size()) {
    size_t next = header_block.find("\r\n", pos);
    std::string line = (next == std::string::npos)
                           ? header_block.substr(pos)
                           : header_block.substr(pos, next - pos);
    size_t colon = line.find(':');
    if (colon != std::string::npos) {
      std::string key = line.substr(0, colon);
      for (char& ch : key) {
        if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
      }
      std::string val = line.substr(colon + 1);
      size_t first_non_ws = val.find_first_not_of(" \t");
      if (first_non_ws != std::string::npos) {
        val.erase(0, first_non_ws);
      } else {
        val.clear();
      }
      if (key == "content-length") {
        content_len = static_cast<size_t>(std::strtoull(val.c_str(), nullptr, 10));
      } else if (key == "authorization") {
        auth_header = std::move(val);
      } else if (key == "connection") {
        if (contains_ci(val, "close")) keep_alive = false;
        else if (contains_ci(val, "keep-alive")) keep_alive = true;
      } else if (key == "transfer-encoding" && contains_ci(val, "chunked")) {
        is_chunked = true;
      } else if (key == "expect" && contains_ci(val, "100-continue")) {
        expect_continue = true;
      }
    }
    if (next == std::string::npos) break;
    pos = next + 2;
  }

  constexpr size_t kMaxBodyBytes = 32u * 1024u * 1024u;
  if (content_len > kMaxBodyBytes) {
    return false;
  }
  if (expect_continue) {
    static constexpr const char kContinue[] = "HTTP/1.1 100 Continue\r\n\r\n";
    if (!write_all(fd, kContinue, sizeof(kContinue) - 1)) {
      return false;
    }
  }

  if (is_chunked) {
    return decode_chunked_body(fd, rx_buf, body, kMaxBodyBytes);
  }

  while (rx_buf.size() < content_len) {
    ssize_t n = recv(fd, buf, sizeof(buf), 0);
    if (n <= 0) {
      if (n < 0 && errno == EINTR) continue;
      return false;
    }
    rx_buf.append(buf, static_cast<size_t>(n));
    if (rx_buf.size() > kMaxBodyBytes + 65536) {
      return false;
    }
  }
  body.assign(rx_buf, 0, content_len);
  rx_buf.erase(0, content_len);
  return true;
}

bool truthy(const nlohmann::json& v, bool fallback) {
  if (v.is_boolean()) return v.get<bool>();
  if (v.is_number_integer()) return v.get<int64_t>() != 0;
  if (v.is_string()) {
    std::string s = v.get<std::string>();
    return s == "true" || s == "1" || s == "yes";
  }
  return fallback;
}

std::string gen_chat_id() {
  static std::atomic<uint64_t> seq{1};
  return "chatcmpl-rk-" + std::to_string(seq.fetch_add(1));
}

bool is_socket_disconnected(int fd) {
  struct pollfd pfd {};
  pfd.fd = fd;
  pfd.events = POLLHUP | POLLERR | POLLRDHUP | POLLIN;
  int r = poll(&pfd, 1, 0);
  if (r > 0) {
    if (pfd.revents & (POLLHUP | POLLERR | POLLRDHUP)) {
      return true;
    }
    if (pfd.revents & POLLIN) {
      char b = 0;
      ssize_t n = recv(fd, &b, 1, MSG_PEEK | MSG_DONTWAIT);
      if (n == 0 || (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)) {
        return true;
      }
    }
  }
  return false;
}

nlohmann::json build_usage_json(const GenerateStats& st) {
  nlohmann::json u;
  u["prompt_tokens"] = st.prompt_tokens;
  u["completion_tokens"] = st.completion_tokens;
  u["total_tokens"] = st.prompt_tokens + st.completion_tokens;
  u["prompt_tokens_details"] = {{"cached_tokens", st.reused_tokens}};
  u["thinking_tokens"] = st.thinking_tokens;
  if (st.forced_answer_close) {
    u["forced_answer_close"] = 1;
  }
  u["prefill_ms"] = static_cast<int64_t>(st.prefill_ms + 0.5);
  u["decode_ms"] = static_cast<int64_t>(st.decode_ms + 0.5);
  return u;
}

nlohmann::json build_timings_json(const GenerateStats& st) {
  double pps = (st.prefill_ms > 0.0 && st.prefill_tokens > 0)
                   ? static_cast<double>(st.prefill_tokens) / (st.prefill_ms / 1000.0)
                   : 0.0;
  double tps = (st.decode_ms > 0.0 && st.completion_tokens > 0)
                   ? static_cast<double>(st.completion_tokens) / (st.decode_ms / 1000.0)
                   : 0.0;
  return {
      {"cache_n", st.reused_tokens},
      {"prompt_n", st.prefill_tokens},
      {"tokenize_ms", st.tokenize_ms},
      {"clear_kv_ms", st.clear_kv_ms},
      {"prompt_ms", st.prefill_ms},
      {"prompt_per_second", pps},
      {"predicted_n", st.completion_tokens},
      {"predicted_ms", st.decode_ms},
      {"predicted_per_second", tps},
  };
}

}  // namespace

HttpServer::HttpServer(const ServerConfig& cfg, RknnEngine& engine)
    : cfg_(cfg), engine_(engine) {}

HttpServer::~HttpServer() {
  stop();
}

int HttpServer::start() {
  listen_fd_ = socket(AF_INET, SOCK_STREAM, 0);
  if (listen_fd_ < 0) {
    std::perror("[http] socket");
    return -1;
  }
  int yes = 1;
  setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));

  struct sockaddr_in addr {};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(static_cast<uint16_t>(cfg_.port));
  if (cfg_.host.empty() || cfg_.host == "0.0.0.0") {
    addr.sin_addr.s_addr = INADDR_ANY;
  } else if (inet_pton(AF_INET, cfg_.host.c_str(), &addr.sin_addr) != 1) {
    std::fprintf(stderr, "[http] invalid host IP: %s\n", cfg_.host.c_str());
    close(listen_fd_);
    listen_fd_ = -1;
    return -1;
  }

  if (bind(listen_fd_, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) < 0) {
    std::perror("[http] bind");
    close(listen_fd_);
    listen_fd_ = -1;
    return -1;
  }
  if (listen(listen_fd_, 32) < 0) {
    std::perror("[http] listen");
    close(listen_fd_);
    listen_fd_ = -1;
    return -1;
  }
  running_ = true;
  std::fprintf(stderr, "[http] listening on http://%s:%d alias=%s\n",
               cfg_.host.c_str(), cfg_.port, cfg_.model_alias.c_str());
  return 0;
}

void HttpServer::signal_stop() {
  bool expected = true;
  if (running_.compare_exchange_strong(expected, false) && listen_fd_ >= 0) {
    shutdown(listen_fd_, SHUT_RDWR);
    close(listen_fd_);
    listen_fd_ = -1;
  }
}

void HttpServer::stop() {
  signal_stop();
  engine_.request_shutdown();
  std::unique_lock<std::mutex> lk(active_mu_);
  active_cv_.wait_for(lk, std::chrono::seconds(5), [&] {
    return active_conns_.load(std::memory_order_acquire) == 0;
  });
}

void HttpServer::wait_forever() {
  while (running_) {
    struct sockaddr_in cli {};
    socklen_t clen = sizeof(cli);
    int cfd = accept(listen_fd_, reinterpret_cast<struct sockaddr*>(&cli), &clen);
    if (cfd < 0) {
      if (errno == EINTR && running_) continue;
      break;
    }
    if (active_conns_.load(std::memory_order_relaxed) >= cfg_.max_connections) {
      send_error_response(cfd, 503, "Service Unavailable", "server_busy",
                          "max concurrent HTTP connections reached", false);
      close(cfd);
      continue;
    }
    int nodelay = 1;
    setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
    active_conns_.fetch_add(1, std::memory_order_acq_rel);
    std::thread(&HttpServer::handle_client, this, cfd).detach();
  }
}

void HttpServer::handle_client(int client_fd) {
  struct ConnGuard {
    HttpServer* srv;
    int fd;
    ~ConnGuard() {
      close(fd);
      if (srv->active_conns_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        std::lock_guard<std::mutex> lk(srv->active_mu_);
        srv->active_cv_.notify_all();
      }
    }
  } conn_guard{this, client_fd};

  std::string rx_buf;
  rx_buf.reserve(4096);
  bool first_req = true;

  while (running_.load(std::memory_order_acquire)) {
    std::string method, path, auth_header, body;
    bool keep_alive = false;
    const int hdr_timeout = first_req ? cfg_.request_timeout_sec : 30;
    first_req = false;
    if (!read_http_request(client_fd, rx_buf, method, path, auth_header, body, keep_alive,
                           hdr_timeout, cfg_.request_timeout_sec)) {
      return;
    }
    const bool reply_keep_alive = keep_alive && running_.load(std::memory_order_acquire);

    if (method == "OPTIONS") {
      send_no_content_response(client_fd, reply_keep_alive);
      if (!reply_keep_alive) return;
      continue;
    }

    if (method == "GET" && (path == "/health" || path == "/healthz")) {
      send_json_response(client_fd, 200, "OK", {{"status", "ok"}}, reply_keep_alive);
      if (!reply_keep_alive) return;
      continue;
    }

    if (!cfg_.api_key.empty() && auth_header != ("Bearer " + cfg_.api_key)) {
      send_error_response(client_fd, 401, "Unauthorized", "authentication_error",
                          "Invalid or missing API key", reply_keep_alive);
      if (!reply_keep_alive) return;
      continue;
    }

    if (method == "GET" && (path == "/v1/models" || path == "/models")) {
      const int64_t created = std::chrono::duration_cast<std::chrono::seconds>(
                                  std::chrono::system_clock::now().time_since_epoch())
                                  .count();
      nlohmann::json model_meta = {
          {"vocab_type", 2},
          {"n_vocab", engine_.vocab_size()},
          {"n_ctx", engine_.max_context_len()},
          {"n_ctx_train", engine_.model_max_context_len()},
          {"n_embd", engine_.embed_dim()},
          {"modalities", {{"vision", engine_.has_vision()}, {"audio", engine_.has_audio()}}},
      };
      nlohmann::json input_modalities = engine_.has_vision()
                                            ? nlohmann::json::array({"text", "image"})
                                            : nlohmann::json::array({"text"});
      nlohmann::json output_modalities = engine_.is_decision_mode()
                                             ? nlohmann::json::array({"decisions"})
                                             : nlohmann::json::array({"text"});
      nlohmann::json architecture = {
          {"input_modalities", input_modalities},
          {"output_modalities", output_modalities},
      };
      if (engine_.is_decision_mode()) {
        architecture["decision_primitives"] =
            engine_.is_d1_decision()
                ? nlohmann::json::array({"noul", "choice", "score", "number", "box", "boxes"})
                : nlohmann::json::array({"noul", "choice", "score"});
      }
      nlohmann::json resp = {
          {"object", "list"},
          {"models", {{{"name", cfg_.model_alias}, {"model", cfg_.model_alias}}}},
          {"data",
           {{
               {"id", cfg_.model_alias},
               {"object", "model"},
               {"created", created},
               {"owned_by", "llamacpp"},
               {"architecture", architecture},
               {"meta", model_meta},
           }}},
      };
      send_json_response(client_fd, 200, "OK", resp, reply_keep_alive);
      if (!reply_keep_alive) return;
      continue;
    }

    if (method == "GET" && path == "/props") {
      const bool supports_thinking = engine_.has_think_tags() || !engine_.uses_chatml();
      nlohmann::json props = {
          {"version", kServerVersion},
          {"runtime", "rknn3"},
          {"mode", engine_.is_decision_mode() ? "decision" : "chat"},
          {"build_info", std::string("neomind-rkllm-server ") + kServerVersion + " (rknn3)"},
          {"default_generation_settings",
           {
               {"model", cfg_.model_path},
               {"n_ctx", engine_.max_context_len()},
               {"params",
                {
                    {"n_ctx", engine_.max_context_len()},
                    {"n_predict", cfg_.default_max_new_tokens},
                    {"temperature", cfg_.default_temp},
                    {"top_p", cfg_.default_top_p},
                    {"top_k", cfg_.default_top_k},
                }},
           }},
          {"total_slots", 1},
          {"model_path", cfg_.model_path},
          {"model_alias", cfg_.model_alias},
          {"modalities", {{"vision", engine_.has_vision()}, {"audio", engine_.has_audio()}}},
          {"chat_template_caps",
           {
               {"supports_tools", !engine_.is_decision_mode()},
               {"supports_tool_calls", !engine_.is_decision_mode()},
               {"supports_parallel_tool_calls", !engine_.is_decision_mode()},
               {"supports_system_role", true},
               {"supports_thinking", !engine_.is_decision_mode() && supports_thinking},
           }},
      };
      if (engine_.has_vision()) {
        props["vision_cache_entries"] = engine_.vision_cache_entries();
        props["vision_cache_hits"] = engine_.vision_cache_hits();
      }
      props["dmc_boost_enabled"] = engine_.dmc_boost_enabled();
      props["dmc_boost_target_mhz"] = engine_.dmc_boost_target_mhz();
      props["dmc_boost_activations"] = engine_.dmc_boost_activations();
      if (engine_.is_decision_mode()) {
        props["decision_arch"] = engine_.is_d1_decision() ? "d1" : "intern";
        props["decision_temp"] = engine_.decision_temp();
        props["decision_incremental"] = engine_.is_d1_decision() ? false : cfg_.decision_incremental;
        props["decision_primitives"] =
            engine_.is_d1_decision()
                ? nlohmann::json::array({"noul", "choice", "score", "number", "box", "boxes"})
                : nlohmann::json::array({"noul", "choice", "score"});
        if (engine_.is_d1_decision()) {
          props["decision_buckets"] = engine_.d1_buckets();
          if (engine_.has_vision()) {
            props["decision_vision_size"] = engine_.d1_vision_size();
            props["decision_vision_tokens"] = engine_.d1_image_tokens();
          }
        }
      }
      send_json_response(client_fd, 200, "OK", props, reply_keep_alive);
      if (!reply_keep_alive) return;
      continue;
    }

    if (method == "GET" && path == "/slots") {
      nlohmann::json slots = nlohmann::json::array({
          {
              {"id", 0},
              {"n_ctx", engine_.max_context_len()},
              {"is_processing", engine_.is_busy()},
              {"queue_depth", engine_.queue_depth()},
              {"active_connections", active_conns_.load(std::memory_order_relaxed)},
              {"sampling_mode", cfg_.sampling_mode},
              {"model", cfg_.model_alias},
          },
      });
      send_json_response(client_fd, 200, "OK", slots, reply_keep_alive);
      if (!reply_keep_alive) return;
      continue;
    }

    if (method == "POST" && path == "/tokenize") {
      nlohmann::json tj;
      try {
        tj = nlohmann::json::parse(body);
      } catch (const std::exception& e) {
        send_error_response(client_fd, 400, "Bad Request", "invalid_request_error",
                            std::string("invalid JSON: ") + e.what(), reply_keep_alive);
        if (!reply_keep_alive) return;
        continue;
      }
      if (!tj.is_object() || !tj.contains("content") || !tj["content"].is_string()) {
        send_error_response(client_fd, 400, "Bad Request", "invalid_request_error",
                            "'content' string is required", reply_keep_alive);
        if (!reply_keep_alive) return;
        continue;
      }
      bool add_special = tj.contains("add_special") && truthy(tj["add_special"], false);
      std::vector<int32_t> toks = engine_.tokenize_for_api(tj["content"].get<std::string>(), add_special);
      send_json_response(client_fd, 200, "OK", {{"tokens", toks}}, reply_keep_alive);
      if (!reply_keep_alive) return;
      continue;
    }

    if (method == "POST" && path == "/detokenize") {
      nlohmann::json dj;
      try {
        dj = nlohmann::json::parse(body);
      } catch (const std::exception& e) {
        send_error_response(client_fd, 400, "Bad Request", "invalid_request_error",
                            std::string("invalid JSON: ") + e.what(), reply_keep_alive);
        if (!reply_keep_alive) return;
        continue;
      }
      if (!dj.is_object() || !dj.contains("tokens") || !dj["tokens"].is_array()) {
        send_error_response(client_fd, 400, "Bad Request", "invalid_request_error",
                            "'tokens' integer array is required", reply_keep_alive);
        if (!reply_keep_alive) return;
        continue;
      }
      std::vector<int32_t> toks;
      toks.reserve(dj["tokens"].size());
      bool bad_tok = false;
      for (const auto& t : dj["tokens"]) {
        if (!t.is_number_integer()) {
          send_error_response(client_fd, 400, "Bad Request", "invalid_request_error",
                              "'tokens' must contain integers", reply_keep_alive);
          bad_tok = true;
          break;
        }
        toks.push_back(t.get<int32_t>());
      }
      if (bad_tok) {
        if (!reply_keep_alive) return;
        continue;
      }
      std::string text = engine_.detokenize_for_api(std::move(toks));
      send_json_response(client_fd, 200, "OK", {{"content", text}}, reply_keep_alive);
      if (!reply_keep_alive) return;
      continue;
    }

    if (method == "POST" && (path == "/v1/systemone" || path == "/v1/decisions")) {
      if (!engine_.is_decision_mode()) {
        send_error_response(client_fd, 501, "Not Implemented", "unsupported_endpoint",
                            "Server is not running in decision mode", reply_keep_alive);
        if (!reply_keep_alive) return;
        continue;
      }
      nlohmann::ordered_json sj;
      try {
        // Use ordered_json so choice/score option order matches prompt symbols (A, B, C...).
        sj = nlohmann::ordered_json::parse(body);
      } catch (const std::exception& e) {
        send_error_response(client_fd, 400, "Bad Request", "invalid_request_error",
                            std::string("invalid JSON: ") + e.what(), reply_keep_alive);
        if (!reply_keep_alive) return;
        continue;
      }
      auto abort_fn = [client_fd, this]() {
        return !running_.load(std::memory_order_acquire) || is_socket_disconnected(client_fd);
      };
      DecisionRunResult dr = engine_.run_decision(sj, abort_fn);
      if (dr.http_status == 200) {
        send_ordered_json_response(client_fd, 200, "OK", dr.body, reply_keep_alive);
      } else {
        const char* status_text = (dr.http_status == 400)   ? "Bad Request"
                                  : (dr.http_status == 503) ? "Service Unavailable"
                                  : (dr.http_status == 499) ? "Client Closed Request"
                                                            : "Internal Server Error";
        const char* err_type = (dr.http_status == 400) ? "invalid_request_error" : "server_error";
        send_error_response(client_fd, dr.http_status, status_text, err_type,
                            dr.error, reply_keep_alive);
      }
      if (!reply_keep_alive) return;
      continue;
    }

    if (method != "POST" || (path != "/v1/chat/completions" && path != "/chat/completions")) {
      send_error_response(client_fd, 404, "Not Found", "not_found_error", "not found", reply_keep_alive);
      if (!reply_keep_alive) return;
      continue;
    }

    if (engine_.is_decision_mode()) {
      send_error_response(client_fd, 400, "Bad Request", "invalid_request_error",
                          "Decision-only server does not support chat completions; use POST /v1/systemone",
                          reply_keep_alive);
      if (!reply_keep_alive) return;
      continue;
    }

    nlohmann::json j;
    try {
      j = nlohmann::json::parse(body);
    } catch (const std::exception& e) {
      send_error_response(client_fd, 400, "Bad Request", "invalid_request_error",
                          std::string("invalid JSON: ") + e.what(), reply_keep_alive);
      if (!reply_keep_alive) return;
      continue;
    }

    if (!j.is_object() || !j.contains("messages")) {
      send_error_response(client_fd, 400, "Bad Request", "invalid_request_error",
                          "'messages' is required", reply_keep_alive);
      if (!reply_keep_alive) return;
      continue;
    }

    SparkPromptOptions popts;
    popts.enable_thinking = cfg_.default_thinking;
    popts.reasoning_effort = cfg_.default_effort;

    if (j.contains("enable_thinking")) {
      popts.enable_thinking = truthy(j["enable_thinking"], popts.enable_thinking);
    }
    if (j.contains("reasoning_effort") && j["reasoning_effort"].is_string()) {
      std::string e = j["reasoning_effort"].get<std::string>();
      for (char& ch : e) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
      }
      if (e == "none" || e == "minimal") {
        popts.enable_thinking = false;
      } else if (e == "low" || e == "medium") {
        popts.reasoning_effort = "low";
      } else if (e == "high" || e == "xhigh" || e == "max") {
        popts.reasoning_effort = "high";
      }
    }
    nlohmann::json extra = (j.contains("extra_body") && j["extra_body"].is_object())
                               ? j["extra_body"]
                               : nlohmann::json::object();
    if (j.contains("chat_template_kwargs") && j["chat_template_kwargs"].is_object()) {
      const auto& k = j["chat_template_kwargs"];
      if (k.contains("enable_thinking")) popts.enable_thinking = truthy(k["enable_thinking"], popts.enable_thinking);
      if (k.contains("thinking")) popts.enable_thinking = truthy(k["thinking"], popts.enable_thinking);
    }
    if (extra.contains("enable_thinking")) {
      popts.enable_thinking = truthy(extra["enable_thinking"], popts.enable_thinking);
    }

    bool budget_explicit = false;
    int raw_budget = 0;
    auto parse_budget = [&](const nlohmann::json& obj) {
      if (obj.contains("thinking_budget") && obj["thinking_budget"].is_number_integer()) {
        raw_budget = obj["thinking_budget"].get<int>();
        budget_explicit = true;
      }
      if (obj.contains("reasoning_budget") && obj["reasoning_budget"].is_number_integer()) {
        raw_budget = obj["reasoning_budget"].get<int>();
        budget_explicit = true;
      }
    };
    if (j.contains("chat_template_kwargs") && j["chat_template_kwargs"].is_object()) {
      parse_budget(j["chat_template_kwargs"]);
    }
    parse_budget(j);
    parse_budget(extra);

    int resolved_thinking_budget = cfg_.default_thinking_budget;
    if (budget_explicit) {
      if (raw_budget == 0) {
        popts.enable_thinking = false;
        resolved_thinking_budget = 0;
      } else if (raw_budget < 0) {
        resolved_thinking_budget = 0;
      } else {
        resolved_thinking_budget = raw_budget;
      }
    }

    if (j.contains("response_format") && j["response_format"].is_object()) {
      const auto& rf = j["response_format"];
      if (rf.contains("type") && rf["type"].is_string()) {
        const std::string rtype = rf["type"].get<std::string>();
        if (rtype == "json_object") {
          popts.json_mode = true;
        } else if (rtype == "json_schema") {
          popts.json_mode = true;
          if (rf.contains("json_schema") && rf["json_schema"].is_object() &&
              rf["json_schema"].contains("schema")) {
            popts.json_schema_hint = rf["json_schema"]["schema"].dump();
          }
        }
      }
    }

    if (j.contains("tool_choice")) {
      const auto& tc = j["tool_choice"];
      if (tc.is_string()) {
        popts.tool_choice = tc.get<std::string>();
        if (popts.tool_choice == "required") popts.require_tool = true;
      } else if (tc.is_object() && tc.contains("function") && tc["function"].is_object() &&
                 tc["function"].contains("name") && tc["function"]["name"].is_string()) {
        popts.tool_choice = "required";
        popts.require_tool = true;
        popts.forced_tool_name = tc["function"]["name"].get<std::string>();
      }
    }

    bool cache_prompt = true;
    if (j.contains("cache_prompt") && j["cache_prompt"].is_boolean()) {
      cache_prompt = j["cache_prompt"].get<bool>();
    } else if (extra.contains("cache_prompt") && extra["cache_prompt"].is_boolean()) {
      cache_prompt = extra["cache_prompt"].get<bool>();
    }

    popts.image_placeholder = cfg_.vision_start;
    nlohmann::json tools = j.contains("tools") ? j["tools"] : nlohmann::json::array();
    std::unordered_map<size_t, std::string> reasoning_overrides;
    std::vector<ReasoningTurnEntry> applied_reasoning_entries;
    if (cache_prompt) {
      reasoning_overrides = engine_.build_reasoning_overrides(
          popts.enable_thinking, popts.reasoning_effort, popts.json_mode, popts.json_schema_hint, tools,
          j["messages"], &applied_reasoning_entries);
      if (!reasoning_overrides.empty()) {
        popts.assistant_body_overrides = &reasoning_overrides;
      }
    }
    SparkPromptResult formatted = engine_.uses_chatml()
                                      ? format_chatml_prompt(j["messages"], tools, popts)
                                      : format_spark_prompt(j["messages"], tools, popts);
    if (!formatted.ok) {
      send_error_response(client_fd, 400, "Bad Request", "invalid_request_error",
                          formatted.error, reply_keep_alive);
      if (!reply_keep_alive) return;
      continue;
    }
    if (j.contains("image_data") &&
        !apply_llama_image_data(j["image_data"], formatted, cfg_.vision_start)) {
      send_error_response(client_fd, 400, "Bad Request", "invalid_request_error",
                          formatted.error, reply_keep_alive);
      if (!reply_keep_alive) return;
      continue;
    }
    if (!formatted.audios.empty() && !engine_.has_audio()) {
      send_error_response(client_fd, 400, "Bad Request", "invalid_request_error",
                          "audio input is not supported by this model", reply_keep_alive);
      if (!reply_keep_alive) return;
      continue;
    }
    if (!formatted.images.empty() && !engine_.has_vision()) {
      send_error_response(client_fd, 400, "Bad Request", "invalid_request_error",
                          "image input is not supported by this model", reply_keep_alive);
      if (!reply_keep_alive) return;
      continue;
    }

    GenerateRequest greq;
    greq.prompt_text = std::move(formatted.text);
    greq.images = std::move(formatted.images);
    greq.applied_reasoning_entries = std::move(applied_reasoning_entries);
    greq.enable_thinking = popts.enable_thinking;
    greq.parse_tools = formatted.parse_tools;
    greq.start_in_thinking = formatted.start_in_thinking;
    greq.prefilled_prefix = std::move(formatted.prefilled_prefix);
    greq.reasoning_format = cfg_.default_reasoning_format;
    if (j.contains("reasoning_format") && j["reasoning_format"].is_string()) {
      greq.reasoning_format = j["reasoning_format"].get<std::string>();
    } else if (extra.contains("reasoning_format") && extra["reasoning_format"].is_string()) {
      greq.reasoning_format = extra["reasoning_format"].get<std::string>();
    }
    auto add_stops = [&](const nlohmann::json& obj) {
      if (!obj.contains("stop")) return;
      const auto& st = obj["stop"];
      if (st.is_string()) {
        std::string s = st.get<std::string>();
        if (!s.empty()) greq.stops.push_back(std::move(s));
      } else if (st.is_array()) {
        for (const auto& item : st) {
          if (item.is_string()) {
            std::string s = item.get<std::string>();
            if (!s.empty()) greq.stops.push_back(std::move(s));
          }
        }
      }
    };
    add_stops(j);
    add_stops(extra);

    greq.cache_prompt = cache_prompt;
    greq.turn_prefix_hash = hash_reasoning_prefix(
        engine_.uses_chatml(), popts.enable_thinking, popts.reasoning_effort, popts.json_mode,
        popts.json_schema_hint, tools, j["messages"], j["messages"].size());

    greq.temperature = cfg_.default_temp;
    greq.top_p = cfg_.default_top_p;
    greq.top_k = cfg_.default_top_k;
    greq.repeat_penalty = cfg_.default_repeat_penalty;
    greq.freq_penalty = cfg_.default_freq_penalty;
    greq.pres_penalty = cfg_.default_pres_penalty;
    greq.thinking_budget = resolved_thinking_budget;

    auto get_float = [&](const nlohmann::json& obj, const char* k, float& dst) {
      if (obj.contains(k) && obj[k].is_number()) dst = obj[k].get<float>();
    };
    get_float(j, "temperature", greq.temperature);
    get_float(j, "top_p", greq.top_p);
    get_float(j, "repeat_penalty", greq.repeat_penalty);
    get_float(j, "repetition_penalty", greq.repeat_penalty);
    get_float(j, "frequency_penalty", greq.freq_penalty);
    get_float(j, "presence_penalty", greq.pres_penalty);
    if (j.contains("top_k") && j["top_k"].is_number_integer()) greq.top_k = j["top_k"].get<int>();
    get_float(extra, "temperature", greq.temperature);
    get_float(extra, "top_p", greq.top_p);
    get_float(extra, "repeat_penalty", greq.repeat_penalty);
    if (extra.contains("top_k") && extra["top_k"].is_number_integer()) greq.top_k = extra["top_k"].get<int>();

    for (const char* k : {"max_tokens", "max_completion_tokens", "n_predict", "max_new_tokens"}) {
      if (j.contains(k) && j[k].is_number_integer() && greq.max_new_tokens == 0) {
        int v = j[k].get<int>();
        if (v > 0) greq.max_new_tokens = v;
      }
    }
    if (extra.contains("n_predict") && extra["n_predict"].is_number_integer() && greq.max_new_tokens == 0) {
      int v = extra["n_predict"].get<int>();
      if (v > 0) greq.max_new_tokens = v;
    }

    if (j.contains("seed") && j["seed"].is_number_integer()) {
      int64_t s = j["seed"].get<int64_t>();
      if (s > 0) greq.seed = static_cast<uint64_t>(s);
    }

    // Validate context length, decode/resize images, and tokenize BEFORE acquiring NPU lock or emitting SSE 200 OK.
    PreparedRequest prepared;
    std::string prep_err;
    if (engine_.prepare_request(greq, prepared, prep_err) != 0) {
      if (prepared.overflow_max_ctx > 0) {
        send_json_response(
            client_fd, 400, "Bad Request",
            {{"error",
              {{"message", prep_err},
               {"type", "exceed_context_size_error"},
               {"code", 400},
               {"n_prompt_tokens", prepared.overflow_prompt_tokens},
               {"n_ctx", prepared.overflow_max_ctx}}}},
            reply_keep_alive);
      } else {
        send_error_response(client_fd, 400, "Bad Request", "invalid_request_error",
                            prep_err, reply_keep_alive);
      }
      if (!reply_keep_alive) return;
      continue;
    }

    const bool stream = j.contains("stream") && truthy(j["stream"], false);
    const std::string cid = gen_chat_id();
    const int64_t created = std::chrono::duration_cast<std::chrono::seconds>(
                                std::chrono::system_clock::now().time_since_epoch())
                                .count();

    if (!stream) {
      std::string reasoning_acc;
      std::string content_acc;
      std::vector<nlohmann::json> tool_calls_acc;

      EngineCallbacks cb;
      cb.stream.on_reasoning = [&](const std::string& s) { reasoning_acc += s; };
      cb.stream.on_content = [&](const std::string& s) { content_acc += s; };
      cb.stream.on_tool_call = [&](const ParsedToolCall& tc) {
        tool_calls_acc.push_back({
            {"id", tc.id},
            {"type", "function"},
            {"function", {{"name", tc.name}, {"arguments", tc.arguments_json}}},
        });
      };
      cb.is_aborted = [&]() { return is_socket_disconnected(client_fd); };

      GenerateStats st = engine_.generate(prepared, cb);
      if (st.ret == -499) {
        return;
      }
      if (st.ret == -503) {
        send_error_response(client_fd, 503, "Service Unavailable", "server_busy",
                            st.error, reply_keep_alive);
        if (!reply_keep_alive) return;
        continue;
      }
      if (st.ret != 0) {
        send_error_response(client_fd, 500, "Internal Server Error", "server_error",
                            st.error, reply_keep_alive);
        if (!reply_keep_alive) return;
        continue;
      }

      nlohmann::json msg = {{"role", "assistant"}};
      if (!tool_calls_acc.empty()) {
        msg["content"] = content_acc.empty() ? nlohmann::json(nullptr) : nlohmann::json(content_acc);
        msg["tool_calls"] = tool_calls_acc;
      } else {
        msg["content"] = content_acc;
      }
      if (!reasoning_acc.empty()) {
        msg["reasoning_content"] = reasoning_acc;
      }

      nlohmann::json resp = {
          {"id", cid},
          {"object", "chat.completion"},
          {"created", created},
          {"model", cfg_.model_alias},
          {"choices", {{{"index", 0}, {"message", msg}, {"finish_reason", st.finish_reason}}}},
          {"usage", build_usage_json(st)},
          {"timings", build_timings_json(st)},
      };
      send_json_response(client_fd, 200, "OK", resp, reply_keep_alive);
      if (!reply_keep_alive) return;
      continue;
    }

    // Streaming SSE response: defer headers until engine_.generate() passes queue & validation.
    std::atomic<bool> sse_started{false};
    std::atomic<bool> send_broken{false};
    auto emit_sse = [&](const nlohmann::json& chunk) {
      if (send_broken.load()) return;
      std::string line = "data: " + chunk.dump() + "\n\n";
      if (!send_chunk(client_fd, line)) {
        send_broken.store(true);
      }
    };

    int tc_idx = 0;
    EngineCallbacks cb;
    cb.on_start = [&]() {
      const char* sse_hdr =
          "HTTP/1.1 200 OK\r\n"
          "Content-Type: text/event-stream; charset=utf-8\r\n"
          "Access-Control-Allow-Origin: *\r\n"
          "Access-Control-Allow-Headers: *\r\n"
          "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
          "Cache-Control: no-cache\r\n"
          "Connection: close\r\n"
          "Transfer-Encoding: chunked\r\n\r\n";
      if (!write_all(client_fd, sse_hdr, std::strlen(sse_hdr))) {
        send_broken.store(true);
        return;
      }
      sse_started.store(true);
      emit_sse({
          {"id", cid},
          {"object", "chat.completion.chunk"},
          {"created", created},
          {"model", cfg_.model_alias},
          {"choices", {{{"index", 0}, {"delta", {{"role", "assistant"}, {"content", ""}}}, {"finish_reason", nullptr}}}},
      });
    };
    cb.on_prefill_progress = [&](int fed, int total) {
      if (send_broken.load()) return;
      char comment[64];
      int n = std::snprintf(comment, sizeof(comment), ": prefill %d/%d\n\n", fed, total);
      if (n > 0 && !send_chunk(client_fd, std::string(comment, static_cast<size_t>(n)))) {
        send_broken.store(true);
      }
    };
    cb.stream.on_reasoning = [&](const std::string& s) {
      emit_sse({
          {"id", cid},
          {"object", "chat.completion.chunk"},
          {"created", created},
          {"model", cfg_.model_alias},
          {"choices", {{{"index", 0}, {"delta", {{"reasoning_content", s}}}, {"finish_reason", nullptr}}}},
      });
    };
    cb.stream.on_content = [&](const std::string& s) {
      emit_sse({
          {"id", cid},
          {"object", "chat.completion.chunk"},
          {"created", created},
          {"model", cfg_.model_alias},
          {"choices", {{{"index", 0}, {"delta", {{"content", s}}}, {"finish_reason", nullptr}}}},
      });
    };
    cb.stream.on_tool_call = [&](const ParsedToolCall& tc) {
      nlohmann::json delta_tc = {
          {"index", tc_idx++},
          {"id", tc.id},
          {"type", "function"},
          {"function", {{"name", tc.name}, {"arguments", tc.arguments_json}}},
      };
      emit_sse({
          {"id", cid},
          {"object", "chat.completion.chunk"},
          {"created", created},
          {"model", cfg_.model_alias},
          {"choices", {{{"index", 0}, {"delta", {{"tool_calls", {delta_tc}}}}, {"finish_reason", nullptr}}}},
      });
    };
    cb.is_aborted = [&]() { return send_broken.load() || is_socket_disconnected(client_fd); };

    GenerateStats st = engine_.generate(prepared, cb);
    if (!sse_started.load()) {
      if (st.ret == -503) {
        send_error_response(client_fd, 503, "Service Unavailable", "server_busy", st.error, false);
      } else if (st.ret != -499) {
        send_error_response(client_fd, 500, "Internal Server Error", "server_error", st.error, false);
      }
      return;
    }
    if (!send_broken.load() && st.ret != -499) {
      if (st.ret != 0) {
        emit_sse({{"error", {{"message", st.error}, {"type", "server_error"}, {"code", 500}}}});
      } else {
        emit_sse({
            {"id", cid},
            {"object", "chat.completion.chunk"},
            {"created", created},
            {"model", cfg_.model_alias},
            {"choices", {{{"index", 0}, {"delta", nlohmann::json::object()}, {"finish_reason", st.finish_reason}}}},
            {"usage", build_usage_json(st)},
            {"timings", build_timings_json(st)},
        });
      }
      send_chunk(client_fd, "data: [DONE]\n\n");
      write_all(client_fd, "0\r\n\r\n", 5);
    }
    return;
  }
}

}  // namespace neomind_rkllm
