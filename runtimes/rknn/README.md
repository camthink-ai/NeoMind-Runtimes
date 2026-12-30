# RKNN3 Runtime (`neomind-rkllm-server`, Rockchip RK3572 / RK1828) — Active (`v0.6.0`)

Clean-room OpenAI-compatible HTTP inference server (**CamThink NeoMind RKNN3 Runtime License**) for Rockchip
RKNPU3 (`RK1828` coprocessor + `RK3572` host on-chip `/dev/rknpu3`), hosted cleanly without
redistributing any Rockchip proprietary binaries.

## Gate #1 Resolution: Clean-Room + Dynamic Linking Only

- **Previous blocker (2026-10)**: Redistributing Rockchip's proprietary `librknn3_api.so` /
  `librknn3_api_rkcp.so` or wrapping AGPL/GPL-3.0 code was disallowed without written
  permission from Rockchip.
- **Solution (`neomind-rkllm-server` v0.6.0)**:
  1. Written from scratch by CamThink under the **CamThink NeoMind RKNN3 Runtime License** in `runtimes/rknn/neomind-rkllm-server/`
     (uses only Apache-2.0 headers/tokenizer from `airockchip/rknn3-model-zoo`, Apache-2.0 `mlc-ai/tokenizers-cpp`, MIT `nlohmann/json`, and MIT/PD `stb_image`).
  2. **Commercial Hardware Restriction**: Free for commercial & non-commercial use on official CamThink hardware and for non-commercial evaluation; **commercial use on non-CamThink hardware requires prior written authorization from CamThink (`https://www.camthink.ai`)**.
  2. Release tarballs (`neomind-rkllm-server-<ver>-linux-aarch64-rknn3.tar.gz`) contain
     **ONLY** `bin/neomind-rkllm-server`, `THIRD_PARTY_NOTICES.md`, and `LICENSE` — **ZERO** `.so` files.
  3. At runtime, the binary dynamically links the board's pre-installed `/usr/lib/librknn3_api.so`
     and `/userdata/v120/api/librknn3_api.so` (`INSTALL_RPATH "$ORIGIN/lib:/userdata/v120/api"`).

## Multimodal & Vision Companion (`v0.3.0`)

- **VLM Companion on RK3572 On-Chip NPU**: Supports `--device-id native` + `--vision <vision.rknn>` +
  `ChatML` prompt formatting for **MiniCPM-V-4.7-1B** (`role: "vlm"`, `:29385`), running alongside
  the text LLM on `RK1828` (`Spark-X2.6-1.7B`, `:29375`) without competing for coprocessor DDR.
- **`/props` capability reporting**: Advertises `modalities.vision = true` when `--vision` is loaded so
  NeoMind automatically enables `supports_multimodal` (`vision` tool & chat image delegation).
- **Audio hook**: Reserved `--audio <audio.rknn>` flag and manifest `"audio"` file role ready for
  upcoming RKNN3 Omni/ASR companion packages.

## Verified RK3572 + RK1828 Benchmarks (`Spark-X2.6-1.7B-65536`, 64K ctx)

- **`d1-2B` Transposed Mask `[1, S, 1, S]` & `mb1024` Full 10/10 System One (`v0.6.0`, `CamThink/d1-2B-RKNN3`)**: Adds backward-compatible transposed `[1, S, 1, S]` mask support (`build_d1_masks(..., transposed)` + strict `NCHW`/stride auto-detection), eliminating the RK1828 Core-0 `NC1HWC2` 16× channel padding bloat (`mb1024` Core-0 internal `107.00 → 23.01 MiB`, `-78.5%`; `mb512` `28.00 → 11.01 MiB`, `-60.7%`), plus balanced-mode DMC crash recovery and vision cache dimension guards. Verified co-residing with live **`Spark-X2.6-1.7B 64K`**: RK1828 `mb1024-tmask` (text-only, **`245.27 MB` free DDR**) passes **10/10 System One pillars (`1,810/1,810`, 0 overflow, 0 timeout)** (`stop_gate=94.2%`, `patrol_gate=96.0% skip`, `device_discovery=97.5%`, `im_agent_routing=100.0%` @ `259 ms` compact / `523 ms` dup, `skill_routing F1@3=68.8%`); RK1828 `mb512-tmask + 16×16 Vision` leaves **`272.18 MB` free DDR** (`+17 MB`, `65.5 ms` warm 1Q, `110.8 ms` cold / `66.8 ms` warm PNG vision); RK3572 native 1-core `mb1024-tmask` runs at **`1.13 GiB` `VmHWM`** (`235.0 ms` `128`, `997.1 ms` `512`, `2,123.6 ms` `1024`) and `mb512-tmask` at **`1.03 GiB` `VmHWM`**.
- **`d1-2B` Multi-Bucket No-Gather + `16×16 W4A16` Vision (`v0.5.9`, `CamThink/d1-2B-RKNN3`)**: Eliminates the `588.95 ms` tail `GatherElements` NPU bottleneck by adding backward-compatible 7-input CPU gather (`d1_gather_slot_hidden_fp16`), `dlsym`-resolved `rknn3_mem_sync_range` partial bucket sync, dynamic multi-bucket `[128, 256, 512]` dispatch, `16×16` (`256×256 → 64 tok`) `W4A16` vision support (`-47%` weight / `1.29×–1.57×` faster raw vision), native RK3572 LPDDR DMC boost (`--dmc-boost`), `/dev/rknpu3` cross-process flock (`--npu-lock`), generalized LRU vision cache (`--vision-cache-mb`), and multi-threaded RGB bilinear resize. Verified on **RK1828 (8-core, triple-resident with live `Spark-X2.6-1.7B 64K`)**: **`62.1 ms` 1Q** (`text=55.4 ms`, **11.6× faster**), **`117.0 ms` 3Q packed**, **`243.9 ms` `S=512` 4Q**, **`221.2 ms` cold / `136.5 ms` warm `bus.jpg` (`~34 ms/q`)**, **`152.8 ms` `boxes(max=3)`**, **`260.35 MB` free DDR**. Verified on **RK3572 native 1-core `/dev/rknpu3`**: **`234.5 ms` 1Q** (**4.9× faster**), **`502.4 ms` 3Q packed**, **`1,022.0 ms` `S=512` 4Q**, **`614.3 ms` cold (`vis=82.2 ms`) / `520.5 ms` warm `bus.jpg`** (**6.0× faster**), **`1,208 MB` peak `VmHWM`**.
- **Native `LiquidAI/d1-2B` KV-Free Decision Backend (`v0.5.8`, `CamThink/d1-2B-RKNN3`)**: Adds native HuggingFace `tokenizer.json` (`tokenizers-cpp`), `--decision-arch auto|intern|d1`, `--calibration`, precomputed RoPE `safetensors`, shared-internal + aliased Vision/Text I/O buffers for triple-residency with `Spark-X2.6-1.7B-65536` (`64K`), all 6 System One primitives (`noul`, `choice` incl. `multiple`, `score`, `number`, `box`, `boxes`), pre-decode 4-entry LRU vision cache, ARMv8.0-A NEON batched sparse readout, short-token cache pre-warm, and `/props` `decision_temp` sync fix. Verified on RK1828 (8-core) with `d1-2B (S=512 W4A16 text + 24×24 W8A16 Vision)`: `818–832 ms` text (1–3Q packed), `974.5 ms` cold / `844.9–848.8 ms` warm `bus.jpg` (`~140 ms/q` at 6Q), `872.2 ms` `boxes(max=3)`, `box IoU=0.9914` vs PT, `1095 MB` DDR used (`185.3 MB` free alongside `Spark-1.7B 64K`), `242.6 MB` host `VmRSS`, `50 °C`. Also verified on **RK3572 native 1-core `/dev/rknpu3`** (`d1-2b-rk3572`, no RK1828 required): `9.85 s` load, `3.1–3.3 s` text, `3.68 s` cold (`vis=376 ms`) / `3.15 s` warm `bus.jpg` (`--keep-vision on`, `shared_io=yes`), `box IoU=0.9892`, `1,315 MB` peak `VmHWM`, `0 MB` RK1828 DDR (zero contention with `:29375` `725–745 ms`).
- **System One Incremental Prefill & Full Protocol Alignment (`v0.5.7`)**: Adds incremental multi-question decision prefill (`--decision-incremental`), `POST /v1/decisions` alias, `GET /v1/models` `architecture.decision_primitives` + `meta.n_ctx`, 1-key partial `noul.criteria`, `score_readout` (`mean`/`median`/`argmax`), `abstain_below`, `set_size`, image-only `state: null`, and explicit unsupported-primitive errors for `multiple`/`number`/`box`/`boxes`.
- **System One Decision Mode (`v0.5.6`, `POST /v1/systemone`)**: Adds `--mode decision`, `--decision-temp`, `--keep-vision on|off`, `MADV_RANDOM` embed mmap, fresh per-field `rknn3_session` logit extraction, and `GET /v1/models` `architecture.output_modalities: ["decisions"]` + `input_modalities`. Verified co-residing with `Spark-X2.6-1.7B-65536` on RK1828 (8-core) using `Intern-Decision-0.8B (W4A16 + Vision)`: `332 ms` 1-question P50, `689–747 ms` 2-question, `882–931 ms` multimodal `bus.jpg` with `--keep-vision on` (`621 MB` DDR used, `660 MB` still free of 5120 MB; `0.32 MB` SRV heap; `91 MB` host RSS).
- **Chunked Prefill KV Preservation & `librknn3_api.so` Decoupling (`v0.5.5`)**: Fixes prior-chunk KV drop on the final prefill slice when `keep_history=0` (`cache_prompt: false`, `--kv off`, or recurrent models) and clears KV after generation; drops redundant `librknn3_api_rkcp.so` `DT_NEEDED` link for pure RK3572 hosts. Verified on RK1828 with `Spark-X2.6-4B-65536-int8kv` (`rknn3-toolkit 1.2.0`, Q8 KV, `--ctx 32768`, `63.1–69.3 tok/s`, `28K` NIAH recall) and on RK3572 native NPU with `MiniCPM-V-4.7-1B` (`rknn3-toolkit 1.2.0`, `20.14–20.25 tok/s`).
- **64K Chunked Prefill & Multi-Turn KV Reuse (`v0.5.4`)**: Bounded chunked prefill (`<= 4096` tokens/chunk) with SSE `: prefill` keepalive and client-disconnect abort (`POLLIN | MSG_PEEK`); exact `ActiveReasoningCache` + generated token commit into `tok_cache_` delivers `95.2%` median `kind=tail` KV prefix reuse across 64K agent workloads (`267/344 = 77.6%` overall vs `80.2%` GGUF baseline across all 6 NeoMind eval suites, `100%` on `safety20`, `87.5%` on `context24`, `82.6%` on `full138` up to `60,738` prompt tokens, and `99.92%` KV reuse at `62.4K` direct multi-turn recall).
- **Previous decode baseline (`v0.5.2`, `--sampling-mode auto` device sampling)**: `90.61 tok/s` avg (`102.69 tok/s` max `<4K` ctx; `78.93 tok/s` overall avg across 64K agent workloads), forced `tool_choice` `<tool_call>` prefill, two-phase `thinking_budget` close + bounded `phase2_max_tokens_cap` + long-period/8-gram streaming repetition guard, low-RAM (`<=4GB`) automatic checkpoint safeguard (`zero OOM`)
- **Native VLM companion (`MiniCPM-V-4.7-1B` on `/dev/rknpu3`)**: `9.63 – 9.66 tok/s` (+34% over `v0.4.0`)
- **4-turn KV prefix cache rewind (`4096 → 8192 → 10240`)**: `ret=0`, `--ckpt-interval 2048`
- **NPU DDR usage**: `3835 / 5120 MB` (`rknn-smi info -t memory`)
- **HTTP/OpenAI compatibility (`llama-server` contract)**:
  - `GET /health` & `GET /healthz`
  - `GET /props` (`runtime: "rknn3"`, `version`, `build_info`, `default_generation_settings.n_ctx` + `params`, `total_slots: 1`, `modalities.{vision,audio}`, `chat_template_caps.{supports_tools,supports_tool_calls,supports_parallel_tool_calls,supports_system_role,supports_thinking}`)
  - `GET /v1/models` & `GET /models` (`meta.{vocab_type,n_vocab,n_ctx_train,n_embd,modalities}`)
  - `GET /slots`, `POST /tokenize`, `POST /detokenize`, `OPTIONS` CORS preflight, and `--api-key` Bearer enforcement
  - `POST /v1/chat/completions` & `POST /chat/completions` (SSE + non-stream, `image_url`, `input_image`, Anthropic `image.source.base64`, `llama-server` `image_data` + `[img-N]`, `input_audio` validation, `stop` sequences, `reasoning_format` `deepseek|auto|none`, `response_format` `json_object`/`json_schema`, `<think>` / `<|tool_call|>` parsing)
  - Common `llama-server` CLI aliases: `-c`/`--ctx-size`, `--alias`, `--mmproj`, `-n`/`--n-predict`, `--repeat-penalty`, `--reasoning-format`, `--api-key`, `-np`/`--parallel`, `--jinja`, `--no-webui`
  - Archive SHA-256 (`neomind-rkllm-server-v0.6.0-linux-aarch64-rknn3.tar.gz`): `d840cd844793a3e8060418d380bf30d37b01b36ab6c79b8a4103638e99bef81b`
  - `-v` / `--version` -> `neomind-rkllm-server version: 0.6.0 (rknn3)`

## Device Integration in NeoMind `v1.4.6+`

- **Hardware auto-detection**: `RuntimeVariant::Rknn3` triggers on Linux `aarch64` when
  `/dev/rknpu3` or PCIe device `0x1d87:0x182a` (RK1828) is present.
- **Multi-file model packages (`format: "rknn3"`)**: Supports importing or catalog-describing
  `model.rknn` + `model.weight` + `tokenizer.gguf` + `embed.bin` + optional `rope.safetensors` +
  optional `vision.rknn`/`vision.weight`/`audio.rknn` + `device_id`
  via `POST /api/builtin-llm/import-local` (accepts a directory path, defaults to symlinking
  on embedded appliances to save rootfs space, and routes `role: "vlm"` to `:29385`).
- **Driver coupling caveat (Gate #2)**: Pre-installed kernel `/dev/rknpu3` and OS
  `/usr/lib/librknn3_api.so` must remain ABI-compatible with the device's BSP image
  (e.g. RK3572 Buildroot 2026.02 / Linux 6.12).

## Model Catalog & HuggingFace Multi-File Hosting (`v1.4.6+`)

- **Automatic RKNN3 switching**: When NeoMind detects `/dev/rknpu3` or PCIe RK1828 (and `NEOMIND_LLAMA_VARIANT` is not forced to `cpu`), `/api/builtin-llm/models` automatically switches `active_format` to `"rknn3"`, filters the catalog to `rknn3` packages (keeping any already-installed models visible), and selects the eligible recommended `rknn3` entry as `default_model_id`.
- **Resumable multi-file online download**: Setting top-level `"hf_repo": "camthink-ai/<repo>"` on an `rknn3` catalog entry in `models/catalog.json` automatically resolves every `files[]` item via `hf_file_url` (`{hf_base_url}/{repo}/resolve/main/{file}` — honoring China HF mirrors such as `NEOMIND_HF_BASE_URL`), downloads all constituent files with per-file `.part` resume and SHA-256 verification, and writes a complete `manifest.json`. Per-file `"url"`, `"hf_repo"`, and `"hf_file"` overrides are also supported.
