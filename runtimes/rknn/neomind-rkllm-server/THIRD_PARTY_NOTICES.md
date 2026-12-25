# Third-Party Notices for neomind-rkllm-server

`neomind-rkllm-server` is copyright (c) 2026 CamThink (`https://www.camthink.ai`)
and is licensed under the **CamThink NeoMind RKNN3 Runtime License** (see `LICENSE`).
Commercial use on non-CamThink hardware requires prior written authorization
from CamThink.

## Build-Time / Header-Only Dependencies

1. **airockchip/rknn3-model-zoo** (`rknn3_api.h`, `float16.h`, C++ tokenizer headers/sources)
   - License: Apache License, Version 2.0
   - Source: https://github.com/airockchip/rknn3-model-zoo

2. **nlohmann/json** (`nlohmann/json.hpp`)
   - License: MIT License
   - Source: https://github.com/nlohmann/json

3. **nothings/stb** (`stb_image.h`)
   - License: MIT License / Public Domain
   - Source: https://github.com/nothings/stb

4. **mlc-ai/tokenizers-cpp** (`tokenizers_c.h`, `libtokenizers_c.a`, vendored via `airockchip/rknn3-model-zoo`)
   - License: Apache License, Version 2.0
   - Source: https://github.com/mlc-ai/tokenizers-cpp

## Dynamic Linking Notice (Target Device OS Libraries)

This distribution archive contains ONLY the CamThink `neomind-rkllm-server`
clean-room binary (`bin/neomind-rkllm-server`), `LICENSE`, and notices. It does
**NOT** bundle or redistribute Rockchip proprietary runtime libraries
(`librknn3_api.so`, `librknn3_api_rkcp.so`, or kernel drivers).

At runtime on a Rockchip RKNPU3 device (e.g., RK3572 + RK1828),
`neomind-rkllm-server` dynamically links against the device's pre-installed
vendor SDK libraries (`/usr/lib/librknn3_api.so`, `/userdata/v120/api/librknn3_api.so`,
and `/dev/rknpu3`).
