# rkllama.cpp-rk3576

RK3576 optimized build setup for llama.cpp with RKNPU2 acceleration support.

Based on:
- invisiofficial/rk-llama.cpp
- ggml / llama.cpp

## Features

- RK3576 NPU acceleration
- Automatic build script
- Simplified setup
- GGUF model support
- Q8_0 / F16 support
- MoE CPU fallback support

---

## Requirements

- RK3576 board
- Linux
- RKNPU2 drivers installed
- cmake
- git
- gcc / g++

Install dependencies:

```bash
sudo apt update
sudo apt install -y git cmake build-essential
```

---

## Quick Start

Clone repository:

```bash
git clone https://github.com/anand34577/rkllama.cpp-rk3576.git
cd rkllama.cpp-rk3576
```

Run build script:

```bash
chmod +x build_rk3576.sh
./build_rk3576.sh
```

---

## Running Models

### Standard GGUF

```bash
RKNPU_DEVICE=RK3576 ./build/bin/llama-cli -m model.gguf
```

### F16 Model

```bash
RKNPU_DEVICE=RK3576 ./build/bin/llama-cli -m model-F16.gguf
```

### MoE Models

```bash
RKNPU_DEVICE=RK3576 ./build/bin/llama-cli \
  -m moe-model.gguf \
  --cpu-moe
```

---

## Cleaning Build Files

```bash
rm -rf build
```

---

## Credits

This project is based on:

- https://github.com/invisiofficial/rk-llama.cpp
- https://github.com/ggerganov/llama.cpp
