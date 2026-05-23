# ROCm PyTorch on AMD Strix Halo

> Make PyTorch work with ROCm on **AMD Strix Halo** (Radeon 8060S / gfx1150) APUs.
> Build, train, and run GPU compute — fully tested and verified.

[![ROCm](https://img.shields.io/badge/ROCm-7.1-red)](https://rocm.docs.amd.com/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.12-blue)](https://pytorch.org/)
[![GPU](https://img.shields.io/badge/GPU-gfx1150-orange)](#)
[![Status](https://img.shields.io/badge/Status-✅_Working-green)](#)

---

## The Problem

AMD's official PyTorch ROCm wheels **don't include** `gfx1150` (Strix Halo / Radeon 8060S). Installing from pip results in:

```
torch.cuda.is_available() → False
# OR:
# RuntimeError: No compatible code objects found for: gfx1150
# Segmentation fault (core dumped)
```

## The Solution

**Build PyTorch from source** for `gfx1151` and set one runtime variable:

```bash
export HSA_OVERRIDE_GFX_VERSION=11.5.1
```

This makes the HSA runtime accept gfx1151-compiled kernels on the gfx1150 GPU.

## Quick Start

```bash
# 1. Set runtime variable (MUST be before importing torch)
export HSA_OVERRIDE_GFX_VERSION=11.5.1

# 2. Verify
python3 -c "
import torch
print('GPU:', torch.cuda.get_device_name(0))
print('Working:', torch.cuda.is_available())
x = torch.ones(100, device='cuda')
print('✅ GPU functional:', (x + x).mean().item())
"
```

## Full Guide

📖 **[Complete Build Tutorial →](ROCm-PyTorch-Build-Tutorial.md)**

Includes:
- Prerequisites & ROCm installation
- Step-by-step PyTorch source build
- 3 required source patches
- Performance benchmarks (~3 TFLOPS FP32 matmul)
- Troubleshooting & error fixes
- Complete environment variable reference

## Verified Hardware

| Product | GPU | Architecture |
|---------|-----|-------------|
| Radeon 8060S | gfx1150 | RDNA 3 |
| Ryzen AI MAX+ 395 | gfx1150 | RDNA 3 |

**Tested on:** ROCm 7.1.52802 · PyTorch 2.12.0a0 · Fedora 44 · 133 GB unified VRAM

## Key Results

| Test | Result |
|------|--------|
| GPU Detection | ✅ `cuda:0` — AMD Radeon 8060S Graphics |
| Tensor Ops | ✅ Add, multiply, matmul all working |
| Performance | ✅ ~3.0 TFLOPS (FP32 matmul 1024×1024) |
| Training | ✅ Full forward + backward + Adam optimizer |
| Data Types | ✅ float32, float16, bfloat16, int32, int64 |

## License

MIT — use it freely.
